"""Shared document library and chat associations for the local Folio UI."""

from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from time import time
from uuid import uuid4

import numpy as np

from pdf_ingestion import (TEXT_QUALITY_VERSION, ExtractionMode, broken_word_boundaries, recover_extraction,
                           repair_list_order, restore_clipped_text)
from workspace_store import Document, WorkspaceStore, _decode_extraction, _encode_extraction


PENDING = ("Waiting", "Indexing")


class FolioStore(WorkspaceStore):
    def __init__(self, database):
        super().__init__(database)
        with closing(self._connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS folio_files (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, pdf BLOB NOT NULL,
                    size INTEGER NOT NULL, added TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    added_in TEXT REFERENCES workspaces(id) ON DELETE SET NULL,
                    status TEXT NOT NULL DEFAULT 'Waiting', step TEXT NOT NULL DEFAULT 'Uploaded',
                    progress INTEGER NOT NULL DEFAULT 0, pages INTEGER, error TEXT,
                    extraction TEXT, vectors BLOB, revision INTEGER NOT NULL DEFAULT 0, ocr INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS folio_chat_files (
                    chat TEXT REFERENCES workspaces(id) ON DELETE CASCADE,
                    file TEXT REFERENCES folio_files(id) ON DELETE CASCADE,
                    selected INTEGER NOT NULL DEFAULT 1, PRIMARY KEY(chat, file)
                );
                CREATE TABLE IF NOT EXISTS folio_pinned (
                    chat TEXT PRIMARY KEY REFERENCES workspaces(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS folio_metadata (key TEXT PRIMARY KEY);
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = {row['name'] for row in db.execute('PRAGMA table_info(folio_files)')}
            if 'digest' not in columns:
                db.execute('ALTER TABLE folio_files ADD COLUMN digest TEXT')
            # Progress detail: the current stage, a real count within it, and when the count last moved.
            for column, kind in (('stage', "TEXT NOT NULL DEFAULT ''"), ('done', 'INTEGER NOT NULL DEFAULT 0'),
                                 ('total', 'INTEGER NOT NULL DEFAULT 0'), ('stage_started', 'REAL'), ('moved', 'REAL'),
                                 ('attempts', 'INTEGER NOT NULL DEFAULT 0'), ('error_code', 'TEXT')):
                if column not in columns:
                    db.execute(f'ALTER TABLE folio_files ADD COLUMN {column} {kind}')
            db.execute('CREATE INDEX IF NOT EXISTS folio_file_digest ON folio_files(digest)')
            db.execute('''CREATE TABLE IF NOT EXISTS folio_overviews (
                file TEXT PRIMARY KEY REFERENCES folio_files(id) ON DELETE CASCADE,
                revision INTEGER NOT NULL, version INTEGER NOT NULL, text TEXT NOT NULL
            )''')
            # Passage format 2 collapses repeated table cells, so embeddings of older passages are stale.
            if db.execute("INSERT OR IGNORE INTO folio_metadata VALUES ('passages-v2')").rowcount:
                db.execute('UPDATE folio_files SET vectors=NULL')
            # Format 3 embeds each chunk with its section heading, so stored embeddings are recomputed once.
            if db.execute("INSERT OR IGNORE INTO folio_metadata VALUES ('passages-v3')").rowcount:
                db.execute('UPDATE folio_files SET vectors=NULL')
            if db.execute("INSERT OR IGNORE INTO folio_metadata VALUES ('legacy-imported')").rowcount:
                db.execute("""
                    INSERT INTO folio_files (id, name, pdf, size, added_in, status, step, progress, pages, extraction)
                    SELECT id, filename, pdf, length(pdf), workspace_id, 'Ready', 'Ready', 100,
                           json_array_length(extraction, '$.pages'), extraction FROM documents
                """)
                db.execute("INSERT INTO folio_chat_files (chat, file) SELECT workspace_id, id FROM documents")

    def chats(self):
        with closing(self._connect()) as db:
            return [dict(row) for row in db.execute("""
                SELECT w.id, w.title, (p.chat IS NOT NULL) AS pinned FROM workspaces w
                LEFT JOIN folio_pinned p ON p.chat=w.id ORDER BY w.rowid DESC
            """)]

    def check_database(self):
        with closing(self._connect()) as db:
            db.execute('SELECT id FROM folio_files LIMIT 1').fetchone()

    def update_chat(self, chat, title=None, pinned=None):
        with closing(self._connect()) as db, db:
            if title is not None:
                db.execute("UPDATE workspaces SET title=? WHERE id=?", (title, chat))
            if pinned is True:
                db.execute("INSERT OR IGNORE INTO folio_pinned VALUES (?)", (chat,))
            elif pinned is False:
                db.execute("DELETE FROM folio_pinned WHERE chat=?", (chat,))

    def files(self):
        with closing(self._connect()) as db:
            rows = [dict(row) for row in db.execute("""
                SELECT f.id, f.rowid AS upload_number, name, size, added, added_in, status, step, progress, pages, error, revision,
                       stage, done, total, stage_started, moved, error_code, w.title AS chat_name
                FROM folio_files f LEFT JOIN workspaces w ON w.id=f.added_in
                ORDER BY f.rowid DESC
            """)]
        # Queue position: files still to be read that were uploaded earlier.
        pending = sorted((row['upload_number'], row['id']) for row in rows if row['status'] in PENDING)
        order = {file: position for position, (_, file) in enumerate(pending)}
        summaries = sorted((row['upload_number'], row['id']) for row in rows if row['stage'] == 'summary-wait')
        summary_order = {file: position for position, (_, file) in enumerate(summaries)}
        for row in rows:
            row['ahead'] = order.get(row['id'], summary_order.get(row['id'], 0))
        return rows

    def recent_chats(self, limit=3):
        """Chats with selected ready PDFs, most recently used first."""
        with closing(self._connect()) as db:
            return [row['id'] for row in db.execute("""
                SELECT w.id FROM workspaces w LEFT JOIN messages m ON m.workspace_id=w.id
                WHERE EXISTS (SELECT 1 FROM folio_chat_files c JOIN folio_files f ON f.id=c.file
                              WHERE c.chat=w.id AND c.selected AND f.status='Ready')
                GROUP BY w.id ORDER BY MAX(COALESCE(m.rowid, 0)) DESC, w.rowid DESC LIMIT ?
            """, (limit,))]

    def chat_files(self, chat):
        with closing(self._connect()) as db:
            return {row["file"]: bool(row["selected"]) for row in db.execute(
                "SELECT file, selected FROM folio_chat_files WHERE chat=? ORDER BY rowid", (chat,))}

    def chat_title(self, chat):
        with closing(self._connect()) as db:
            row = db.execute("SELECT title FROM workspaces WHERE id=?", (chat,)).fetchone()
            return row['title'] if row else None

    def name_chat(self, chat, title):
        """Name a chat automatically unless the person has already renamed it."""
        with closing(self._connect()) as db, db:
            return db.execute("UPDATE workspaces SET title=? WHERE id=? AND title='New chat'", (title, chat)).rowcount == 1

    def create_chat(self, candidates):
        chat = uuid4().hex
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO workspaces VALUES (?, 'New chat')", (chat,))
            db.executemany("INSERT OR IGNORE INTO folio_chat_files (chat,file) SELECT ?,id FROM folio_files WHERE id=? AND status='Ready'",
                           [(chat, file) for file in dict.fromkeys(candidates)])
        return chat

    def select_files(self, chat, files):
        with closing(self._connect()) as db, db:
            # A queued upload is attached immediately, but only ready files can be selected manually.
            db.execute("UPDATE folio_chat_files SET selected=0 WHERE chat=? AND file IN (SELECT id FROM folio_files WHERE status='Ready')", (chat,))
            db.executemany("""
                INSERT INTO folio_chat_files (chat,file,selected) SELECT ?,id,1 FROM folio_files WHERE id=? AND status='Ready'
                ON CONFLICT(chat,file) DO UPDATE SET selected=1
            """, [(chat, file) for file in dict.fromkeys(files)])

    def attach_file(self, chat, file):
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO folio_chat_files (chat,file) VALUES (?,?) ON CONFLICT(chat,file) DO UPDATE SET selected=1", (chat, file))

    def deselect_file(self, chat, file):
        with closing(self._connect()) as db, db:
            db.execute("UPDATE folio_chat_files SET selected=0 WHERE chat=? AND file=?", (chat, file))

    def add_file(self, name, data, chat=None, policy='ask'):
        """Add an upload (or reuse an identical one). New files start 'Waiting' with the time they joined the queue."""
        file = uuid4().hex
        digest = sha256(data).hexdigest()
        with closing(self._connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            for row in db.execute('SELECT id,pdf FROM folio_files WHERE size=? AND digest IS NULL', (len(data),)):
                db.execute('UPDATE folio_files SET digest=? WHERE id=?', (sha256(row['pdf']).hexdigest(), row['id']))
            prior = db.execute("SELECT id,name FROM folio_files WHERE digest=? ORDER BY status!='Ready',rowid LIMIT 1",
                               (digest,)).fetchone()
            if prior and policy == 'ask':
                return None, dict(prior), False
            reused = prior is not None and policy == 'reuse'
            if reused:
                file, name = prior['id'], prior['name']
            else:
                db.execute('INSERT INTO folio_files (id,name,pdf,size,added_in,digest,moved) VALUES (?,?,?,?,?,?,?)',
                           (file, name, data, len(data), chat, digest, time()))
            if chat:
                db.execute('INSERT INTO folio_chat_files (chat,file) VALUES (?,?) ON CONFLICT(chat,file) DO UPDATE SET selected=1',
                           (chat, file))
        return file, {'id': file, 'name': name}, not reused

    def rename_file(self, file, name):
        with closing(self._connect()) as db, db:
            db.execute('UPDATE folio_files SET name=? WHERE id=?', (name, file))

    def retry_file(self, file, name=None, data=None, ocr=False, statuses=("Can't read", 'Password needed')):
        marks = ','.join('?' * len(statuses))
        with closing(self._connect()) as db, db:
            db.execute(f"""
                UPDATE folio_files SET name=COALESCE(?,name), pdf=COALESCE(?,pdf), size=COALESCE(?,size), digest=COALESCE(?,digest),
                  status='Waiting',step='Uploaded',progress=0,pages=NULL,error=NULL,error_code=NULL,extraction=NULL,vectors=NULL,
                  revision=revision+1,ocr=MAX(ocr,?),stage='',done=0,total=0,stage_started=NULL,moved=?,attempts=0
                WHERE id=? AND status IN ({marks})
            """, (name, data, len(data) if data is not None else None,
                  sha256(data).hexdigest() if data is not None else None, int(ocr), time(), file, *statuses))
            if db.execute("SELECT changes()").fetchone()[0]:
                return db.execute("SELECT revision FROM folio_files WHERE id=?", (file,)).fetchone()[0]

    def retry_unexplained_failures(self):
        """Files that failed before Folio could say why (older builds) get one more try, once."""
        with closing(self._connect()) as db, db:
            if not db.execute("INSERT OR IGNORE INTO folio_metadata VALUES ('retried-unexplained-v1')").rowcount:
                return []
            rows = db.execute("""SELECT id FROM folio_files WHERE status='Can''t read' AND error_code IS NULL
                                 AND error LIKE 'This PDF could not be read%'""").fetchall()
        return [(row['id'], revision) for row in rows
                if (revision := self.retry_file(row['id'])) is not None]

    def pending_files(self):
        with closing(self._connect()) as db:
            return [(row['id'], row['revision']) for row in db.execute(
                "SELECT id,revision FROM folio_files WHERE status IN ('Waiting','Indexing') ORDER BY rowid")]

    def get_file(self, file):
        with closing(self._connect()) as db:
            return db.execute("SELECT * FROM folio_files WHERE id=?", (file,)).fetchone()

    def answer_files(self, files, version):
        with closing(self._connect()) as db:
            return [row for file in files if (row := db.execute('''
                SELECT f.id, f.name, f.status, f.revision, o.text AS overview
                FROM folio_files f LEFT JOIN folio_overviews o
                  ON o.file=f.id AND o.revision=f.revision AND o.version=? WHERE f.id=?
            ''', (version, file)).fetchone())]

    def files_missing_overview(self, version):
        with closing(self._connect()) as db:
            return [(row['id'], row['revision']) for row in db.execute('''
                SELECT f.id, f.revision FROM folio_files f LEFT JOIN folio_overviews o
                  ON o.file=f.id AND o.revision=f.revision AND o.version=?
                WHERE f.status='Ready' AND o.file IS NULL ORDER BY f.rowid DESC''', (version,))]

    def save_overview(self, file, revision, version, text):
        with closing(self._connect()) as db, db:
            db.execute('''INSERT INTO folio_overviews (file, revision, version, text)
                SELECT id, revision, ?, ? FROM folio_files WHERE id=? AND revision=? AND status='Ready'
                ON CONFLICT(file) DO UPDATE SET revision=excluded.revision, version=excluded.version, text=excluded.text
            ''', (version, text, file, revision))

    def finish_overview_message(self, chat, token, text, metadata):
        with closing(self._connect()) as db, db:
            db.execute('''UPDATE messages SET text=?,metadata=? WHERE workspace_id=? AND role='assistant'
                AND json_extract(metadata, '$.overview_token')=?
            ''', (text, json.dumps(metadata, ensure_ascii=False), chat, token))

    def progress(self, file, revision, progress, step, pages=None, stage=None, done=0, total=0):
        """Record real progress. Returns False when the file was removed or replaced, so the reader stops."""
        now = time()
        with closing(self._connect()) as db, db:
            return db.execute("""
                UPDATE folio_files SET status='Indexing', progress=MAX(progress, ?), step=?, pages=COALESCE(?,pages),
                  stage_started=CASE WHEN stage IS ? THEN stage_started ELSE ? END,
                  moved=CASE WHEN stage IS ? AND done=? THEN moved ELSE ? END,
                  stage=COALESCE(?, stage), done=?, total=?
                WHERE id=? AND revision=? AND status IN ('Waiting','Indexing')
            """, (progress, step, pages, stage, now, stage, done, now, stage, done, total, file, revision)).rowcount == 1

    def summary_progress(self, file, revision, stage, done=0, total=0):
        """Progress of the summary a ready file gets in the background ('' once it is saved)."""
        now = time()
        with closing(self._connect()) as db, db:
            db.execute("""
                UPDATE folio_files SET stage_started=CASE WHEN stage IS ? THEN stage_started ELSE ? END,
                  moved=CASE WHEN stage IS ? AND done=? THEN moved ELSE ? END, stage=?, done=?, total=?
                WHERE id=? AND revision=? AND status='Ready'
            """, (stage, now, stage, done, now, stage, done, total, file, revision))

    def note_attempt(self, file, revision):
        with closing(self._connect()) as db, db:
            db.execute("UPDATE folio_files SET attempts=attempts+1, progress=0, stage='', done=0, total=0, moved=? "
                       "WHERE id=? AND revision=?", (time(), file, revision))

    def fail_file(self, file, revision, status, error, code=None):
        with closing(self._connect()) as db, db:
            db.execute("UPDATE folio_files SET status=?, error=?, error_code=?, stage='', moved=? WHERE id=? AND revision=?",
                       (status, error, code, time(), file, revision))

    def finish_file(self, file, revision, extraction, vectors):
        data = None
        if vectors is not None:
            output = BytesIO()
            np.save(output, vectors, allow_pickle=False)
            data = output.getvalue()
        with closing(self._connect()) as db, db:
            db.execute("""
                UPDATE folio_files SET status='Ready', step='Ready', progress=100, pages=?, extraction=?, vectors=?, error=NULL,
                  error_code=NULL, stage='summary-wait', done=0, total=0, stage_started=?, moved=?
                WHERE id=? AND revision=?
            """, (len(extraction.pages), _encode_extraction(extraction), data, time(), time(), file, revision))

    def save_vectors(self, file, revision, vectors):
        """Cache embeddings computed at question time so later questions skip re-embedding."""
        output = BytesIO()
        np.save(output, vectors, allow_pickle=False)
        with closing(self._connect()) as db, db:
            db.execute("UPDATE folio_files SET vectors=? WHERE id=? AND revision=? AND status='Ready' AND vectors IS NULL",
                       (output.getvalue(), file, revision))

    def delete_files(self, files, pending_only=False):
        with closing(self._connect()) as db, db:
            removed = []
            for file in set(files):
                rows = db.execute("DELETE FROM folio_files WHERE id=? AND (?=0 OR status IN ('Waiting','Indexing')) RETURNING id",
                                  (file, pending_only)).fetchall()
                if rows:
                    db.execute("DELETE FROM documents WHERE id=?", (file,))
                    removed.append(file)
            return removed


    def index_document(self, row):
        payload = json.loads(row['extraction'])
        evidence = _decode_extraction(payload)
        vectors = row['vectors']
        legacy_layout = not payload.get('list_layout_version')
        if legacy_layout:
            evidence = repair_list_order(row['pdf'], evidence)
        quality_version = payload.get('text_quality_version') or 0
        if not quality_version or (quality_version < 2
                                   and any(broken_word_boundaries(page.text) for page in evidence.pages)):
            evidence = recover_extraction(row['pdf'], evidence)
            legacy_layout = True
        if quality_version < TEXT_QUALITY_VERSION:
            # Version 3 restores text that layout extraction clipped at the page edge.
            restored = restore_clipped_text(row['pdf'], evidence)
            if restored != evidence:
                evidence = restored
                legacy_layout = True
            elif not legacy_layout:
                # Nothing changed: record the new version but keep cached embeddings and overviews.
                with closing(self._connect()) as db, db:
                    db.execute('UPDATE folio_files SET extraction=? WHERE id=? AND extraction=?',
                               (_encode_extraction(evidence), row['id'], row['extraction']))
        if legacy_layout:
            vectors = None
            with closing(self._connect()) as db, db:
                if db.execute('UPDATE folio_files SET extraction=?,vectors=NULL WHERE id=? AND extraction=?',
                              (_encode_extraction(evidence), row['id'], row['extraction'])).rowcount:
                    db.execute('DELETE FROM folio_overviews WHERE file=?', (row['id'],))
        return Document(row['id'], row['name'], ExtractionMode.ADVANCED, evidence, row['pdf']), vectors
