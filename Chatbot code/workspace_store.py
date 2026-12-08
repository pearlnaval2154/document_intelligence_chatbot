"""Local SQLite storage for saved PDF workspaces."""

from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from pdf_ingestion import TEXT_QUALITY_VERSION, Extraction, ExtractionMode, Page, repair_list_order


@dataclass(frozen=True)
class Workspace:
    id: str
    title: str


@dataclass(frozen=True)
class Document:
    id: str
    filename: str
    mode: ExtractionMode
    extraction: Extraction
    pdf: bytes


@dataclass(frozen=True)
class Message:
    role: str
    text: str
    sources: tuple[dict, ...] = ()
    metadata: dict | None = None


def _encode_extraction(extraction: Extraction) -> str:
    return json.dumps({**asdict(extraction), "list_layout_version": 1,
                       "text_quality_version": TEXT_QUALITY_VERSION}, ensure_ascii=False)


def _decode_extraction(payload: dict) -> Extraction:
    pages = tuple(
        Page(
            page["number"],
            page["text"],
            tuple(tuple(tuple(cells) for cells in table) for table in page["tables"]),
            tuple(page.get("table_captions", ())),
            tuple(page.get("tables_needing_review", ())),
            page.get('uncertain', False),
            page.get('scanned', False),
        )
        for page in payload["pages"]
    )
    return Extraction(pages, payload["warning"])


class WorkspaceStore:
    def __init__(self, database: Path) -> None:
        self.database = database
        database.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS workspaces (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    extraction TEXT NOT NULL,
                    pdf BLOB NOT NULL,
                    UNIQUE (workspace_id, digest)
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    text TEXT NOT NULL,
                    sources TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_workspace ON messages(workspace_id, id);
            """)
            if 'metadata' not in {row['name'] for row in connection.execute('PRAGMA table_info(messages)')}:
                connection.execute('ALTER TABLE messages ADD COLUMN metadata TEXT')

    def _connect(self) -> sqlite3.Connection:
        # Progress updates from the PDF readers, background summaries and the browser's polling all touch the
        # database at once: write-ahead logging lets them read while one writes, and writers wait their turn.
        connection = sqlite3.connect(self.database, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        if not getattr(self, '_wal', False):
            connection.execute("PRAGMA journal_mode = WAL")
            self._wal = True
        return connection

    def create_workspace(self, title: str) -> Workspace:
        workspace = Workspace(uuid4().hex, title.strip())
        if not workspace.title:
            raise ValueError("Enter a name for the workspace.")
        with closing(self._connect()) as connection, connection:
            connection.execute("INSERT INTO workspaces VALUES (?, ?)", (workspace.id, workspace.title))
        return workspace

    def list_workspaces(self) -> list[Workspace]:
        with closing(self._connect()) as connection:
            rows = connection.execute("SELECT id, title FROM workspaces ORDER BY rowid DESC")
            return [Workspace(row["id"], row["title"]) for row in rows]

    def delete_workspace(self, workspace_id: str) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))

    def save_document(
        self, workspace_id: str, filename: str, pdf: bytes, mode: ExtractionMode, extraction: Extraction
    ) -> bool:
        with closing(self._connect()) as connection, connection:
            # Reprocessing retains the source ID and protects a richer saved extraction.
            cursor = connection.execute(
                """
                INSERT INTO documents (id, workspace_id, filename, digest, mode, extraction, pdf)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (workspace_id, digest) DO UPDATE SET
                    mode = excluded.mode, extraction = excluded.extraction
                WHERE documents.mode <> ? OR excluded.mode = ?
                """,
                (uuid4().hex, workspace_id, filename, sha256(pdf).hexdigest(), mode,
                 _encode_extraction(extraction), pdf,
                 ExtractionMode.ADVANCED, ExtractionMode.ADVANCED),
            )
            return cursor.rowcount == 1

    def list_documents(self, workspace_id: str) -> dict[str, str]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT id, filename FROM documents WHERE workspace_id = ? ORDER BY filename, rowid",
                (workspace_id,),
            )
            return {row["id"]: row["filename"] for row in rows}

    def load_document(self, workspace_id: str, document_id: str) -> Document | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE workspace_id = ? AND id = ?", (workspace_id, document_id)
            ).fetchone()
        if row is None:
            return None
        extraction = json.loads(row["extraction"])
        mode = ExtractionMode(row["mode"])
        data = row["pdf"]
        evidence = _decode_extraction(extraction)
        if mode == ExtractionMode.ADVANCED and not extraction.get("list_layout_version"):
            evidence = repair_list_order(data, evidence)
            with closing(self._connect()) as connection, connection:
                connection.execute(
                    "UPDATE documents SET extraction = ? WHERE workspace_id = ? AND id = ? AND extraction = ?",
                    (_encode_extraction(evidence), workspace_id, document_id, row["extraction"]),
                )
        return Document(document_id, row["filename"], mode, evidence, data)

    def list_messages(self, workspace_id: str) -> list[Message]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT role, text, sources, metadata FROM messages WHERE workspace_id = ? ORDER BY id", (workspace_id,)
            )
            return [Message(row['role'], row['text'], tuple(json.loads(row['sources'])),
                            json.loads(row['metadata']) if row['metadata'] else None) for row in rows]

    def save_turn(self, workspace_id: str, question: str, answer: str, sources: tuple[dict, ...], metadata=None) -> None:
        with closing(self._connect()) as connection, connection:
            connection.executemany(
                "INSERT INTO messages (workspace_id, role, text, sources, metadata) VALUES (?, ?, ?, ?, ?)",
                ((workspace_id, "user", question, "[]", None),
                 (workspace_id, "assistant", answer, json.dumps(sources, ensure_ascii=False),
                  json.dumps(metadata, ensure_ascii=False) if metadata else None)),
            )
