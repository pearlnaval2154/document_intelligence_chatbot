"""Local HTTP interface for Folio and its background PDF indexer."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, replace
from io import BytesIO
from ipaddress import ip_address
import logging
import json
from math import ceil
import os
from pathlib import Path
import re
import sqlite3
from threading import Event
from time import monotonic, sleep, time
from urllib.parse import quote

import numpy as np
import httpx
from pypdf import PdfReader, PdfWriter
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.middleware import Middleware
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from chatbot import (COMPARE_TASK, LIVE_SUMMARY_BUDGET, RETRIEVAL_BUDGET, SUMMARY_VERSION, Plan, comparison_context,
                     comparison_task, general_comparison, relatedness_groups, Verifier, base_prefix, _split_units,
                     build_context, chat_title, declined, document_windows, fits_whole, lookup_reply, not_found, plan,
                     question_suffix, renumber, selection_windows, stream_summary, stream_verified, summary_context,
                     tidy, unrelated_question, unrelated_reply, window_prefix, write_summary)
from folio_store import FolioStore, PENDING
import nli
from folio_vectors import VectorStore
from folio_viewer import page_highlights
from local_model import (GATE, AnswerStopped, ModelError, Ollama, YieldToInteractive, YieldToQuestions,
                         prefix_key, required_models_available, saved_reading)
from pdf_ingestion import (ARTIFACTS_PATH, MAX_FILE_MIB, Extraction, ExtractionMode, IngestionError, native_text, open_pdf,
                           pdf_page_sizes, read_pages, render_pdf_page)
from retrieval import EvidenceIndex, document_passages, estimate_tokens, indexed_text, _tokenize as tokenize
from workspace_store import Document


ROOT = Path(__file__).resolve().parent
MAX_BATCH = 10
MAX_BYTES = MAX_FILE_MIB * 1024**2
# Background summaries wait for this much quiet; they also stop at once when someone asks a question.
BACKGROUND_IDLE_SECONDS = float(os.environ.get('FOLIO_BACKGROUND_IDLE', '10'))
# A question with no word in common with the selected PDFs still goes to the model if it is this close in meaning to
# one of their passages (a paraphrase, or OCR that garbled the words). Off-topic questions measured below it 98% of
# the time (median 0.51) on the evaluation PDFs; see unrelated().
UNRELATED_SIMILARITY = 0.6
# PDFs read at the same time. Their page batches take turns on the shared PDF engine, so both keep moving.
READ_WORKERS = int(os.environ.get('FOLIO_READ_WORKERS', '2'))
# Overall bar position for each stage (uploading, 0-20%, happens in the browser).
STAGES = {'checking': (20, 25), 'reading': (25, 50), 'indexing': (50, 95)}
_LOG = logging.getLogger(__name__)


class LoopbackOnly:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] == 'http':
            host = (scope.get('client') or ('',))[0]
            try:
                allowed = ip_address(host).is_loopback
            except ValueError:
                allowed = host == 'testclient'
            if not allowed:
                await JSONResponse({'error': 'Connect through the local Folio address.'}, status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


class _Removed(Exception):
    """The file was removed, replaced or retried while it was being read."""


def process_file(store, file, revision):
    """Read, index and embed one uploaded PDF, recording a real count at every step.

    Problems a person can fix (not a PDF, a password, a scan without text, too many pages) are shown with
    what to do. Anything else is retried once without telling anyone before the file is marked as failed.
    """
    row = store.get_file(file)
    if not row or row['revision'] != revision or row['status'] not in PENDING:
        return

    def step(stage, label, done=0, total=0, pages=None):
        low, high = STAGES[stage]
        percent = low + int((high - low) * min(done, total) / total) if total else low
        if not store.progress(file, revision, percent, label, pages, stage, done, total):
            raise _Removed()

    try:
        for attempt in range(2):
            try:
                _read_file(store, file, revision, row, step)
                return
            except (IngestionError, _Removed):
                raise
            except Exception:
                if attempt:
                    raise
                _LOG.warning('Reading %s failed; retrying once', file, exc_info=True)
                store.note_attempt(file, revision)
    except _Removed:
        return
    except IngestionError as exc:
        status = 'Password needed' if exc.code == 'password' else "Can't read"
        store.fail_file(file, revision, status, str(exc), exc.code)
    except Exception:
        _LOG.exception('PDF processing failed for %s', file)
        store.fail_file(file, revision, "Can't read", "Folio couldn't finish reading this file.", 'failed')


def _read_file(store, file, revision, row, step):
    data = row['pdf']
    step('checking', 'Checking file')
    reader, count = open_pdf(data)
    step('checking', 'Checking file', 0, count, count)
    native = []
    for number in range(1, count + 1):
        native.append(native_text(reader, number))
        if number % 25 == 0 or number == count:
            step('checking', 'Checking file', number, count, count)
    if not row['ocr'] and not any(native):
        raise IngestionError('No selectable text found', 'scanned')
    pages, warnings = [], []
    step('reading', 'Reading page', 0, count)
    for chunk, warning in read_pages(data, reader, count):
        # A page without a text layer was read with OCR: its answers can't link to the exact text on the page.
        chunk = [replace(page, scanned=not native[page.number - 1].strip()) for page in chunk]
        pages.extend(chunk)
        warnings.extend([warning] if warning else [])
        scanned = not any(native[page.number - 1] for page in chunk)
        step('reading', 'Reading scanned page' if scanned else 'Reading page', len(pages), count)
    extraction = Extraction(tuple(pages), ' '.join(dict.fromkeys(warnings)))
    if not any(page.has_content for page in extraction.pages):
        raise IngestionError("Folio couldn't find readable text, even with OCR.", 'ocr_empty')
    passages = document_passages([Document(file, row['name'], ExtractionMode.ADVANCED, extraction, row['pdf'])])
    index = EvidenceIndex(passages)
    sections = max(1, ceil(len(passages) / 24))
    step('indexing', 'Indexing section', 0, sections)
    index.prepare_embeddings(Ollama(), lambda done, total: step('indexing', 'Indexing section', ceil(done / 24), sections))
    store.finish_file(file, revision, extraction, index.vectors)


def create_app(database=None):
    database = database or Path(os.environ.get('PDF_CHATBOT_DATABASE', ROOT / '.local-data' / 'workspaces.sqlite3'))

    @asynccontextmanager
    async def lifespan(application):
        application.state.store = FolioStore(database)
        application.state.worker = ThreadPoolExecutor(max_workers=READ_WORKERS, thread_name_prefix='folio-index')
        application.state.overview_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='folio-overview')
        application.state.warm_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='folio-warm')
        application.state.busy = {}
        application.state.last_prefix = ''
        application.state.warm_generation = 0       # bumped each time a chat is opened (see warm_chat)
        application.state.warm_worker.submit(nli.available)   # load the citation checker before the first answer
        application.state.warm_worker.submit(read_instructions)   # and the model's reading of Folio's instructions
        application.state.store.retry_unexplained_failures()
        with suppress(Exception):
            vector_store(application.state.store).prune({row['id'] for row in application.state.store.files()})
        for file, revision in application.state.store.pending_files():
            enqueue(application, file, revision)
        # Summaries are prepared ahead of time so "summarize this" is instant, and each PDF is read into the
        # model once and saved, so the first question about it starts in about a second.
        for file, revision in application.state.store.files_missing_overview(SUMMARY_VERSION):
            application.state.store.summary_progress(file, revision, 'summary-wait')
            application.state.overview_worker.submit(prepare_overview, application.state.store, file, revision, application)
        application.state.overview_worker.submit(prefetch, application)
        yield
        for worker in (application.state.worker, application.state.overview_worker, application.state.warm_worker):
            await run_in_threadpool(worker.shutdown, False, cancel_futures=True)

    application = Starlette(routes=[
        Route('/', home), Route('/api/health', health), Route('/api/ready', ready),
        Route('/api/state', state), Route('/api/chats', new_chat, methods=['POST']),
        Route('/api/chats/{chat}', chat, methods=['GET', 'PATCH', 'DELETE']),
        Route('/api/chats/{chat}/files', chat_files, methods=['PUT', 'POST', 'DELETE']),
        Route('/api/chats/{chat}/ask', chat_question, methods=['GET', 'POST', 'DELETE']),
        Route('/api/chats/{chat}/warm', warm, methods=['POST']),
        Route('/api/files', files, methods=['POST', 'DELETE']),
        Route('/api/files/{file}', rename_file, methods=['PATCH']),
        Route('/api/files/{file}/fix', fix_file, methods=['POST']),
        Route('/api/files/{file}/pdf', pdf), Route('/api/files/{file}/page/{page:int}', page),
        Route('/api/files/{file}/pages', pages),
        Route('/api/files/{file}/page/{page:int}/highlights', highlights, methods=['POST']),
        Mount('/static', StaticFiles(directory=ROOT / 'folio_web')),
    ], lifespan=lifespan, exception_handlers={HTTPException: json_error, ModelError: model_error}, middleware=[
        Middleware(LoopbackOnly),
        Middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1', '[::1]', 'testserver']),
    ])
    return application


def enqueue(application, file, revision=0):
    database = application.state.store
    future = application.state.worker.submit(process_file, database, file, revision)

    def prepare(completed):
        if not completed.cancelled() and completed.exception() is None:
            application.state.overview_worker.submit(prepare_overview, database, file, revision, application)

    future.add_done_callback(prepare)


def store(request):
    return request.app.state.store


async def json_error(request, error):
    return JSONResponse({'error': error.detail}, status_code=error.status_code)


async def model_error(request, error):
    _LOG.warning('Local model request failed', exc_info=error)
    return JSONResponse({'error': "I couldn't produce a reliable answer. Try rephrasing your question."}, status_code=503)


def home(request):
    return FileResponse(ROOT / 'folio_web' / 'index.html', headers={'Cache-Control': 'no-cache'})


def health(request):
    return JSONResponse({'status': 'ok'}, headers={'Cache-Control': 'no-store'})


def ready(request):
    try:
        store(request).check_database()
    except sqlite3.Error:
        _LOG.exception('Folio readiness check could not read SQLite')
        return JSONResponse({'status': 'unavailable', 'dependency': 'database'}, status_code=503)
    try:
        artifacts_available = ARTIFACTS_PATH.is_dir() and any(ARTIFACTS_PATH.iterdir())
    except OSError:
        _LOG.warning('Folio readiness check could not read the document model directory', exc_info=True)
        artifacts_available = False
    if not artifacts_available:
        return JSONResponse({'status': 'unavailable', 'dependency': 'document models'}, status_code=503)
    try:
        models_available = required_models_available()
    except (httpx.HTTPError, AttributeError, KeyError, TypeError, ValueError):
        _LOG.warning('Folio readiness check could not read the local model list', exc_info=True)
        models_available = False
    if not models_available:
        return JSONResponse({'status': 'unavailable', 'dependency': 'answer and embedding models'}, status_code=503)
    return JSONResponse({'status': 'ready'}, headers={'Cache-Control': 'no-store'})


def state(request):
    database = store(request)
    return JSONResponse({'chats': database.chats(), 'files': database.files(), 'now': time()})


def protect_mutation(request):
    origin = request.headers.get('origin')
    if request.headers.get('sec-fetch-site') == 'cross-site' or (origin and origin != f'{request.url.scheme}://{request.url.netloc}'):
        raise HTTPException(403, 'This action must come from the local Folio app.')


async def body(request):
    protect_mutation(request)
    try:
        data = await request.json()
    except ValueError:
        raise HTTPException(400, 'The request could not be read.')
    if not isinstance(data, dict):
        raise HTTPException(400, 'The request could not be read.')
    return data


def ids(data):
    return [value for value in data if isinstance(value, str)] if isinstance(data, list) else []


def checked_chat(request, chat_id):
    item = next((item for item in store(request).chats() if item['id'] == chat_id), None)
    if item is None:
        raise HTTPException(404, 'This chat no longer exists.')
    return item


async def new_chat(request):
    data = await body(request)
    chat_id = await run_in_threadpool(store(request).create_chat, ids(data.get('files')))
    return JSONResponse({'id': chat_id}, status_code=201)


async def chat(request):
    chat_id = request.path_params['chat']
    item = checked_chat(request, chat_id)
    database = store(request)
    if request.method == 'GET':
        messages = await run_in_threadpool(chat_messages, database, chat_id)
        return JSONResponse({**item, 'files': database.chat_files(chat_id), 'messages': [asdict(m) for m in messages]})
    protect_mutation(request)
    if request.method == 'DELETE':
        if chat_id in request.app.state.busy:
            raise HTTPException(409, 'Wait for the current answer before deleting this chat.')
        database.delete_workspace(chat_id)
        return JSONResponse({'deleted': True})
    data = await body(request)
    title = data.get('title')
    if title is not None and (not isinstance(title, str) or not title.strip() or len(title.strip()) > 80):
        raise HTTPException(400, 'Use a chat name between 1 and 80 characters.')
    database.update_chat(chat_id, title.strip() if title else None, data.get('pinned'))
    return JSONResponse(checked_chat(request, chat_id))


async def chat_files(request):
    chat_id = request.path_params['chat']
    checked_chat(request, chat_id)
    data = await body(request)
    database = store(request)
    if request.method == 'PUT':
        database.select_files(chat_id, ids(data.get('files')))
    elif request.method == 'POST':
        file = data.get('file')
        if not isinstance(file, str) or not any(row['id'] == file and row['status'] == 'Ready' for row in database.files()):
            raise HTTPException(400, 'Choose a ready PDF from the Library.')
        database.attach_file(chat_id, file)
    else:
        file = data.get('file')
        if not isinstance(file, str):
            raise HTTPException(400, 'Choose a PDF to remove from the chat.')
        database.deselect_file(chat_id, file)
    return JSONResponse(database.chat_files(chat_id))


async def uploaded_file(upload):
    if not isinstance(upload, UploadFile) or not upload.filename:
        raise HTTPException(400, 'Choose a PDF file.')
    original = upload.filename.replace('\\', '/').split('/')[-1]
    if not original.casefold().endswith('.pdf'):
        raise HTTPException(400, 'Folio accepts PDF files only.')
    name = display_name(original)
    if upload.size is not None and upload.size > MAX_BYTES:
        raise HTTPException(413, f'{name} exceeds the {MAX_FILE_MIB} MB limit.')
    data = await upload.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f'{name} exceeds the {MAX_FILE_MIB} MB limit.')
    return name, data


def display_name(name):
    stem = re.sub(r'[\x00-\x1f\x7f]', '', name).strip()
    if stem.casefold().endswith('.pdf'):
        stem = stem[:-4].rstrip()
    if len(stem) > 156:
        stem = f'{stem[:128]}…{stem[-27:]}'
    return f'{stem or "Document"}.pdf'


async def rename_file(request):
    row = checked_file(request)
    name = (await body(request)).get('name')
    if not isinstance(name, str) or not name.strip() or '/' in name or '\\' in name:
        raise HTTPException(400, 'Enter a PDF name without slashes.')
    name = display_name(name)
    await run_in_threadpool(store(request).rename_file, row['id'], name)
    return JSONResponse({'name': name})


def check_upload_size(request, count):
    length = request.headers.get('content-length', '')
    if length.isdigit() and int(length) > count * (MAX_BYTES + 65536):
        raise HTTPException(413, f'Upload up to {count} PDFs, {MAX_FILE_MIB} MB each.')


async def files(request):
    database = store(request)
    if request.method == 'DELETE':
        submitted = ids((await body(request)).get('files'))
        removed = await run_in_threadpool(database.delete_files, submitted, request.query_params.get('pending') == 'true')
        return JSONResponse({'deleted': removed})
    protect_mutation(request)
    check_upload_size(request, MAX_BATCH)
    accepted, errors, duplicates = [], [], []
    async with request.form(max_files=MAX_BATCH, max_fields=5) as form:
        chat_id = form.get('chat')
        if chat_id:
            checked_chat(request, chat_id)
        policy = form.get('duplicate', 'ask')
        if policy not in ('ask', 'reuse', 'keep'):
            raise HTTPException(400, 'Choose Use existing or Keep both.')
        for position, item in enumerate(form.getlist('files')):
            try:
                name, data = await uploaded_file(item)
            except HTTPException as exc:
                errors.append(exc.detail)
                continue
            file, entry, queued = await run_in_threadpool(database.add_file, name, data, chat_id, policy)
            if file is None:
                duplicates.append({'index': position, 'name': name, 'existing': entry})
                continue
            accepted.append(entry)
            if queued:
                enqueue(request.app, file)
    if not accepted and not errors and not duplicates:
        raise HTTPException(400, 'Choose at least one PDF.')
    return JSONResponse({'files': accepted, 'errors': errors, 'duplicates': duplicates}, status_code=202)


def checked_file(request):
    row = store(request).get_file(request.path_params['file'])
    if not row:
        raise HTTPException(404, 'This PDF is no longer in the Library.')
    return row


def unlock(data, password):
    try:
        reader = PdfReader(BytesIO(data))
        if not reader.is_encrypted or not reader.decrypt(password):
            raise ValueError()
        output = BytesIO()
        PdfWriter(clone_from=reader).write(output)
        return output.getvalue()
    except Exception:
        raise HTTPException(400, 'The PDF could not be unlocked with that password.')


async def fix_file(request):
    protect_mutation(request)
    definition = checked_file(request)
    check_upload_size(request, 1)
    async with request.form(max_files=1, max_fields=4) as form:
        action = form.get('action')
        name = data = None
        if action == 'unlock' and definition['status'] == 'Password needed':
            password = form.get('password')
            if not isinstance(password, str) or not password:
                raise HTTPException(400, 'Enter the PDF password.')
            data = await run_in_threadpool(unlock, definition['pdf'], password)
        elif action == 'replace' and definition['status'] in ("Can't read", 'Password needed', 'Waiting', 'Indexing'):
            name, data = await uploaded_file(form.get('file'))
        elif action == 'retry' and definition['status'] in ("Can't read", 'Waiting', 'Indexing'):
            pass
        elif action != 'ocr' or definition['status'] != "Can't read":
            raise HTTPException(400, 'This action is unavailable for the file’s current status.')
        revision = await run_in_threadpool(store(request).retry_file, definition['id'], name, data, action in ('ocr', 'unlock'),
                                           ("Can't read", 'Password needed', 'Waiting', 'Indexing'))
    if revision is None:
        raise HTTPException(409, 'The file’s status changed. Refresh its status before trying again.')
    enqueue(request.app, definition['id'], revision)
    return JSONResponse({'queued': True}, status_code=202)


def pdf(request):
    row = checked_file(request)
    return Response(row['pdf'], media_type='application/pdf', headers={'Content-Disposition': f"attachment; filename*=UTF-8''{quote(row['name'], safe='')}"})


def pages(request):
    row = checked_file(request)
    if row['status'] != 'Ready':
        raise HTTPException(409, 'Open the PDF once indexing is complete.')
    return JSONResponse({'sizes': pdf_page_sizes(row['pdf'])})


def ready_page(request):
    row = checked_file(request)
    number = request.path_params['page']
    if row['status'] != 'Ready' or not 1 <= number <= (row['pages'] or 0):
        raise HTTPException(404, 'This page is unavailable.')
    return row, number


def page(request):
    row, number = ready_page(request)
    try:
        return Response(render_pdf_page(row['pdf'], number), media_type='image/png', headers={'Cache-Control': 'private, max-age=300'})
    except IngestionError as exc:
        raise HTTPException(422, str(exc))


async def highlights(request):
    search = (await body(request)).get('quote', '')
    if not isinstance(search, str) or not search.strip():
        return JSONResponse({'boxes': []})
    row, number = ready_page(request)
    try:
        boxes, exact = await run_in_threadpool(page_highlights, row['pdf'], number, search[:1600])
    except Exception:
        _LOG.exception('Could not locate cited passage in %s', row['id'])
        boxes, exact = [], False
    return JSONResponse({'boxes': boxes, 'exact': exact})


class AnswerJob:
    def __init__(self, token):
        self.token = token
        self.cancelled = Event()
        self.stage = 'Thinking'
        self.deadline = None

    def update(self, stage):
        if self.cancelled.is_set():
            raise AnswerStopped()
        self.stage = stage


def chat_messages(database, chat_id):
    # Answers are final when shown. Older builds attached a background "overview token" that later
    # rewrote the message; ignore it so a saved answer never changes on screen.
    return database.list_messages(chat_id)


def vector_store(database):
    """The Library's persistent FAISS index, saved next to the SQLite database."""
    store = getattr(database, '_vector_store', None)
    if store is None:
        store = database._vector_store = VectorStore(Path(database.database).with_suffix('.faiss'))
    return store


def cached_passages(database, rows, job):
    """Return passages with embeddings attached, embedding and caching any PDF that lacks them.

    Embeddings are kept in SQLite (with the PDF) and in the Library's FAISS index, which serves vector search.
    """
    embedder = Ollama()
    embedder.cancelled = job.cancelled if job is not None else None
    passages, matrices = [], []
    for row in rows:
        document, cached = database.index_document(row)
        own = document_passages([document])
        matrix = np.load(BytesIO(cached), allow_pickle=False) if cached else None
        if matrix is None or len(matrix) != len(own):
            matrix = None
            if own:
                local = EvidenceIndex(own)
                local.prepare_embeddings(embedder)
                matrix = local.vectors
                if matrix is not None:
                    database.save_vectors(row['id'], row['revision'], matrix)
        if matrix is not None and len(matrix):
            vector_store(database).ensure(row['id'], row['revision'], matrix)
        passages.extend(own)
        matrices.append(matrix)
    return passages, matrices


def evidence_index(database, file_ids, job):
    rows = [row for file in file_ids if (row := database.get_file(file)) and row['status'] == 'Ready']
    passages, matrices = cached_passages(database, rows, job)
    index = EvidenceIndex(passages)
    if passages and all(matrix is not None for matrix in matrices):
        index.vectors = np.concatenate(matrices)
        layout = [(row['id'], len(matrix)) for row, matrix in zip(rows, matrices) if len(matrix)]
        index.dense = vector_store(database).searcher(layout)
    else:
        index.embedding_warning = 'Using the keyword index while embeddings are unavailable.'
    return index


def stored_summary(row):
    try:
        data = json.loads(row['overview']) if row['overview'] else None
    except (TypeError, ValueError):
        return None
    if isinstance(data, dict) and isinstance(data.get('text'), str) and isinstance(data.get('sources'), list):
        return data
    return None


def summary_plan(database, file, model, live=False, job=None):
    """The index, context and whether the PDF fits whole, for one PDF's summary.

    Someone waiting for the summary of a PDF too long to send whole, whose reading isn't saved yet, gets one written
    from a shorter spread of it (LIVE_SUMMARY_BUDGET), so it starts in seconds.
    """
    index = evidence_index(database, [file], job)
    whole = bool(index.passages) and fits_whole(index, {file})
    context = summary_context(index, file) if index.passages else None
    if live and context is not None and not whole and not model.is_ready(context.prefix):
        context = summary_context(index, file, LIVE_SUMMARY_BUDGET)
    return index, context, whole


def generate_summary(database, file, model, job=None, progress=None, live=False):
    """Write, verify and save one PDF's summary, yielding (unit text, sources).

    In the background (live=False) the whole summary is written and checked first, with the model ruling on
    borderline sentences, and its units are yielded at the end. For someone waiting (live=True) each checked sentence
    is yielded as soon as it is written. Reading the PDF here also saves the model's reading of it, so the first
    question about a PDF that fits whole starts from that saved reading instead of reading the PDF again.
    """
    row = database.get_file(file)
    index, context, whole = summary_plan(database, file, model, live, job)
    if context is None:
        return
    model.read(context.prefix, progress=(lambda done, total: progress('summary', done, total)) if progress else None,
               save=whole)
    note = '\n\n*Parts of this PDF are a hard-to-read scan, so check the highlighted pages for exact wording.*'
    if live:
        verifier = Verifier(context.passages, 'summary', context.vectors, model.embed)
        shown = []
        for text, sources in stream_summary(model, context, row['name'], verifier):
            shown.append(text)
            yield text, sources
        summary, sources = tidy(''.join(shown)), list(verifier.sources)
        if summary and verifier.accepted and verifier.cited_uncertain and not verifier.cited_scanned:
            summary += note
            yield note, sources
    else:
        summary, sources, verifier = write_summary(model, context, row['name'],
                                                   progress=(lambda words: progress('summary-writing', words, 0)) if progress else None)
        if summary and verifier.cited_uncertain and not verifier.cited_scanned:
            summary += note
    if not summary or not verifier.accepted:
        return
    # OCR pages are mentioned once per chat in a pop-up (see respond), not inside the summary.
    database.save_overview(file, row['revision'], SUMMARY_VERSION,
                           json.dumps({'text': summary, 'sources': sources, 'scanned': verifier.cited_scanned},
                                      ensure_ascii=False))
    if not live:
        units, _ = _split_units(summary, final=True)
        for unit in units:
            yield unit, sources


def _wait_for_quiet():
    while GATE.busy() or GATE.idle_for() < BACKGROUND_IDLE_SECONDS:
        sleep(1)


def prepare_overview(database, file, revision, application=None):
    """Background summary after upload (and the saved reading that comes with it). Yields to anyone asking."""
    for _ in range(60):
        _wait_for_quiet()
        rows = database.answer_files([file], SUMMARY_VERSION)
        if not rows or rows[0]['status'] != 'Ready' or rows[0]['revision'] != revision:
            return
        if stored_summary(rows[0]):
            database.summary_progress(file, revision, '')
            break
        model = Ollama()
        model.cancelled = YieldToInteractive()
        try:
            for _part in generate_summary(database, file, model,
                                          progress=lambda stage, done, total: database.summary_progress(file, revision, stage, done, total)):
                pass
            database.summary_progress(file, revision, '')
            break
        except AnswerStopped:
            database.summary_progress(file, revision, 'paused')
            continue
        except Exception:
            _LOG.exception('Could not prepare an overview for %s', file)
            database.summary_progress(file, revision, '')
            return
    prepare_windows(database, file, revision)
    # A PDF added inside a chat that already has other PDFs: read that chat's combination as well.
    row = database.get_file(file)
    if application is not None and row and row['added_in']:
        selected = [f for f, active in database.chat_files(row['added_in']).items() if active]
        if len(selected) > 1:
            read_in_background(database, selected)


def prepare_windows(database, file, revision):
    """Read and save each window of a PDF too large to send whole, so its first question starts fast."""
    for _ in range(60):
        _wait_for_quiet()
        row = database.get_file(file)
        if not row or row['status'] != 'Ready' or row['revision'] != revision:
            return
        index = evidence_index(database, [file], None)
        if not index.passages or fits_whole(index, {file}):
            return
        windows = document_windows(index, file)
        model = Ollama()
        model.cancelled = YieldToInteractive()
        try:
            for number, window in enumerate(windows):
                prefix = window_prefix(window)
                if saved_reading(prefix) is not None:
                    continue
                database.summary_progress(file, revision, 'windows', 100 * number, 100 * len(windows))
                model.read(prefix, progress=lambda done, total, n=number: database.summary_progress(
                    file, revision, 'windows', 100 * n + int(100 * done / max(1, total)), 100 * len(windows)))
            database.summary_progress(file, revision, '')
            return
        except AnswerStopped:
            database.summary_progress(file, revision, 'paused')
        except Exception:
            _LOG.warning('Could not read %s ahead of time', file, exc_info=True)
            database.summary_progress(file, revision, '')
            return


def read_in_background(database, file_ids):
    """Read and save the prompts for this set of PDFs while nobody is asking, so later questions start fast:
    the whole set when it fits, otherwise each window."""
    try:
        _wait_for_quiet()
        index = evidence_index(database, file_ids, None)
        documents = {p.document_id for p in index.passages}
        if not documents:
            return
        if fits_whole(index, documents):
            prefixes = [build_context(index, documents, '', None).prefix]
        else:
            prefixes = [window_prefix(window) for window in selection_windows(index, documents)]
        model = Ollama()
        model.cancelled = YieldToInteractive()
        for prefix in prefixes:
            if saved_reading(prefix) is None:
                model.read(prefix)
    except AnswerStopped:
        pass
    except Exception:
        _LOG.warning('Could not read PDFs ahead of time', exc_info=True)


def read_instructions():
    """Load (or, on a new Mac, read and save) the instructions every question starts with, so the first answer
    doesn't wait for them. Background work gives way to this, and a question asked meanwhile takes priority."""
    model = Ollama()
    model.cancelled = YieldToQuestions()
    with GATE.warm_up(), suppress(AnswerStopped, ModelError):
        model.read(base_prefix())


def prefetch(application):
    """After a restart: make sure recent PDFs and chats have saved readings (most recent first)."""
    database = application.state.store
    for chat in database.recent_chats(3):
        selected = [f for f, active in database.chat_files(chat).items() if active]
        read_in_background(database, selected)
    for row in [r for r in database.files() if r['status'] == 'Ready'][:6]:
        read_in_background(database, [row['id']])


_VOCABULARY = {}           # (file id, revision) -> (words of each passage, all words incl. the name), cached per PDF


def _library_words(database, row):
    key = (row['id'], row['revision'])
    if key not in _VOCABULARY:
        full = database.get_file(row['id'])
        if not full or full['status'] != 'Ready':
            return (), frozenset()
        document, _ = database.index_document(full)
        passages = tuple(frozenset(tokenize(indexed_text(p))) for p in document_passages([document]))
        _VOCABULARY[key] = (passages, frozenset().union(*passages, tokenize(row['name'])))
    return _VOCABULARY[key]


def may_cover(database, row, terms):
    """A Library PDF worth pointing to: it has every subject word exactly, two of them in the same passage.
    One shared word ("London", "weather") is too weak a sign to send someone to another PDF."""
    if len(terms) < 2:
        return False
    passages, words = _library_words(database, row)
    return all(term in words for term in terms) and any(sum(term in p for term in terms) >= 2 for p in passages)


def unrelated(database, index, documents, question, history, model):
    """An instant reply when the question has nothing in common with the selected PDFs, else None.

    It needs both: no subject word of the question in the PDFs (allowing for typos), and no passage close in meaning,
    so a paraphrase ("furious" for "angry") or garbled OCR text still reaches the model.
    """
    names = {p.document_id: p.filename for p in index.passages}
    words = set().union(*index.terms) if index.terms else set()
    for name in names.values():
        words.update(tokenize(name))
    last = history[-2:]
    if last and last[-1].role == 'assistant' and declined(last[-1].text):
        last = []          # the last turn already found the subject isn't covered: asking again isn't a follow-up
    recent = ' '.join(m.text for m in last)
    terms = unrelated_question(question, words, recent)
    if not terms:
        return None
    if index.vectors is None:
        return None
    try:
        vector = np.asarray(model.embed([f'search_query: {question}'])[0], dtype=np.float32)
    except ModelError:
        return None
    vector /= max(float(np.linalg.norm(vector)), 1e-12)
    if float((index.vectors @ vector).max()) >= UNRELATED_SIMILARITY:
        return None
    library = [row for row in database.files() if row['status'] == 'Ready' and row['id'] not in documents]
    elsewhere = [row['name'] for row in library if may_cover(database, row, terms)]
    return unrelated_reply([names[d] for d in documents if d in names], elsewhere)


_COMPARE_GROUPS = {}       # selected PDFs -> which of them relate, decided once (see chatbot.relatedness_groups)


def comparison_groups(model, index, documents):
    key = frozenset(documents)
    if key not in _COMPARE_GROUPS:
        groups = relatedness_groups(model, index, documents)
        if groups is None:
            return None
        _COMPARE_GROUPS[key] = groups
    return _COMPARE_GROUPS[key]


class _WarmUpStopped:
    """Cancellation flag for a chat warm-up: an answer needs the model, or a newer chat was opened."""

    def __init__(self, application, generation):
        self.application, self.generation = application, generation

    def superseded(self) -> bool:
        return self.application.state.warm_generation != self.generation

    def is_set(self) -> bool:
        return GATE.asking > 0 or self.superseded()


def warm_chat(application, database, file_ids, generation=None):
    """Load (or read) a chat's PDFs when it is opened, so its first question starts quickly.

    Only the most recently opened chat is warmed: opening another chat stops this one (what it read so far is kept,
    see Ollama.read), so the chat someone is looking at never waits behind one they have left.
    """
    stopped = _WarmUpStopped(application, application.state.warm_generation if generation is None else generation)
    try:
        for _ in range(600):             # wait for an answer in progress to finish
            if stopped.superseded():
                return
            if not GATE.active:
                break
            sleep(0.5)
        with GATE.warm_up():
            index = evidence_index(database, file_ids, None)
            if not index.passages:
                return
            documents = {p.document_id for p in index.passages}
            if fits_whole(index, documents):
                prefix = build_context(index, documents, '', None).prefix
            else:
                prefix = base_prefix()
            model = Ollama()
            model.cancelled = stopped
            application.state.last_prefix = prefix
            model.read(prefix)
            if len(documents) > 1:
                # "Compare these PDFs" needs to know which PDFs relate, and reads a fixed overview of every PDF:
                # work out the first and save the second too (after the PDFs themselves, which most questions use).
                comparison_groups(model, index, documents)
                model.read(comparison_context(index, documents).prefix)
                model.read(prefix)          # leave the model holding what the next ordinary question needs
    except AnswerStopped:
        pass
    except Exception:
        _LOG.warning('Could not prepare the chat context', exc_info=True)


async def warm(request):
    chat_id = request.path_params['chat']
    checked_chat(request, chat_id)
    protect_mutation(request)
    database = store(request)
    selected = [file for file, active in database.chat_files(chat_id).items() if active]
    if selected:
        request.app.state.warm_generation += 1
        request.app.state.warm_worker.submit(warm_chat, request.app, database, selected, request.app.state.warm_generation)
    return JSONResponse({'warming': bool(selected)}, status_code=202)


def _event(**data):
    return (json.dumps(data, ensure_ascii=False) + '\n').encode()


def _ready_context(model, index, documents, query, job):
    """Context for a question, never making the person wait for a whole PDF to be read.

    When the PDFs fit whole and their reading is saved (or the model already holds it), the whole PDFs are used.
    If that reading is about to finish, wait for it. Otherwise answer from the most relevant excerpts now and
    read the whole PDFs in the background for the follow-up questions.
    """
    context = build_context(index, documents, query, model)
    if context.mode not in ('full', 'window') or model.is_ready(context.prefix):
        return context, None
    for _ in range(50):
        eta = GATE.reading_eta(context.prefix)
        if eta is None or eta > 8 or model.is_ready(context.prefix):
            break
        job.update('Reading the PDF')
        sleep(0.2)
    if model.is_ready(context.prefix):
        return context, None
    extra = estimate_tokens(context.prefix) - estimate_tokens(base_prefix())
    if context.mode == 'full' and extra <= RETRIEVAL_BUDGET + 400:
        return context, None        # reading it whole costs no more than reading excerpts
    return build_context(index, documents, query, model, retrieval=True), context.prefix


def respond(application, database, chat_id, selected, question, displayed, choice, job):
    """Generate one answer as NDJSON events. Every 'delta' is final: later events only append."""
    shown, sources, metadata = [], [], {'question': question}
    scanned_used = False        # the answer rests on OCR pages: the browser explains, once per chat, why no page links
    started = monotonic()
    model = Ollama()
    model.cancelled = job.cancelled
    try:
        deadline = monotonic() + 600
        while waiting := [row['name'] for row in database.files() if row['id'] in selected and row['status'] in PENDING]:
            job.update(f'Waiting for {waiting[0]} to finish reading')
            yield _event(stage=job.stage)
            if monotonic() > deadline:
                yield _event(error='The selected files are still being read. Send again when they are ready.')
                return
            sleep(.5)
        rows = database.answer_files(selected, SUMMARY_VERSION)
        ready = {row['id']: row for row in rows if row['status'] == 'Ready'}
        if not ready:
            yield _event(error='Select at least one ready PDF to ask a question.')
            return
        history = chat_messages(database, chat_id)
        library = {row['id']: row['name'] for row in database.files() if row['status'] == 'Ready'}
        decision = plan(question, history, {key: row['name'] for key, row in ready.items()}, library, choice)
        context = full_prefix = None
        if decision.kind == 'lookup':
            # Just a file name or a quoted phrase: say where those words are, then ask what to look into.
            yield _event(stage='Searching your PDFs')
            index = evidence_index(database, decision.documents, job)
            term = decision.task
            decision = Plan('reply', reply=lookup_reply(term, index.passages, file_name=decision.use_history))
            if database.chat_title(chat_id) == 'New chat' and database.name_chat(chat_id, term[:60]):
                yield _event(title=term[:60])
        if decision.kind == 'answer':
            yield _event(stage='Searching your PDFs')
            marks = {'start': monotonic()}
            index = evidence_index(database, decision.documents, job)
            marks['index'] = monotonic()
            if decision.task == question and not decision.use_history:
                # Nothing in common with the selected PDFs ("what's the weather?"): say so at once, without the model.
                reply = unrelated(database, index, decision.documents, question, history, model)
                if reply:
                    decision = Plan('reply', reply=reply)
        if decision.kind == 'answer':
            previous_question = next((m.text for m in reversed(history) if m.role == 'user'), '')
            query = f'{question} {previous_question}' if decision.use_history else question
            if general_comparison(decision.task or question, decision.documents):
                # "Compare these PDFs": show the model every PDF evenly, and tell it which of them actually relate
                # (decided when the chat opened), so unrelated PDFs get an honest answer instead of a forced comparison.
                yield _event(stage='Looking at each PDF')
                with GATE.interactive(), GATE.asking_model():      # a chat warm-up still reading gives way
                    groups = comparison_groups(model, index, decision.documents)
                names = {p.document_id: p.filename for p in index.passages}
                task = comparison_task(groups, names) if groups else COMPARE_TASK
                related = groups and any(len(g) > 1 for g in groups)
                if related and fits_whole(index, set(decision.documents)):
                    # Related PDFs that fit whole are compared on their full text (read when the chat opened).
                    context, full_prefix = _ready_context(model, index, set(decision.documents), question, job)
                else:
                    context, full_prefix = comparison_context(index, decision.documents), None
                decision = Plan('answer', decision.documents, f'{decision.task or question}\n\n{task}')
            else:
                context, full_prefix = _ready_context(model, index, set(decision.documents), query, job)
            marks['context'] = monotonic()
        if decision.kind == 'summary':
            # A summary not written yet needs its PDF read. If that reading is already under way (the chat was just
            # opened, or the PDF just finished uploading), let it finish rather than stop it and start again.
            for file in decision.documents:
                if stored_summary(ready[file]):
                    continue
                _, context, _ = summary_plan(database, file, model, live=True, job=job)
                key = context and prefix_key(context.prefix)
                waited = monotonic()
                while key in GATE.reading and monotonic() - waited < 180:
                    job.update('Reading the PDF')
                    yield _event(stage=job.stage)
                    if job.cancelled.is_set():
                        raise AnswerStopped()
                    sleep(0.3)
        with GATE.interactive(), GATE.asking_model():
            if decision.kind == 'reply':
                reply = decision.reply
                shown.append(reply.text)
                sources = list(reply.sources)
                metadata.update(reply.metadata or {})
                yield _event(delta=reply.text, sources=sources)
            elif decision.kind == 'summary':
                metadata['summary_documents'] = list(decision.documents)
                many = len(decision.documents) > 1
                for file in decision.documents:
                    offset = len(sources)
                    if many:
                        heading = f"{'' if not shown else chr(10) * 2}### {ready[file]['name']}\n\n"
                        shown.append(heading)
                        yield _event(delta=heading, sources=sources)
                    saved = stored_summary(ready[file])
                    job.update('Reading the PDF')
                    if saved:
                        scanned_used |= bool(saved.get('scanned'))
                        units, rest = _split_units(saved['text'], final=True)
                        sources = sources + saved['sources']
                        for unit in units:
                            text = renumber(unit, offset)
                            shown.append(text)
                            yield _event(delta=text, sources=sources)
                    else:
                        yield _event(stage='Reading the PDF')
                        produced = False
                        for text, part_sources in generate_summary(database, file, model, job, live=True):
                            produced = True
                            text = renumber(text, offset)
                            shown.append(text)
                            yield _event(delta=text, sources=sources + part_sources)
                            latest = part_sources
                        if produced:
                            sources = sources + latest
                            fresh = database.answer_files([file], SUMMARY_VERSION)
                            scanned_used |= bool(fresh and (stored_summary(fresh[0]) or {}).get('scanned'))
                        else:
                            text = "I couldn't find enough readable text in this PDF to summarize it."
                            shown.append(text)
                            yield _event(delta=text, sources=sources)
            else:
                application.state.last_prefix = full_prefix or (context.prefix if context.mode != 'retrieval' else base_prefix())
                recent = history[-2:] if decision.use_history else None
                suffix = question_suffix(decision.task or question, context, recent)
                verifier = Verifier(context.passages, question, context.vectors, model.embed)
                job.verifier, job.context = verifier, context
                yield _event(stage='Writing')
                limit = 1000 if re.search(r'\b(?:teach|step.by.step|quiz|compare|explain|summari[sz]e|elaborate)\b', question, re.I) else 650
                for text, part_sources in stream_verified(model, context, suffix, verifier, limit):
                    shown.append(text)
                    sources = part_sources
                    yield _event(delta=text, sources=sources)
                if not verifier.accepted and not ''.join(shown).strip():
                    names = sorted({ready[d]['name'] for d in decision.documents})
                    text = not_found(names)
                    shown.append(text)
                    yield _event(delta=text, sources=sources)
                scanned_used |= verifier.cited_scanned
                if verifier.cited_uncertain and not verifier.cited_scanned:
                    note = '\n\n*Some of this comes from a hard-to-read scan, so it is worth checking the highlighted page.*'
                    shown.append(note)
                    yield _event(delta=note, sources=sources)
                timing = {'index': round(marks['index'] - marks['start'], 2), 'context': round(marks['context'] - marks['index'], 2),
                          'warm': getattr(model, 'last_warm_seconds', None), **verifier.timing, 'mode': context.mode,
                          'excerpts': len(context.passages), 'pdf_reading': getattr(model, 'last_read', None),
                          'whole_pdf_later': full_prefix is not None}
                metadata['timing'] = timing
                metadata['removed'] = len(verifier.dropped)
                _LOG.info('answer timing %s removed=%d %s', timing, len(verifier.dropped), verifier.dropped[:4])
                used = {source['filename'] for source in sources}
                if len(used) == 1:
                    metadata['using'] = next(iter(used))
            if scanned_used:
                metadata['ocr'] = True
                yield _event(notice='ocr')
            metadata['seconds'] = round(monotonic() - started, 1)
            answer = tidy(''.join(shown))
            database.save_turn(chat_id, displayed.strip(), answer, tuple(sources), metadata)
        application.state.busy.pop(chat_id, None)
        yield _event(done=True)
        if decision.kind != 'reply' and database.chat_title(chat_id) == 'New chat':
            # Name the chat the way Claude does, from what was asked. A new question takes priority over this.
            namer = Ollama()
            namer.cancelled = YieldToQuestions()
            names = [ready[d]['name'] for d in (decision.documents or ready)]
            try:
                with GATE.interactive():
                    title = chat_title(namer, question, names, answer)
            except AnswerStopped:
                title = None       # the person asked something new; the chat is named after that answer instead
            if title and database.name_chat(chat_id, title):
                yield _event(title=title)
        if full_prefix:
            # Read the whole PDFs once things are quiet, so the next question in this chat uses them. This waits in the
            # background queue: on the warm-up queue it would hold up reading the next chat someone opens.
            application.state.overview_worker.submit(read_in_background, database, list(decision.documents))
    except AnswerStopped:
        if ''.join(shown).strip() and not metadata.get('seconds'):
            database.save_turn(chat_id, displayed.strip(), tidy(''.join(shown)), tuple(sources), {**metadata, 'stopped': True})
        yield _event(stopped=True)
    except ModelError:
        _LOG.warning('Local model request failed', exc_info=True)
        if metadata.get('seconds'):
            return
        if ''.join(shown).strip():
            database.save_turn(chat_id, displayed.strip(), tidy(''.join(shown)), tuple(sources), {**metadata, 'incomplete': True})
            yield _event(done=True)
        else:
            yield _event(error="The local model isn't responding right now. Check that Folio's model server is running, then try again.")
    except Exception:
        _LOG.exception('Answer failed')
        if not metadata.get('seconds'):
            yield _event(error='Something went wrong while answering. Please try again.')
    finally:
        application.state.busy.pop(chat_id, None)


async def chat_question(request):
    chat_id = request.path_params['chat']
    checked_chat(request, chat_id)
    busy = request.app.state.busy
    if request.method != 'POST':
        job = busy.get(chat_id)
        if job is None or job.token != request.query_params.get('job'):
            return JSONResponse({'stage': None})
        if request.method == 'DELETE':
            protect_mutation(request)
            job.cancelled.set()
        return JSONResponse({'stage': 'Stopping' if job.cancelled.is_set() else job.stage})
    data = await body(request)
    question = data.get('question')
    database = store(request)
    selected = [file for file, active in database.chat_files(chat_id).items() if active]
    choice = data.get('choice')
    displayed = question
    if choice is not None:
        messages = database.list_messages(chat_id)
        clarification = messages[-1].metadata if messages and messages[-1].role == 'assistant' else None
        matched = next((item for item in (clarification or {}).get('choices', []) if item['id'] == choice), None)
        if not matched or (choice != 'all' and choice not in selected):
            raise HTTPException(409, 'This choice has expired. Ask your question again.')
        if choice == 'all':
            selected = [file for file in selected if any(item['id'] == file for item in clarification['choices'])]
        else:
            selected = [choice]
        question = clarification.get('question')
        displayed = matched['label']
    if not isinstance(question, str) or not question.strip() or len(question) > 1200:
        raise HTTPException(400, 'Enter a question of up to 1,200 characters.')
    if chat_id in busy:
        raise HTTPException(409, 'This chat is already preparing an answer.')
    if not selected:
        raise HTTPException(400, 'Select PDFs for this chat first.')
    token = data.get('job')
    job = AnswerJob(token if isinstance(token, str) and 1 <= len(token) <= 64 else None)
    busy[chat_id] = job
    events = respond(request.app, database, chat_id, selected, question.strip(), displayed, choice, job)

    async def body_stream():
        finished = False
        try:
            while True:
                chunk = await run_in_threadpool(next, events, None)
                if chunk is None:
                    finished = True
                    break
                yield chunk
        finally:
            if not finished:
                job.cancelled.set()
                with suppress(ValueError):
                    events.close()

    return StreamingResponse(body_stream(), media_type='application/x-ndjson',
                             headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})


app = create_app()
