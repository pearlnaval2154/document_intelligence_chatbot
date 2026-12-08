"""Loopback-only access to the models used by the PDF chatbot.

Answers come from Folio's own llama.cpp model server (see model_server.py), which can save the model's reading
of a PDF to disk and load it back in a fraction of a second. Embeddings come from Ollama.
"""

from contextlib import contextmanager
from hashlib import sha256
import json
import logging
import os
import socket
import sys
from pathlib import Path
from threading import Event, Lock, RLock, Thread, current_thread, local
from time import monotonic
from typing import Any, Iterator

import httpx

# One TLS setup shared by every client: building it per request (loading the certificate store) took about 3 ms each
# time, which added up to a second when a newly uploaded PDF's passages were first counted.
_TLS = httpx.create_ssl_context()

from folio_config import SETTINGS


CHAT_MODEL = os.environ.get("FOLIO_CHAT_MODEL", "qwen3.5:4b-q4_K_M")
EMBED_MODEL = "nomic-embed-text"
OLLAMA_URL = os.environ.get('FOLIO_OLLAMA_URL', 'http://127.0.0.1:11434')
CHAT_URL = os.environ.get('FOLIO_CHAT_URL', 'http://127.0.0.1:11436')
NUM_CTX = 16384
# Saved readings of PDFs (the model's state after reading a prompt prefix), one file per prefix.
KV_DIR = Path(os.environ.get('FOLIO_KV_DIR', Path(__file__).resolve().parent / '.models' / 'kv-cache'))
KV_LIMIT_BYTES = float(os.environ.get('FOLIO_KV_CACHE_GB', '8')) * 1024**3
# Sampling for grounded prose: low temperature for faithfulness, no presence penalty (it pushes the
# model away from repeating the exact figures and names it must quote).
ANSWER_OPTIONS = {"temperature": SETTINGS['temperature'], "top_p": SETTINGS['top_p'], "top_k": SETTINGS['top_k'],
                  "presence_penalty": 0, "repeat_penalty": SETTINGS['repeat_penalty'], "seed": SETTINGS['seed'],
                  "stop": ["<|im_end|>", "<|im_start|>"]}


def required_models_available() -> bool:
    with httpx.Client(verify=_TLS, base_url=OLLAMA_URL, timeout=2.0, trust_env=False) as client:
        response = client.get('/api/tags')
        response.raise_for_status()
        installed = {item.get('name', item.get('model', '')) for item in response.json()['models']}
    if not (EMBED_MODEL in installed or f'{EMBED_MODEL}:latest' in installed):
        return False
    with httpx.Client(verify=_TLS, base_url=CHAT_URL, timeout=2.0, trust_env=False) as client:
        return client.get('/health').status_code == 200


# A stopped reading is saved part-way only past this many newly read tokens (about 10 s of work), because saving makes
# the question that stopped it wait 2-3 s longer.
RESUME_MIN_TOKENS = 3072
_TOKEN_COUNTS: dict = {}
_TOKENIZER: httpx.Client | None = None


def count_tokens(text: str) -> int:
    """Exact token count from the model server's tokenizer (cached). Falls back to a cautious estimate.

    Prompt budgets must be exact: number- and table-heavy pages hold far more tokens per character than prose,
    and a prompt over the context size is refused."""
    cached = _TOKEN_COUNTS.get(text)
    if cached is not None:
        return cached
    global _TOKENIZER
    try:
        if _TOKENIZER is None:      # one kept-open connection: counting a new PDF's passages is many short requests
            _TOKENIZER = httpx.Client(verify=_TLS, base_url=CHAT_URL, timeout=httpx.Timeout(10.0, connect=1.0), trust_env=False)
        response = _TOKENIZER.post('/tokenize', json={'content': text})
        response.raise_for_status()
        count = len(response.json()['tokens'])
    except (httpx.HTTPError, KeyError, ValueError):
        return len(text) * 10 // 26 + 1
    if len(_TOKEN_COUNTS) > 50000:
        _TOKEN_COUNTS.clear()
    _TOKEN_COUNTS[text] = count
    return count


class ModelError(RuntimeError):
    """A local model request could not be completed."""


class AnswerStopped(RuntimeError):
    """The user stopped the active answer."""


class _Gate:
    """Coordinates the single model slot between people asking, chat warm-ups and background work.

    active   answers in progress (background work waits; warm-ups are cancelled once they reach the model)
    warming  chat warm-ups in progress (background work waits)
    """

    def __init__(self):
        self._lock = Lock()
        self.active = 0
        self.asking = 0
        self.warming = 0
        self.last_activity = 0.0
        self.last_prefix = ''          # what the model slot holds
        self.slot_exact = False        # True when the slot holds exactly last_prefix (nothing generated after it)
        self.reading = {}              # prefix key -> (processed, total, started) while a prefix is being read

    @contextmanager
    def interactive(self):
        with self._lock:
            self.active += 1
            self.last_activity = monotonic()
        try:
            yield
        finally:
            with self._lock:
                self.active -= 1
                self.last_activity = monotonic()

    @contextmanager
    def asking_model(self):
        with self._lock:
            self.asking += 1
        try:
            yield
        finally:
            with self._lock:
                self.asking -= 1

    @contextmanager
    def warm_up(self):
        with self._lock:
            self.warming += 1
            self.last_activity = monotonic()
        try:
            yield
        finally:
            with self._lock:
                self.warming -= 1
                self.last_activity = monotonic()

    def idle_for(self) -> float:
        return float('inf') if not self.last_activity else monotonic() - self.last_activity

    def busy(self) -> bool:
        return bool(self.active or self.warming)

    def reading_eta(self, prefix) -> float | None:
        """Seconds until an in-progress read of this prefix finishes, if one is running."""
        state = self.reading.get(prefix_key(prefix))
        if not state:
            return None
        processed, total, started, base = state
        done = processed - base
        if done <= 0:
            return None
        return (total - processed) * (monotonic() - started) / done


GATE = _Gate()


class YieldToInteractive:
    """Cancellation flag for background work: set whenever someone is asking or a chat is warming up."""

    def is_set(self) -> bool:
        return GATE.busy()


class YieldToQuestions:
    """Cancellation flag for chat warm-ups: set once an answer needs the model."""

    def is_set(self) -> bool:
        return GATE.asking > 0


def chat_prompt(system: str, user_prefix: str, user_suffix: str = '') -> tuple[str, str]:
    """Qwen chat-format prompt split into a cacheable prefix and the per-question remainder.

    Raw mode lets the document block end exactly where the question begins, so the server can resume
    from a saved reading at that boundary instead of re-reading the PDFs for every question.
    """
    prefix = f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user_prefix}'
    return prefix, f'{user_suffix}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


def prefix_key(prefix: str) -> str:
    return sha256(f'{CHAT_MODEL}\n{prefix}'.encode()).hexdigest()[:40]


def saved_reading(prefix: str) -> Path | None:
    path = KV_DIR / f'{prefix_key(prefix)}.bin'
    return path if path.is_file() else None


def _trim_saved_readings(keep: Path | None = None):
    try:
        files = sorted(KV_DIR.glob('*.bin'), key=lambda f: f.stat().st_mtime)
        total = sum(f.stat().st_size for f in files)
        for old in files:
            if total <= KV_LIMIT_BYTES:
                break
            if old != keep:
                total -= old.stat().st_size
                old.unlink(missing_ok=True)
    except OSError:
        pass


# One model slot: every read, load and answer holds this for its whole conversation with the server, so a
# question's load-then-answer can never be interleaved with background work.
_MODEL_LOCK = RLock()
_HOLDING = local()                           # per thread: how deeply it holds _MODEL_LOCK
_OWNER = {'what': ''}                        # who holds it now (for the log when a question has to wait)
_LOG = logging.getLogger(__name__)


def _holder_name():
    """'thread: caller < caller < ...' for the code taking the model slot."""
    frame, names = sys._getframe(3), []
    while frame is not None and len(names) < 5:
        if frame.f_code.co_name not in ('__enter__', '_model', 'read', 'warm', 'stream', 'contextmanager'):
            names.append(frame.f_code.co_name)
        frame = frame.f_back
    return f"{current_thread().name}: {' < '.join(names)}"


class Ollama:
    """Client for the local models. (The name is historical: answers now come from Folio's model server.)"""
    cancelled: Event | None = None
    deadline: float | None = None
    audit_sources = False

    def _check_cancelled(self):
        if self.cancelled is not None and self.cancelled.is_set():
            raise AnswerStopped()
        if self.deadline is not None and monotonic() >= self.deadline:
            raise ModelError('The answer time budget expired.')

    @contextmanager
    def _abort_when_cancelled(self, client):
        """Drop the connection as soon as cancellation is requested, even while the server is still reading
        the prompt (no tokens arrive then, so checking between tokens would leave the next request queued).

        The socket is shut down, not just closed: on macOS closing a socket does not wake a thread blocked
        reading from it, which left a cancelled request hanging until its two-minute timeout.
        """
        held = {}
        if self.cancelled is None:
            yield held
            return
        done = Event()

        def watch():
            while not done.wait(0.1):
                if self.cancelled.is_set():
                    connection = held.get('socket')
                    if connection is not None:
                        try:
                            connection.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                    client.close()
                    return
        Thread(target=watch, daemon=True).start()
        try:
            yield held
        except Exception:
            if self.cancelled.is_set():
                raise AnswerStopped() from None
            raise
        finally:
            done.set()

    @staticmethod
    def _hold_socket(held, response):
        stream = response.extensions.get('network_stream')
        connection = stream.get_extra_info('socket') if stream is not None else None
        if connection is not None:
            held['socket'] = connection

    def _timeout(self, default=300.0):
        remaining = max(.05, self.deadline - monotonic()) if self.deadline is not None else default
        return httpx.Timeout(remaining, connect=min(2.0, remaining))

    def _request(self, path: str, body: dict | None = None) -> dict[str, Any]:
        self._check_cancelled()
        try:
            with httpx.Client(verify=_TLS, base_url=OLLAMA_URL, timeout=self._timeout(), trust_env=False) as client, \
                    self._abort_when_cancelled(client):
                response = client.get(path) if body is None else client.post(path, json=body)
                response.raise_for_status()
                result = response.json()
        except httpx.ConnectError as exc:
            raise ModelError("Ollama is not running on this Mac. Start the app with ./run.sh.") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404 and body and body.get("model"):
                raise ModelError(f"Local model missing. Install {body['model']} using the README setup command.") from exc
            raise ModelError("Ollama could not complete the request. Check the local Ollama logs.") from exc
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            if self.cancelled is not None and self.cancelled.is_set():
                raise AnswerStopped() from None
            raise ModelError("The local model timed out or returned an unreadable response.") from exc
        if not isinstance(result, dict):
            raise ModelError("The local model returned an unreadable response.")
        return result

    # -- model server (answers)
    def _completion(self, body: dict) -> Iterator[dict]:
        """Stream server-sent events from the model server's /completion endpoint."""
        self._check_cancelled()
        try:
            with httpx.Client(verify=_TLS, base_url=CHAT_URL, timeout=self._timeout(120.0), trust_env=False) as client, \
                    self._abort_when_cancelled(client) as held, \
                    client.stream('POST', '/completion', json={'id_slot': 0, 'cache_prompt': True, 'stream': True, **body}) as response:
                self._hold_socket(held, response)
                if self.cancelled is not None and self.cancelled.is_set():
                    raise AnswerStopped()
                response.raise_for_status()
                for line in response.iter_lines():
                    self._check_cancelled()
                    if not line.startswith('data: '):
                        continue
                    event = json.loads(line[6:])
                    if event.get('error'):
                        raise ModelError('The local model stopped unexpectedly.')
                    yield event
                    if event.get('stop'):
                        return
        except httpx.ConnectError as exc:
            raise ModelError("Folio's model server is not running. Start the app with ./run.sh.") from exc
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            if self.cancelled is not None and self.cancelled.is_set():
                raise AnswerStopped() from None
            if isinstance(exc, ModelError):
                raise
            raise ModelError("The local model timed out or returned an unreadable response.") from exc

    def _slot(self, action: str, path: Path) -> bool:
        try:
            with httpx.Client(verify=_TLS, base_url=CHAT_URL, timeout=httpx.Timeout(60.0, connect=2.0), trust_env=False) as client:
                response = client.post(f'/slots/0?action={action}', json={'filename': path.name})
                return response.status_code == 200
        except httpx.HTTPError:
            return False

    @contextmanager
    def _model(self):
        """Take the model slot, giving up if this request is cancelled while it waits.

        A wait of more than 3 seconds is logged with whoever held the slot, so a slow answer can be traced.
        """
        started, seen = monotonic(), set()
        while not _MODEL_LOCK.acquire(timeout=0.1):
            if monotonic() - started > 3 and _OWNER['what']:
                seen.add(_OWNER['what'])
            self._check_cancelled()
        depth = getattr(_HOLDING, 'depth', 0)
        if depth == 0:
            if seen:
                _LOG.warning('Waited %.1f s for the model while it was held by %s', monotonic() - started, '; '.join(seen))
            _OWNER['what'] = _holder_name()
        _HOLDING.depth = depth + 1
        try:
            yield
        finally:
            _HOLDING.depth = depth
            if depth == 0:
                _OWNER['what'] = ''
            _MODEL_LOCK.release()

    def is_ready(self, prefix: str) -> bool:
        """True when this prefix can be used without reading it again."""
        return (GATE.last_prefix == prefix) or saved_reading(prefix) is not None

    def read(self, prefix: str, progress=None, save=True) -> None:
        """Make the model slot hold exactly this prefix: load a saved reading, or read it and save the result."""
        with self._model():
            if GATE.last_prefix == prefix and GATE.slot_exact:
                self.last_read = 'held'
                return
            path = saved_reading(prefix)
            if path is not None and self._slot('restore', path):
                os.utime(path)
                GATE.last_prefix, GATE.slot_exact = prefix, True
                self.last_read = 'restored'
                return
            self.last_read = 'read'
            key = prefix_key(prefix)
            part = KV_DIR / f'{key}.part.bin'
            started = monotonic()
            GATE.last_prefix, GATE.slot_exact = '', False
            if save and part.is_file():
                # An earlier reading of this prompt was stopped part-way: continue from where it stopped. The server
                # checks the loaded tokens against the prompt, so only the unread rest is processed.
                if self._slot('restore', part):
                    self.last_read = 'resumed'
                else:
                    part.unlink(missing_ok=True)
            finished = stopped = False
            new = 0
            try:
                for event in self._completion({'prompt': prefix, 'n_predict': 0, 'return_progress': True,
                                               **{k: v for k, v in ANSWER_OPTIONS.items() if k != 'stop'}}):
                    state = event.get('prompt_progress')
                    if state:
                        finished = state['processed'] >= state['total']
                        new = state['processed'] - state.get('cache', 0)
                        GATE.reading[key] = (state['processed'], state['total'], started, state.get('cache', 0))
                        if progress:
                            progress(new, state['total'] - state.get('cache', 0))
            except AnswerStopped:
                if not finished:
                    if save and new >= RESUME_MIN_TOKENS:
                        # Someone is asking: keep what was read so far (2-3 s to save) so the next attempt
                        # continues from here. A long PDF is otherwise never read whole while people keep asking.
                        KV_DIR.mkdir(parents=True, exist_ok=True)
                        if self._slot('save', part):
                            _trim_saved_readings(part)
                    raise
                # Stopped just as the reading was complete: the slot holds all of it, so keep and save it now
                # (about a second) instead of reading the whole prompt again later.
                stopped = True
            finally:
                GATE.reading.pop(key, None)
            GATE.last_prefix, GATE.slot_exact = prefix, True
            self.last_read_seconds = round(monotonic() - started, 2)
            if save:
                KV_DIR.mkdir(parents=True, exist_ok=True)
                if self._slot('save', KV_DIR / f'{key}.bin'):
                    _trim_saved_readings(KV_DIR / f'{key}.bin')
                    part.unlink(missing_ok=True)
            if stopped:
                raise AnswerStopped()

    def warm(self, prefix: str, progress=None) -> None:
        """Read (or load) a prompt prefix so the next request that starts with it skips re-reading it."""
        self.read(prefix, progress)

    def stream(self, prefix: str, suffix: str, limit: int = 700, base: str = '') -> Iterator[str]:
        """Stream text for prefix + suffix, loading or reading the prefix first.

        base, when given, is a shorter shared start of prefix (the instructions). Loading it first means a new
        set of retrieved excerpts only costs reading the excerpts themselves.
        """
        started = monotonic()
        with self._model():
            if base and prefix.startswith(base) and base != prefix and not self.is_ready(prefix):
                self.read(base)
                # Retrieved excerpts change with every question, so they are read but not saved.
                self.read(prefix, save=False)
            else:
                self.read(prefix)
            self.last_warm_seconds = round(monotonic() - started, 2)
            GATE.slot_exact = False
            for event in self._completion({'prompt': prefix + suffix, 'n_predict': limit, **ANSWER_OPTIONS}):
                text = event.get('content', '')
                if text:
                    yield text

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Kept loaded for a day: after a break the next question would otherwise wait for it to load again.
        data = self._request("/api/embed", {"model": EMBED_MODEL, "input": texts, "truncate": False, "keep_alive": "24h"})
        if len(data.get("embeddings", [])) != len(texts):
            raise ModelError("Ollama returned the wrong number of embeddings.")
        return data["embeddings"]
