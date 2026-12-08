"""Folio's tunable settings in one place.

Defaults below were chosen from the experiments in eval/ (see eval/REPORT.md). Override them in folio.toml
next to this file, or with FOLIO_<NAME> environment variables (for example FOLIO_CHUNK_CHARS=800).
"""

import os
from pathlib import Path
import tomllib

DEFAULTS = {
    # Chunking: passage length in characters and how much of the previous passage each one repeats.
    'chunk_chars': 1280,
    'chunk_overlap': 0,
    # Retrieval: candidates taken from keyword (BM25) and vector (FAISS) search before fusion, and reranking.
    'candidates': 24,
    'rerank': False,
    'rerank_model': 'ms-marco-MiniLM-L-6-v2',
    'rerank_pool': 30,
    # Prompt budgets in tokens: PDFs up to full_budget are sent whole; larger ones as retrieved excerpts.
    'full_budget': 10500,
    'retrieval_budget': 1600,
    # PDFs larger than full_budget are read in windows of that size after upload; a question loads the best one.
    'windows': True,
    # Answer sampling. Low temperature keeps answers close to the PDF; a fixed seed makes them repeatable.
    'temperature': 0.3,
    'top_p': 0.9,
    'top_k': 40,
    'repeat_penalty': 1.05,
    'seed': 7,
}

_FILE = Path(__file__).resolve().parent / 'folio.toml'


def _load():
    settings = dict(DEFAULTS)
    if _FILE.is_file():
        settings.update(tomllib.loads(_FILE.read_text()))
    for key, default in DEFAULTS.items():
        raw = os.environ.get(f'FOLIO_{key.upper()}')
        if raw is not None:
            settings[key] = raw.lower() in ('1', 'true', 'yes') if isinstance(default, bool) else type(default)(raw)
    return settings


SETTINGS = _load()
