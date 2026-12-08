"""Persistent FAISS vector index for the whole Library.

Every passage embedding is stored once in a FAISS inner-product index (vectors are L2-normalised, so the inner
product is cosine similarity) that is saved next to the SQLite database. Searches are filtered to the PDFs
selected in a chat with an ID selector, so one index serves every chat. Exact (flat) search is used: at tens of
thousands of passages it still answers in milliseconds; beyond about a million, swap in an HNSW index.
"""

import json
import os
from pathlib import Path
from threading import Lock

import numpy as np

# macOS: the PyTorch and FAISS wheels each bundle their own OpenMP runtime. Loading FAISS first crashes, and a
# second runtime aborts unless allowed. Load PyTorch first, allow the duplicate, and keep FAISS single-threaded
# (exact search over tens of thousands of vectors takes milliseconds on one core). Linux builds share one runtime.
#
# The thread limit is per thread in OpenMP, so it is set before every FAISS call (single_threaded()). Without it,
# a search from a web worker thread started an 8-thread team in FAISS's runtime while PyTorch's runtime was busy
# reading a PDF (layout model) or checking an answer, and both froze.
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import torch  # noqa: E402,F401
import faiss  # noqa: E402


def single_threaded():
    """Keep FAISS out of OpenMP in the calling thread (see above). Cheap; call before every FAISS operation."""
    faiss.omp_set_num_threads(1)


single_threaded()

_SLOT_BITS = 20          # passage ids are (file slot << 20) | passage number: up to ~1M passages per file
FORMAT = 3               # matches retrieval.PASSAGE_FORMAT_VERSION; an index of another format is rebuilt


class VectorStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta_path = self.path.with_suffix('.faiss.json')
        self._lock = Lock()
        self.index = None
        self.meta = {'files': {}, 'next_slot': 1, 'format': FORMAT}
        try:
            if self.path.is_file() and self.meta_path.is_file():
                meta = json.loads(self.meta_path.read_text())
                if meta.get('format') == FORMAT:
                    single_threaded()
                    self.index = faiss.read_index(str(self.path))
                    self.meta = meta
        except Exception:
            self.index, self.meta = None, {'files': {}, 'next_slot': 1, 'format': FORMAT}

    def _save(self):
        temporary = self.path.with_suffix('.faiss.tmp')
        single_threaded()
        faiss.write_index(self.index, str(temporary))
        temporary.replace(self.path)
        self.meta_path.write_text(json.dumps(self.meta))

    def ensure(self, file: str, revision: int, matrix: np.ndarray) -> int:
        """Make sure this file's current vectors are in the index; returns its slot."""
        with self._lock:
            single_threaded()
            entry = self.meta['files'].get(file)
            if entry and entry['revision'] == revision and entry['count'] == len(matrix) and self.index is not None:
                return entry['slot']
            if self.index is None:
                self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(matrix.shape[1]))
            if entry:
                self.index.remove_ids(np.arange(entry['slot'] << _SLOT_BITS, (entry['slot'] << _SLOT_BITS) + entry['count'], dtype=np.int64))
            slot = entry['slot'] if entry else self.meta['next_slot']
            if not entry:
                self.meta['next_slot'] += 1
            ids = (slot << _SLOT_BITS) + np.arange(len(matrix), dtype=np.int64)
            self.index.add_with_ids(np.ascontiguousarray(matrix, dtype=np.float32), ids)
            self.meta['files'][file] = {'slot': slot, 'revision': revision, 'count': len(matrix)}
            self._save()
            return slot

    def prune(self, keep: set):
        """Drop files that are no longer in the Library."""
        with self._lock:
            single_threaded()
            gone = [f for f in self.meta['files'] if f not in keep]
            for file in gone:
                entry = self.meta['files'].pop(file)
                self.index.remove_ids(np.arange(entry['slot'] << _SLOT_BITS, (entry['slot'] << _SLOT_BITS) + entry['count'], dtype=np.int64))
            if gone:
                self._save()

    def searcher(self, layout):
        """A search function over one chat's passages. layout lists (file, number of passages) in the order the
        chat's EvidenceIndex holds them, so positions in that index map to ids in this one."""
        slots, offsets, position = [], [], 0
        for file, count in layout:
            slots.append(self.meta['files'][file]['slot'])
            offsets.append(position)
            position += count
        to_id = {}
        for slot, offset, (_, count) in zip(slots, offsets, layout):
            for i in range(count):
                to_id[offset + i] = (slot << _SLOT_BITS) | i
        to_position = {v: k for k, v in to_id.items()}

        def search(vector, eligible, k):
            ids = np.asarray([to_id[i] for i in eligible], dtype=np.int64)
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(ids))
            with self._lock:
                single_threaded()
                scores, found = self.index.search(vector[None, :].astype(np.float32), min(k, len(ids)), params=params)
            return [(to_position[int(i)], float(s)) for i, s in zip(found[0], scores[0]) if int(i) in to_position]
        return search
