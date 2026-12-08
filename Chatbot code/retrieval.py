"""Page-aware passage construction and hybrid search for a local workspace."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import math
import re
import unicodedata

import numpy as np

from folio_config import SETTINGS
from local_model import ModelError, Ollama, count_tokens
from workspace_store import Document


PASSAGE_CHARS = SETTINGS['chunk_chars']
_WORDS = re.compile(r"[\w]+(?:[.-][\w]+)*")
_QUESTION_BOUNDARY = re.compile(r"(?im)(?=^\s*(?:Q(?:uestion)?\s*\d+\s*[:.)]))")
_COMPARE = re.compile(r"\b(compare|comparison|contrast|both|each|across|versus|differ|difference|newer|older)\b", re.I)
_STOP = frozenset("a an and are at be by can did do does for from had has have how i in is it me of on or our show tell that the their there these they this to was were what when where which who why will with you your pdf pdfs document documents file files about question answer page pages first second last section explain teach simply summarize summarise summary please source based according selected only exact give using more".split())
# These words can describe what the user wants from a document without
# identifying a topic. Keep them in search once the source is known.
_ROUTING_GENERIC = frozenset("""
    any another anything best better both change changed choice common contact
    correct cost costs could cover deadline decision detail difference different example
    expect expected explain focus format happen happened help highlight
    important include included information key know list main mandatory mean
    needed next note notes number offer option overview part parts plan plans point prior prioritize so
    process recommend recommendation recommending required requirement responsible
    restriction right risk risks role roles rundown say second should start step steps still takeaway
    them thing those time times timeline today use used useful wrong would
""".split())
_ORDINALS = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'last': -1, 'final': -1}
_PAGE = re.compile(r"\b(?:page\s+(\d{1,3})|((?:first|second|third|fourth|last|final))(?:\s+\w+){0,2}\s+page)\b", re.I)
_SECTION = re.compile(r"\b(?:in|within|from|under|of)\s+(?:the\s+)?([\w& -]{2,45}?)\s+(?:section|chapter|part)\b", re.I)
_SECTION_HEAD = re.compile(r"(?im)^(?:chapter|section|part|unit|(?:[\w -]{2,55}\s+(?:of|for|on)))\s*[: -]?\s+[^\n]{2,75}$")


@dataclass(frozen=True)
class Passage:
    document_id: str
    filename: str
    page: int
    text: str
    section: str = ''
    uncertain: bool = False
    scanned: bool = False       # from a page without a text layer (OCR): no citation link


def _tokenize(text: str) -> list[str]:
    words = _WORDS.findall(unicodedata.normalize('NFKC', text).casefold())
    return [word[:-1] if len(word) > 5 and word.endswith('s') and not word.endswith('ss') else word
            for word in words if word not in _STOP]


def topic_terms(text: str) -> set[str]:
    return set(_tokenize(text)) - _ROUTING_GENERIC


def physical_page(question):
    match = _PAGE.search(question)
    if match:
        return int(match[1]) if match[1] else _ORDINALS[match[2].casefold()]


def constraint_terms(question):
    match = _SECTION.search(question)
    if match:
        return set(_tokenize(match[1]))
    return set()


def _carry(passage: str, overlap: int, size: int) -> str:
    """Text repeated at the start of the next passage: its last lines, up to overlap characters.

    With no overlap set, only a short last line (usually a heading or the lead-in to a list) is carried."""
    lines = passage.split("\n")
    if overlap <= 0:
        tail = lines[-1]
        return tail if len(tail) <= 220 else ""
    kept = []
    for line in reversed(lines[1:]):
        if sum(map(len, kept)) + len(line) > overlap:
            break
        kept.insert(0, line)
    if not kept and len(lines) > 1:
        words = lines[-1][-overlap:].split(" ", 1)
        kept = [words[-1]] if len(words) > 1 else []
    tail = "\n".join(kept)
    return tail if len(tail) < size // 2 else ""


def _split_passages(text: str, size: int = None, overlap: int = None):
    size = size or PASSAGE_CHARS
    overlap = SETTINGS['chunk_overlap'] if overlap is None else overlap
    for section in _QUESTION_BOUNDARY.split(text):
        passage = ""
        for line in section.splitlines():
            line = line.strip()
            while len(line) > size:
                cut = line.rfind(" ", 0, size)
                cut = cut if cut > size // 2 else size
                if passage:
                    yield passage
                    passage = ""
                yield line[:cut]
                line = line[max(1, cut - max(200, overlap)):].lstrip()
            if passage and len(passage) + len(line) + 1 > size:
                yield passage
                tail = _carry(passage, overlap, size)
                passage = tail if len(tail) + len(line) + 1 <= size else ""
            if line:
                passage = f"{passage}\n{line}".strip()
        if passage:
            yield passage


PASSAGE_FORMAT_VERSION = 3          # 3: chunks are searched with their section heading


def indexed_text(passage) -> str:
    """The text a passage is searched by: with its section heading when the chunk itself doesn't show it, so
    "Accuracy: 70.73%" under "Stock Price Prediction of MICROSOFT" can be found by asking about Microsoft."""
    if passage.section and passage.section not in passage.text[:200]:
        return f'{passage.section}\n{passage.text}'
    return passage.text


def estimate_tokens(text: str) -> int:
    """Tokens in a passage, counted by the answer model's own tokenizer (see local_model.count_tokens)."""
    return count_tokens(text)


def _table_rows(table) -> list[str]:
    """Join table rows, collapsing merged cells that the extractor repeats across columns."""
    rows, previous = [], None
    for row in table:
        cells = []
        for cell in row:
            if not cells or cell != cells[-1]:
                cells.append(cell)
        line = " | ".join(cells)
        if line != previous:
            rows.append(line)
        previous = line
    return rows or [""]


def document_passages(documents: Sequence[Document], size: int = None, overlap: int = None) -> list[Passage]:
    passages = []
    for document in documents:
        section = ''
        for page in document.extraction.pages:
            heading = next((m.group() for m in _SECTION_HEAD.finditer(page.text[:340])), None)
            if heading:
                section = heading.strip()
            for text in _split_passages(page.text, size, overlap):
                passages.append(Passage(document.id, document.filename, page.number, text, section, page.uncertain,
                                        page.scanned))
            for index, table in enumerate(page.tables):
                caption = page.table_captions[index] if index < len(page.table_captions) else ""
                label = caption or f"Table {index + 1} on this page"
                if index + 1 in page.tables_needing_review:
                    label += " (check exact figures against the original page)"
                cleaned = _table_rows(table)
                header = cleaned[0]
                # Repeat the column labels when a table is long enough to need multiple passages.
                for rows in range(0, max(1, len(cleaned) - 1), 5):
                    body = "\n".join(cleaned[1 + rows:6 + rows])
                    for text in _split_passages(f"{label}\n{header}\n{body}", size, overlap):
                        passages.append(Passage(document.id, document.filename, page.number, text, section,
                                                page.uncertain or index + 1 in page.tables_needing_review, page.scanned))
    return passages


class EvidenceIndex:
    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages
        self.terms = [Counter(_tokenize(indexed_text(passage))) for passage in passages]
        frequencies = Counter(term for row in self.terms for term in row)
        self.idf = {term: math.log(1 + (len(passages) - count + 0.5) / (count + 0.5)) for term, count in frequencies.items()}
        self.lengths = [row.total() for row in self.terms]
        self.average_length = max(1, sum(self.lengths) / max(1, len(passages)))
        self.vectors = None
        self.embedding_warning = ""
        self._faiss = None
        self.dense = None          # optional external vector search: (query vector, eligible ids, k) -> ids
        self.rerank = SETTINGS['rerank']

    def named_documents(self, question):
        query = ' '.join(_WORDS.findall(question.casefold()))
        return {p.document_id for p in self.passages
                if (stem := ' '.join(_WORDS.findall(p.filename.lower().removesuffix('.pdf'))))
                and re.search(rf'\b{re.escape(stem)}\b', query)}

    def route(self, question):
        names = self.named_documents(question)
        if names:
            return names
        terms = topic_terms(question)
        if not terms:
            return set()
        hits = {}
        for index, passage in enumerate(self.passages):
            matching = terms.intersection(self.terms[index])
            if matching:
                hits.setdefault(passage.document_id, set()).update(matching)
        ranked = sorted(((sum(self.idf[t] for t in match), doc, match) for doc, match in hits.items()), reverse=True)
        if not ranked:
            return set()
        top, doc, match = ranked[0]
        if len(ranked) == 1 or (len(match) >= 2 and top >= 1.65 * ranked[1][0]):
            return {doc}
        return set()

    def has_lexical_topic(self, question, documents=None):
        terms = {term for term in topic_terms(question) if len(term) >= 4}
        return any((documents is None or passage.document_id in documents) and not terms.isdisjoint(row)
                   for passage, row in zip(self.passages, self.terms))

    def prepare_embeddings(self, model: Ollama, progress=None) -> None:
        if self.vectors is not None or not self.passages or self.embedding_warning:
            return
        try:
            vectors = []
            for start in range(0, len(self.passages), 24):
                vectors += model.embed([f"search_document: {indexed_text(p)}" for p in self.passages[start:start + 24]])
                if progress:
                    progress(len(vectors), len(self.passages))
            matrix = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            self.vectors = matrix / np.maximum(norms, 1e-12)
        except (ModelError, TypeError, ValueError):
            self.embedding_warning = "Semantic search is unavailable. This chat is using keyword search."

    def _vector_search(self, vector, eligible, k):
        """Top-k passages by cosine similarity, using a FAISS inner-product index over normalised vectors."""
        if self.dense is not None:
            return self.dense(vector, eligible, k)
        from folio_vectors import faiss, single_threaded
        single_threaded()
        if self._faiss is None or self._faiss.ntotal != len(self.vectors):
            self._faiss = faiss.IndexFlatIP(self.vectors.shape[1])
            self._faiss.add(np.ascontiguousarray(self.vectors, dtype=np.float32))
        params = None
        if len(eligible) < len(self.vectors):
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(np.asarray(eligible, dtype=np.int64)))
        scores, ids = self._faiss.search(vector[None, :].astype(np.float32), min(k, len(eligible)), params=params)
        return [(int(i), float(score)) for i, score in zip(ids[0], scores[0]) if i >= 0]

    def search(self, question: str, model: Ollama, limit: int = 9, *, documents=None) -> list[Passage]:
        names = self.named_documents(question)
        if names and documents is None:
            documents = names
        eligible = [i for i, p in enumerate(self.passages) if documents is None or p.document_id in documents]
        page = physical_page(question)
        section = constraint_terms(question)
        if page is not None:
            last = {}
            for i in eligible:
                p = self.passages[i]
                last[p.document_id] = max(last.get(p.document_id, 0), p.page)
            eligible = [i for i in eligible if self.passages[i].page == (page if page >= 0 else last[self.passages[i].document_id])]
        if section:
            scoped = [i for i in eligible if section <= set(_tokenize(self.passages[i].section))]
            eligible = scoped or [i for i in eligible if section <= self.terms[i].keys()]
        if (page is not None or section) and not eligible:
            return []
        query = set(_tokenize(question))
        if section:
            query = query - section or query
        scores = []
        for index in eligible:
            row = self.terms[index]
            norm = 1.5 * (0.25 + 0.75 * self.lengths[index] / self.average_length)
            value = sum(self.idf[term] * (frequency * 2.5 / (frequency + norm)) for term in query if (frequency := row[term]))
            if value:
                scores.append((value, index))
        candidates = SETTINGS['candidates']
        lexical = [index for _, index in sorted(scores, key=lambda item: -item[0])[:candidates]]
        dense = []
        if eligible and self.vectors is not None:
            try:
                vector = np.asarray(model.embed([f"search_query: {question}"])[0], dtype=np.float32)
                vector = vector / max(np.linalg.norm(vector), 1e-12)
                dense = [i for i, score in self._vector_search(vector, eligible, candidates) if score >= 0.25]
            except (ModelError, TypeError, ValueError):
                self.embedding_warning = "Semantic search is unavailable for this question. Keyword results are shown."
        fused: Counter = Counter()
        for ranking in (lexical, dense):
            for rank, index in enumerate(ranking, 1):
                fused[index] += 1 / (35 + rank)
        ordered = [index for index, _ in fused.most_common()]
        if self.rerank and len(ordered) > 1:
            ordered = rerank(question, ordered, [self.passages[i].text for i in ordered[:SETTINGS['rerank_pool']]])
        selected = []
        if _COMPARE.search(question):
            seen = set()
            for index in ordered:
                document_id = self.passages[index].document_id
                if document_id not in seen:
                    selected.append(index)
                    seen.add(document_id)
                    if len(selected) >= limit:
                        break
        selected.extend(index for index in ordered if index not in selected)
        if page is not None:
            selected.extend(i for i in eligible if i not in selected)
        return [self.passages[index] for index in selected[:limit]]


_RERANKER = None


def rerank(question, ordered, texts):
    """Reorder the first len(texts) candidates with a cross-encoder that reads question and passage together."""
    global _RERANKER
    try:
        if _RERANKER is None:
            from pathlib import Path
            import torch
            from sentence_transformers import CrossEncoder
            path = Path(__file__).resolve().parent / '.models' / 'hf' / SETTINGS['rerank_model']
            # On Apple silicon the CPU build of PyTorch returns NaN for this model, so use the GPU (MPS).
            device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
            _RERANKER = CrossEncoder(str(path), device=device)
        scores = _RERANKER.predict([(question, text[:2000]) for text in texts], batch_size=32, show_progress_bar=False)
        if not np.all(np.isfinite(scores)):
            return ordered
    except Exception:
        return ordered          # reranking is an improvement, never a requirement
    head = [index for _, index in sorted(zip(scores, ordered[:len(texts)]), key=lambda item: -item[0])]
    return head + ordered[len(texts):]
