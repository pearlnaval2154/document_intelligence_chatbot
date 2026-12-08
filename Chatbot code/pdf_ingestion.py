"""Extract evidence and render original pages from local PDF bytes."""

from collections import Counter
from contextlib import closing
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cache
from io import BytesIO
import os
from pathlib import Path
import re
from threading import Lock
import unicodedata

from pypdf import PdfReader

import logging


def _quiet_libraries():
    """Silence harmless library chatter in the terminal: RapidOCR warns for every image region on a page that
    holds no text (pictures, blank margins), and model loading draws progress bars. Real errors still show."""
    for name in ('RapidOCR', 'docling.models.stages.ocr.rapid_ocr_model'):
        logging.getLogger(name).setLevel(logging.ERROR)
    try:
        from transformers.utils import logging as transformers_logging
        transformers_logging.disable_progress_bar()
    except Exception:
        pass


try:
    import rapidocr.utils.log  # noqa: F401  (its import sets the logger to INFO; quieten it afterwards)
except Exception:
    pass
_quiet_libraries()


MAX_FILE_MIB = 50
MAX_PAGES = 500
TEXT_QUALITY_VERSION = 3
ARTIFACTS_PATH = Path(os.environ.get('FOLIO_DOCLING_MODELS', Path(__file__).resolve().parent / '.models' / 'docling')).resolve()
_PDFIUM_LOCK = Lock()
_NUMBER = re.compile(r"[+-]?\d+(?:[.,]\d+)*%?\*?")
_LIST_ITEM = re.compile(r"^\s*(?:\([a-z0-9]{1,5}\)|(?:\d{1,3}|[a-z])[.)]|[•●])\s+\S", re.I | re.M)
_COLUMN_GAP = re.compile(r"\S {10,}\S")


class ExtractionMode(StrEnum):
    ADVANCED = "OCR and tables (Docling)"
    TEXT = "Selectable text (pypdf)"


class IngestionError(ValueError):
    """An upload or parser failure that can be displayed to the user.

    code says what the person can do about it: 'not_pdf', 'password', 'too_many_pages', 'too_large',
    'empty', 'scanned' or 'failed' (anything else, retried by Folio before it is shown).
    """

    def __init__(self, message, code='failed'):
        super().__init__(message)
        self.code = code


def clean_text(text: str) -> str:
    """Valid, normalised text. Some PDFs yield half of a two-part character (for example the maths letter 𝑥),
    which SQLite cannot store; pair the halves where possible and replace the rest."""
    if not text:
        return text
    if any('\ud800' <= char <= '\udfff' for char in text):
        text = text.encode('utf-16', 'surrogatepass').decode('utf-16', 'replace')
    return text


def _clean_page(page: 'Page') -> 'Page':
    tables = tuple(tuple(tuple(clean_text(cell) for cell in row) for row in table) for table in page.tables)
    return replace(page, text=clean_text(page.text), tables=tables,
                   table_captions=tuple(clean_text(caption) for caption in page.table_captions))


@dataclass(frozen=True)
class Page:
    number: int
    text: str
    tables: tuple[tuple[tuple[str, ...], ...], ...] = ()
    table_captions: tuple[str, ...] = ()
    tables_needing_review: tuple[int, ...] = ()
    uncertain: bool = False
    scanned: bool = False       # no selectable text layer: read with OCR, so answers can't link to exact text

    @property
    def has_content(self) -> bool:
        return bool(self.text or self.tables)


@dataclass(frozen=True)
class Extraction:
    pages: tuple[Page, ...]
    warning: str = ""


def extract_pdf(data: bytes, mode: ExtractionMode) -> Extraction:
    reader, page_count = open_pdf(data)
    if mode == ExtractionMode.TEXT:
        return _extract_text(reader)
    pages, warnings = [], []
    for chunk, warning in read_pages(data, reader, page_count):
        pages.extend(chunk)
        warnings.extend([warning] if warning else [])
    return Extraction(tuple(pages), ' '.join(dict.fromkeys(warnings)))


def open_pdf(data: bytes):
    """Check that the bytes are a readable, unlocked PDF Folio can take on, and return (reader, page count)."""
    if not data:
        raise IngestionError("This file is empty.", 'empty')
    if len(data) > MAX_FILE_MIB * 1024**2:
        raise IngestionError(f"This file is larger than {MAX_FILE_MIB} MB.", 'too_large')
    if not data.lstrip()[:1024].startswith(b"%PDF-") and b"%PDF-" not in data[:1024]:
        raise IngestionError("This file isn't a PDF.", 'not_pdf')
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise IngestionError("This file is password protected.", 'password')
        page_count = len(reader.pages)
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError("This PDF is damaged and can't be opened.", 'damaged') from exc
    if page_count < 1:
        raise IngestionError("This PDF has no pages.", 'empty')
    if page_count > MAX_PAGES:
        raise IngestionError(f"This PDF has {page_count:,} pages. Folio reads up to {MAX_PAGES} pages per PDF.",
                             'too_many_pages')
    return reader, page_count


CHUNK_PAGES = 2       # pages per Docling call: small enough that progress moves every few seconds


def native_text(reader, number: int) -> str:
    try:
        return clean_text((reader.pages[number - 1].extract_text() or '').strip())
    except Exception:
        return ''


def read_pages(data: bytes, reader, page_count: int, chunk=CHUNK_PAGES):
    """Yield (pages, warning) a few pages at a time, so callers can report real progress on long PDFs.

    Each chunk is read with layout, table and OCR models. A chunk that fails is retried page by page, and a
    page that still fails falls back to its text layer (marked as hard to read) rather than failing the file.
    """
    if not ARTIFACTS_PATH.is_dir():
        raise IngestionError("Install the Docling models using the setup command in the README.", 'failed')
    budget = [3]          # full-page OCR retries for garbled pages, shared across the whole document
    for start in range(1, page_count + 1, chunk):
        end = min(page_count, start + chunk - 1)
        try:
            pages, warning = _extract_range(data, start, end)
        except Exception:
            pages, warning = [], ''
            for number in range(start, end + 1):
                try:
                    pages.extend(_extract_range(data, number, number)[0])
                except Exception:
                    text = native_text(reader, number)
                    pages.append(Page(number, text, uncertain=True))
                    warning = 'Some pages could only be read from their text layer.'
        part = Extraction(tuple(pages))
        part = repair_list_order(data, part, reader)
        part = recover_extraction(data, part, reader, budget=budget)
        part = restore_clipped_text(data, part, reader)
        yield [_clean_page(page) for page in part.pages], warning


def repair_list_order(data: bytes, extraction: Extraction, reader: PdfReader | None = None) -> Extraction:
    """Prefer position-sorted native text for visibly displaced list items."""
    reader = reader if reader is not None else PdfReader(BytesIO(data))
    pages = []
    for page in extraction.pages:
        text = page.text
        try:
            native_page = reader.pages[page.number - 1]
            plain = native_page.extract_text()
            native_items = len(_LIST_ITEM.findall(plain))
            if native_items >= 3:
                layout = native_page.extract_text(extraction_mode="layout", layout_mode_space_vertically=False)
                layout_items = len(_LIST_ITEM.findall(layout))
                # Geometric line order works for single-column lists. Keep Docling's
                # column and OCR handling if the native layer offers weaker evidence.
                multicolumn = sum(bool(_COLUMN_GAP.search(line)) for line in layout.splitlines()) >= 3
                if (
                    layout_items >= native_items
                    and layout_items > len(_LIST_ITEM.findall(text))
                    and len(layout) >= len(text) * 0.85
                    and not multicolumn
                ):
                    text = "\n".join(line.strip() for line in layout.splitlines()).strip()
        except Exception:
            # The original page evidence is still available if the text layer fails.
            pass
        pages.append(replace(page, text=text) if text != page.text else page)
    return replace(extraction, pages=tuple(pages))


def _extract_text(reader: PdfReader) -> Extraction:
    pages = []
    failed = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text().strip()
        except Exception:
            text = ""
            failed.append(number)
        pages.append(Page(number, text))
    warning = ""
    if failed:
        warning = "Text extraction failed on pages " + ", ".join(map(str, failed)) + "."
    return Extraction(tuple(pages), warning)


def pdf_page_sizes(data: bytes) -> list[tuple[float, float]]:
    from pypdfium2 import PdfDocument

    with _PDFIUM_LOCK, closing(PdfDocument(data)) as document:
        return [document.get_page_size(index) for index in range(len(document))]


def render_pdf_page(data: bytes, page_number: int) -> bytes:
    """Render a single physical page for comparison with extracted evidence."""
    from pypdfium2 import PdfDocument

    try:
        with _PDFIUM_LOCK, closing(PdfDocument(data)) as document:
            if not 1 <= page_number <= len(document):
                raise IndexError(page_number)
            with closing(document[page_number - 1]) as page:
                scale = min(2.0, 1600 / max(page.get_size()))
                with closing(page.render(scale=scale)) as bitmap:
                    output = BytesIO()
                    bitmap.to_pil().save(output, format="PNG")
                    return output.getvalue()
    except Exception as exc:
        raise IngestionError("This page could not be rendered. Open the original PDF to inspect it.") from exc


@cache
def _docling_converter(table_mode: str, full_ocr=False):
    # Keep model loading off the basic path and use only pre-downloaded artifacts.
    from onnxruntime import disable_telemetry_events
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import OcrMode, PdfPipelineOptions, RapidOcrOptions, TableStructureOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    disable_telemetry_events()
    options = PdfPipelineOptions(
        artifacts_path=ARTIFACTS_PATH,
        do_ocr=True,
        ocr_options=RapidOcrOptions(lang=["en"], backend="onnxruntime",
                                   mode=OcrMode.FULL_PAGE if full_ocr else OcrMode.DEFAULT),
        do_table_structure=not full_ocr,
        table_structure_options=TableStructureOptions(mode=table_mode),
        generate_parsed_pages=True,
        enable_remote_services=False,
        document_timeout=120,
    )
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
    )


def _convert_docling(data: bytes, table_mode: str, page_range: tuple[int, int], full_ocr=False):
    from docling_core.types.io import DocumentStream

    # Docling and the original-page preview can both call PDFium.
    with _PDFIUM_LOCK:
        return _docling_converter(table_mode, full_ocr).convert(
            DocumentStream(name="upload.pdf", stream=BytesIO(data)),
            max_num_pages=MAX_PAGES,
            max_file_size=MAX_FILE_MIB * 1024**2,
            page_range=page_range,
            raises_on_error=False,
        )


_GARBLED = re.compile(r'\ufffd|\(cid:\d+\)|[A-Za-z][·�][A-Za-z]')
_LATIN_WORDS = re.compile(r'[A-Za-z]+')


def broken_word_boundaries(text: str) -> bool:
    words = _LATIN_WORDS.findall(text)
    characters = sum(map(len, words))
    if characters < 60:
        return False
    joined = sum(len(word) for word in words if len(word) >= 27)
    fragments = sum(len(word) == 1 for word in words)
    return joined >= characters * .25 or fragments >= len(words) * .45


def recover_extraction(data: bytes, extraction: Extraction, reader=None, *, retry=True, budget=None) -> Extraction:
    """Compare the text layer with extraction and retry suspicious pages in full OCR mode."""
    reader = reader or PdfReader(BytesIO(data))
    pages = []
    budget = budget if budget is not None else [3]
    for page in extraction.pages:
        try:
            native = (reader.pages[page.number - 1].extract_text() or '').strip()
        except Exception:
            native = ''
        text = unicodedata.normalize('NFKC', page.text)
        weak = bool(_GARBLED.search(text) or broken_word_boundaries(text)
                    or (not native and len(text) < 130) or (not text and native))
        if (native and weak and not _GARBLED.search(native) and not broken_word_boundaries(native)
                and len(native) >= min(40, len(text))):
            text = unicodedata.normalize('NFKC', native)
            weak = False
        elif retry and weak and budget[0] > 0:
            budget[0] -= 1
            try:
                result = _convert_docling(data, 'accurate', (page.number, page.number), full_ocr=True)
                recognized = '\n'.join(item.text.strip() for item in result.document.texts if item.text.strip())
                if result.pages and len(recognized) < 130:
                    recognized = '\n'.join(cell.text for cell in result.pages[0].cells if cell.from_ocr)
                if (recognized and not _GARBLED.search(recognized) and not broken_word_boundaries(recognized)
                        and len(recognized) >= max(40, len(text) * .7)):
                    text = recognized
                    weak = not native and len(recognized) < 200
            except Exception:
                # Keep the page usable for visual inspection even when OCR fails.
                pass
        pages.append(replace(page, text=text, uncertain=weak))
    return replace(extraction, pages=tuple(pages))


_TOKEN = re.compile(r'\w+')


def restore_clipped_text(data: bytes, extraction: Extraction, reader=None) -> Extraction:
    """Use the native text layer when layout extraction dropped trailing characters or numbers.

    Docling crops text to the detected layout box, so a line that runs to the page edge can lose
    digits ("14 days" becomes "1"). When the native layer contains nearly every extracted token plus
    numbers the extraction lacks, the native layer is the more complete evidence.
    """
    try:
        reader = reader or PdfReader(BytesIO(data))
    except Exception:
        return extraction
    pages = []
    for page in extraction.pages:
        text = page.text
        try:
            native = unicodedata.normalize('NFKC', (reader.pages[page.number - 1].extract_text() or '').strip())
        except Exception:
            native = ''
        # Tables are stored separately, so native text on table pages always looks "richer".
        if text and native and not page.tables and not _GARBLED.search(native) and not broken_word_boundaries(native):
            extracted = _TOKEN.findall(text.casefold())
            available = _TOKEN.findall(native.casefold())
            known = set(available)
            covered = sum(token in known for token in extracted) / max(1, len(extracted))
            lost_numbers = {token for token in available if token.isdigit()} - set(extracted)
            if covered >= .9 and lost_numbers and len(available) <= 1.5 * len(extracted) + 5:
                text = native
        pages.append(replace(page, text=text) if text != page.text else page)
    return replace(extraction, pages=tuple(pages))


def _has_grouped_numbers(table) -> bool:
    for cell in table.data.table_cells:
        tokens = cell.text.split()
        if len(tokens) > 1 and all(_NUMBER.fullmatch(token) for token in tokens):
            return True
    return False


def _table_tokens(table) -> Counter:
    # Use original cell spans so merged headers aren't counted more than once.
    return Counter(token for cell in table.data.table_cells for token in cell.text.casefold().split())


def _table_candidates(data: bytes, pages: set[int]) -> dict:
    from docling.datamodel.base_models import ConversionStatus

    if not pages:
        return {}

    try:
        alternate = _convert_docling(data, "fast", (min(pages), max(pages)))
    except Exception:
        # The primary extraction remains usable if the optional retry fails.
        return {}
    if alternate.status != ConversionStatus.SUCCESS:
        return {}

    candidates = {}
    for table in alternate.document.tables:
        source_pages = {source.page_no for source in table.prov}
        caption = table.caption_text(alternate.document).strip()
        if len(source_pages) == 1 and caption:
            key = (source_pages.pop(), caption)
            candidates.setdefault(key, []).append(table)
    return candidates


def _extract_range(data: bytes, first: int, last: int) -> tuple[list[Page], str]:
    """Extract pages first..last with Docling. Raises on failure so the caller can retry smaller ranges."""
    from docling.datamodel.base_models import ConversionStatus

    result = _convert_docling(data, "accurate", (first, last))
    if result.status not in {ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS}:
        raise IngestionError("Docling could not process these pages.")
    numbers = range(first, last + 1)
    document = result.document
    tables_by_page = {number: [] for number in numbers}
    text_by_page = {number: [] for number in numbers}
    raw_text_by_page = {page.page_no: "\n".join(cell.text for cell in page.cells).strip() for page in result.pages}
    if result.status == ConversionStatus.PARTIAL_SUCCESS and len(raw_text_by_page) < len(numbers) and first != last:
        raise IngestionError("Docling stopped part-way through these pages.")
    merged_pages = set()
    for item in document.texts:
        source_pages = {source.page_no for source in item.prov}
        if len(source_pages) == 1 and source_pages <= text_by_page.keys():
            text_by_page[source_pages.pop()].append(item.text.strip())
        else:
            merged_pages.update(source_pages)

    skipped_tables = 0
    for table in document.tables:
        page_numbers = {source.page_no for source in table.prov}
        if len(page_numbers) != 1 or not page_numbers <= tables_by_page.keys():
            skipped_tables += 1
            continue
        tables_by_page[page_numbers.pop()].append(table)

    retry_pages = {
        number
        for number, tables in tables_by_page.items()
        if any(_has_grouped_numbers(table) and table.caption_text(document).strip() for table in tables)
    }
    candidates = _table_candidates(data, retry_pages)
    pages = []
    for number, tables in tables_by_page.items():
        text = "\n\n".join(filter(None, text_by_page[number]))
        # A cross-page paragraph must not be assigned whole to either page.
        if number in merged_pages or not text:
            text = raw_text_by_page.get(number) or text
        grids, captions, needs_review = [], [], []
        for table in tables:
            caption = table.caption_text(document).strip()
            alternatives = candidates.get((number, caption), [])
            grouped_numbers = _has_grouped_numbers(table)
            if grouped_numbers and len(alternatives) == 1:
                candidate = alternatives[0]
                if (
                    (candidate.data.num_rows, candidate.data.num_cols) == (table.data.num_rows, table.data.num_cols)
                    and not _has_grouped_numbers(candidate)
                    and _table_tokens(candidate) == _table_tokens(table)
                ):
                    table = candidate
            rows = tuple(tuple(cell.text.strip() for cell in row) for row in table.data.grid)
            if any(cell for row in rows for cell in row):
                grids.append(rows)
                captions.append(caption)
                if grouped_numbers:
                    needs_review.append(len(grids))
        pages.append(Page(number, text, tuple(grids), tuple(captions), tuple(needs_review)))

    warnings = []
    if result.status == ConversionStatus.PARTIAL_SUCCESS:
        warnings.append("Docling reported partial extraction. Check the affected PDF against the preview.")
    if skipped_tables:
        warnings.append("Some tables span pages and were skipped.")
    return pages, " ".join(warnings)
