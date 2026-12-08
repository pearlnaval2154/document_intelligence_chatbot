"""Source highlights for Folio's page viewer."""

from contextlib import closing
from difflib import SequenceMatcher
import re

from pdf_ingestion import _PDFIUM_LOCK, _convert_docling


_LIST_START = re.compile(r'(?:\d{1,3}[.)]|[a-z][.)]|\([a-z0-9]{1,4}\)|[•●▪◦‣■□*–-])\s', re.I)
_ABBREVIATIONS = frozenset('e.g i.e etc al fig figs no nos vs mr mrs ms dr prof st approx eq sec ch vol pp'.split())


def _match_span(words, needles):
    """(first word, last word, matched words) of the page passage that best covers the quote.

    The quote and the page rarely agree word for word (list numbers, hyphenation, extraction quirks), so
    matching runs are grouped when they sit close together, and the densest group wins.
    """
    normalized = [word.group().casefold() for word in words]
    blocks = [b for b in SequenceMatcher(None, needles, normalized, autojunk=False).get_matching_blocks() if b.size]
    best, group = None, []
    for block in blocks + [None]:
        if block is not None and group and block.b - (group[-1].b + group[-1].size) <= 8 and block.b >= group[-1].b:
            group.append(block)
            continue
        if group:
            matched = sum(b.size for b in group)
            if best is None or matched > best[2]:
                best = (group[0].b, group[-1].b + group[-1].size - 1, matched)
        group = [block] if block is not None else []
    if best is None or best[2] < min(3, len(needles)) or best[2] < 0.5 * len(needles):
        return None
    return best


def _ends_sentence(text, index):
    """True if the character at index closes a sentence (not a decimal point or an abbreviation)."""
    if text[index] not in '.!?':
        return False
    after = index + 1
    while after < len(text) and text[after] in '"”’)]':
        after += 1
    if after < len(text) and not text[after].isspace():
        return False
    word = re.search(r'([\w.]+)$', text[max(0, index - 12):index])
    word = word.group(1).casefold().rstrip('.') if word else ''
    return not (text[index] == '.' and (len(word) == 1 or word in _ABBREVIATIONS))


def _line_at(text, index):
    start = text.rfind('\n', 0, index) + 1
    end = text.find('\r', index)
    end = len(text) if end == -1 else end
    newline = text.find('\n', index)
    return text[start:min(end, len(text) if newline == -1 else newline)].strip()


def _heading(line):
    return len(line) < 45 and not re.search(r'[.!?:;,]["”’)]*$', line)


def sentence_bounds(text, start, end, limit=700, table=False):
    """Grow [start, end) to the whole sentence (or list item) around it, within limit characters each way.

    Headings and table rows stay on their own line; list items stop at the next item.
    """
    if table:
        line_start = text.rfind('\n', 0, start) + 1
        line_end = min([k for k in (text.find('\r', end), text.find('\n', end)) if k != -1] or [len(text)])
        return line_start, line_end
    i = start
    while i > max(0, start - limit):
        previous = text[i - 1]
        if previous == '\n':
            line = _line_at(text, i)
            before = text[:i].rstrip('\r\n')
            prior = before[before.rfind('\n') + 1:].strip()
            if (_LIST_START.match(line) or not prior or prior.endswith(':') or len(prior) < 45
                    or _ends_sentence(prior, len(prior) - 1) or _heading(line) or _heading(prior)):
                break
        elif _ends_sentence(text, i - 1):
            break
        i -= 1
    j = end
    while j < min(len(text), end + limit):
        if _ends_sentence(text, j):
            j += 1
            while j < len(text) and text[j] in '"”’)]':
                j += 1
            break
        if text[j] == '\r' or text[j] == '\n':
            following = text[j:].lstrip('\r\n')
            current = text[text.rfind('\n', 0, j) + 1:j].strip()
            upcoming = following.split('\r', 1)[0].split('\n', 1)[0].strip()
            if (not following or _LIST_START.match(following) or current.endswith(':') or len(current) < 45
                    or text[j:j + 4].count('\n') > 1 or _heading(upcoming)):
                break
        j += 1
    while i < j and text[i].isspace():
        i += 1
    while j > i and text[j - 1].isspace():
        j -= 1
    return i, j


def _find_native(data, number, quote):
    from pypdfium2 import PdfDocument

    with _PDFIUM_LOCK, closing(PdfDocument(data)) as document:
        with closing(document[number - 1]) as page, closing(page.get_textpage()) as text:
            width, height = page.get_size()
            native = text.get_text_range()
            words = list(re.finditer(r"\w+", native))
            needles = re.findall(r"\w+", quote.casefold())
            if not words or not needles:
                return [], False
            span = _match_span(words, needles)
            if span is None:
                return [], False
            first, last, matched = span
            start, end = sentence_bounds(native, words[first].start(), words[last].end(), table=' | ' in quote)
            boxes = []
            for index in range(text.count_rects(start, end - start)):
                left, bottom, right, top = text.get_rect(index)
                if right - left > 0.5 and top - bottom > 0.5:
                    boxes.append([left / width, 1 - top / height, (right - left) / width, (top - bottom) / height])
            return boxes, bool(boxes) and matched >= 0.8 * len(needles)


def page_highlights(data, number, quote):
    if not quote.strip():
        return [], False
    native, exact = _find_native(data, number, quote)
    if exact:
        return native, True

    # OCR coordinates are available from the same pipeline used to index scans.
    # Native text also covers extracted tables. Their linearized rows often
    # reorder cells, so use the closest native block without claiming exactness.
    if native:
        return native, False
    # A malformed text layer can keep the automatic pipeline from running OCR.
    # Use the same full-page recognition that repaired the indexed text.
    result = _convert_docling(data, "accurate", (number, number), full_ocr=True)
    if not result.pages:
        return [], False
    page = result.pages[0]
    query = re.findall(r"\w+", quote.casefold())
    tokens, locations = [], []
    cells = sorted(page.cells, key=lambda cell: (
        round(cell.rect.to_bounding_box().to_top_left_origin(page_height=page.size.height).t / 5),
        cell.rect.to_bounding_box().l,
    )) if page.size is not None else []
    for index, cell in enumerate(cells):
        words = re.findall(r"\w+", cell.text.casefold())
        tokens.extend(words)
        locations.extend([index] * len(words))
    match = SequenceMatcher(None, query, tokens, autojunk=False).find_longest_match()
    if not match.size or match.size < min(3, len(query)) or page.size is None:
        return [], False
    width, height = page.size.width, page.size.height
    boxes = []
    for index in dict.fromkeys(locations[match.b:match.b + match.size]):
        box = cells[index].rect.to_bounding_box().to_top_left_origin(page_height=height)
        boxes.append([box.l / width, box.t / height, (box.r - box.l) / width, (box.b - box.t) / height])
    # OCR supplies cell rectangles rather than per-character geometry.
    return boxes, match.size == len(query) and all(
        index not in locations[:match.b] and index not in locations[match.b + match.size:]
        for index in set(locations[match.b:match.b + match.size])
    )
