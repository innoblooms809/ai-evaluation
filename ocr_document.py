"""ocr_document.py — the OCR server's page layout (schema "viaexam.ocr/v1") for the evaluator.

The OCR server returns, besides its markdown, every page's blocks: what each block is (text, math,
chemistry, table, drawing, header, footer), where it is on the upright page (a 0–1000 grid), its
text, and the words the OCR model read with low confidence (its guesses at unclear writing). From
them the evaluator gets:

  reading_text()     the student's writing, page by page, for the answer mapper: headers and footers
                     left out, and every drawing a [[DRAWING:page:n]] line instead of the OCR's
                     description of it, which is the OCR model's words, not the student's
  drawings_in(text)  the drawings whose lines ended up in an answer's text: that answer's drawings,
                     cut from the page by their boxes for the diagram marking
  unsure_in(text)    the words the OCR guessed, in the part of the sheet an answer's text came from

Without a layout (an older OCR server, or only the text sent) nothing here is used and the
evaluation reads the markdown as before.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import paper_structure as ps
import science_text as st

SCHEMA = "viaexam.ocr/v1"
TEXT_KINDS = {"text", "heading", "math", "chemistry", "table"}
DRAWING_RE = re.compile(r"\[\[DRAWING:(\d+):(\d+)\]\]")
# Around a cropped drawing: the labels and arrows students write next to it.
CROP_MARGIN = 0.04
CROP_MIN_SIDE = 0.25           # of the page: a tiny box is widened, so the model sees its surroundings


@dataclass
class Drawing:
    page: int
    index: int                         # 1, 2, … among the page's drawings, in reading order
    bbox: Optional[List[int]]          # 0–1000 grid of the upright page
    label: str = ""
    description: str = ""              # the OCR's words for it — never given to a marking model

    @property
    def key(self) -> Tuple[int, int]:
        return self.page, self.index

    @property
    def marker(self) -> str:
        return f"[[DRAWING:{self.page}:{self.index}]]"


@dataclass
class UnsureWord:
    page: int
    text: str
    p: float
    block: str = ""                    # its block's text, normalized (_norm)
    at: int = -1                       # where the word is in `block` (-1: not found there)

    @property
    def is_number(self) -> bool:
        return any(c.isdigit() for c in self.text)

    def contexts(self) -> List[str]:
        """The word with some of its neighbours on the sheet, widest first. The mapper strips labels
        ("i)", "Q19)") from an answer, so narrower windows are tried too."""
        word = _norm(self.text)
        if self.at < 0 or not word:
            return []
        out: List[str] = []
        for left, right in ((10, 10), (6, 6), (0, 8), (8, 0), (4, 4)):
            piece = self.block[max(0, self.at - left):self.at + len(word) + right]
            if piece not in out and len(piece) > len(word):
                out.append(piece)
        return out


@dataclass
class OcrPage:
    page: int
    blocks: List[Dict[str, Any]] = field(default_factory=list)
    blank: bool = False
    truncated: bool = False
    confidence: float = 1.0
    unread: bool = False               # it has writing the OCR could not read, also not when it read it again


@dataclass
class OcrDocument:
    pages: List[OcrPage]
    drawings: List[Drawing] = field(default_factory=list)
    unsure: List[UnsureWord] = field(default_factory=list)

    def drawing(self, page: int, index: int) -> Optional[Drawing]:
        return next((d for d in self.drawings if d.key == (page, index)), None)

    @property
    def truncated_pages(self) -> List[int]:
        """The pages not read to the end, or not read at all."""
        return [p.page for p in self.pages if p.truncated or p.unread]

    @property
    def unread_pages(self) -> List[int]:
        return [p.page for p in self.pages if p.unread]


def _norm(text: str) -> str:
    """One form of a piece of OCR text for finding it inside an answer: the markdown and notation the
    evaluator strips anyway, spaces and case left out."""
    plain = st.plain_science(ps.clean_ocr_markdown(text or ""))
    return re.sub(r"[\s*#`$\\]", "", plain).lower()


def parse(obj: Any) -> Optional[OcrDocument]:
    """The OCR server's response (dict or JSON text) → OcrDocument; None when it has no layout."""
    if isinstance(obj, (str, bytes)):
        try:
            obj = json.loads(obj)
        except (TypeError, ValueError):
            return None
    if not isinstance(obj, dict) or not isinstance(obj.get("pages"), list):
        return None
    if obj.get("schema_version") not in (None, SCHEMA):
        return None
    pages: List[OcrPage] = []
    drawings: List[Drawing] = []
    unsure: List[UnsureWord] = []
    for n, raw in enumerate(obj["pages"], start=1):
        if not isinstance(raw, dict):
            continue
        try:
            number = int(raw.get("page") or n)
        except (TypeError, ValueError):
            number = n
        blocks = [b for b in (raw.get("blocks") or []) if isinstance(b, dict)]
        try:
            confidence = float(raw.get("confidence", 1.0))
        except (TypeError, ValueError):
            confidence = 1.0
        page = OcrPage(number, blocks, bool(raw.get("blank")), bool(raw.get("truncated")), confidence,
                       bool(raw.get("unread")))
        pages.append(page)
        count = 0
        for b in blocks:
            if b.get("kind") == "drawing":
                count += 1
                box = b.get("bbox")
                bbox = [int(v) for v in box] if isinstance(box, list) and len(box) == 4 else None
                drawings.append(Drawing(number, count, bbox, str(b.get("label") or ""), str(b.get("description") or "")))
                continue
            block_text = _norm(str(b.get("text") or ""))
            for u in b.get("unsure") or []:
                if isinstance(u, dict) and str(u.get("text") or "").strip():
                    word = str(u["text"]).strip()
                    at = block_text.find(_norm(word)) if _norm(word) else -1
                    unsure.append(UnsureWord(number, word, float(u.get("p") or 0.0), block_text, at))
    if not any(p.blocks for p in pages):
        return None
    return OcrDocument(pages, drawings, unsure)


def reading_text(doc: OcrDocument) -> str:
    """The student's writing as the evaluator reads it: "--- Page N ---" lines (as in the OCR's
    combined_markdown), the text of every block in reading order, a [[DRAWING:N:i]] line for each
    drawing, nothing for page headers and footers."""
    parts: List[str] = []
    for page in doc.pages:
        body: List[str] = []
        count = 0
        for b in page.blocks:
            kind = b.get("kind")
            if kind == "drawing":
                count += 1
                body.append(f"[[DRAWING:{page.page}:{count}]]")
            elif kind in TEXT_KINDS and str(b.get("text") or "").strip():
                body.append(str(b["text"]).strip())
        parts.append(f"--- Page {page.page} ---" + ("\n\n" + "\n\n".join(body) if body else ""))
    return "\n\n".join(parts)


def drawings_in(text: str) -> List[Tuple[int, int]]:
    """(page, index) of every drawing line in `text`, in order, without repeats."""
    seen: List[Tuple[int, int]] = []
    for m in DRAWING_RE.finditer(text or ""):
        key = (int(m.group(1)), int(m.group(2)))
        if key not in seen:
            seen.append(key)
    return seen


def readable(text: str, note: str = "not read as text") -> str:
    """`text` with each drawing line as the reader should see it: "[drawing on page 6, …]"."""
    return DRAWING_RE.sub(lambda m: f"[drawing on page {m.group(1)}, {note}]", text or "")


def unsure_in(doc: OcrDocument, answer_text: str, numbers_only: bool = False,
              pages: Optional[Iterable[int]] = None) -> List[UnsureWord]:
    """The words the OCR guessed that are in `answer_text`, found by the word with its neighbours on
    the sheet, so a "12" elsewhere on the page does not count. With the answer's pages given, only
    words on them; a word of three or more characters on them also counts when found alone."""
    text = _norm(answer_text)
    if not text:
        return []
    allowed = set(pages) if pages else None
    found: List[UnsureWord] = []
    for u in doc.unsure:
        if (numbers_only and not u.is_number) or (allowed is not None and u.page not in allowed):
            continue
        if any(f.text == u.text and f.page == u.page for f in found):
            continue
        word = _norm(u.text)
        if any(c in text for c in u.contexts()) or (allowed is not None and len(word) >= 3 and word in text):
            found.append(u)
    return found


def crop_box(bbox: List[int], width: int, height: int) -> Tuple[int, int, int, int]:
    """Pixel box to cut for a drawing: its 0–1000 box on a width×height page, with a margin, widened
    to at least CROP_MIN_SIDE of the page on each axis, kept on the page."""
    def side(lo: float, hi: float, size: int) -> Tuple[int, int]:
        lo, hi = lo / 1000 - CROP_MARGIN, hi / 1000 + CROP_MARGIN
        if hi - lo < CROP_MIN_SIDE:
            mid = (lo + hi) / 2
            lo, hi = mid - CROP_MIN_SIDE / 2, mid + CROP_MIN_SIDE / 2
        if lo < 0:
            lo, hi = 0.0, min(1.0, hi - lo)
        if hi > 1:
            lo, hi = max(0.0, lo - (hi - 1)), 1.0
        start = int(round(lo * size))
        return start, max(start + 1, int(round(hi * size)))
    x0, x1 = side(bbox[0], bbox[2], width)
    y0, y1 = side(bbox[1], bbox[3], height)
    return x0, y0, x1, y1


def crop_drawing(page_image: str, drawing: Drawing, out_path: str) -> Optional[str]:
    """Cut `drawing` out of the page image (with its surroundings) to `out_path`; None if it can't."""
    if not drawing.bbox:
        return None
    try:
        from PIL import Image
        with Image.open(page_image) as img:
            img.convert("RGB").crop(crop_box(drawing.bbox, *img.size)).save(out_path)
        return out_path
    except Exception:
        return None
