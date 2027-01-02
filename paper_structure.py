"""
paper_structure.py — the structure of an exam paper for AI evaluation.

A school paper is a tree, not a flat list:

    Q.5  Answer the following                      (group, attempt any 2)
         (a) Define a cell.                       [2]
         (b) Name two organelles.                 [3]
             (i)  ...                             [1]   ← two levels deep: Q.5.b.i
         OR                                       ← internal choice (Q.5.or)
    Q.6  Read the passage and answer …            (comprehension: passage shared by its parts)
         (i) MCQ  (ii) True/False  (iii) Short answer

Every mark is earned on a LEAF (a question without parts). Parents only add up:
all their parts, the best N for "attempt any N", and for an OR the alternative the
student attempted (the better one when both were attempted).

This module is pure Python — no model, no torch — so it is unit-tested on its own
(tests/test_paper_structure.py). pipeline6.py uses it for:

    parse_paper(data)                 documented JSON (schema "viaexam.paper/v1") → tree
    leaves(roots)                     the leaves marked one by one, in printed order
    segment_answers(roots, text)      OCR text (student sheet or uploaded model answer)
                                      → segments labelled with node ids (Q.5.b.i, Q.5.or.a)
    resolve_or_choices(roots, segs)   which OR alternative the student answered
    apply_key_text(roots, text)       uploaded model answer → each leaf's key
    grade_objective(leaf, answer)     deterministic marks: MCQ, True/False, Match,
                                      Assertion–Reason, Fill in the blanks
    aggregate(roots, leaf_scores)     parent totals, attempt any N, OR
    clean_ocr_markdown(text)          OCR markdown (bold, headings, tables, page
                                      separators) → plain lines the parsers can read

Schema "viaexam.paper/v1" (built by the backend from the paper builder; it is also
the format partners send to the evaluation API):

    {
      "schema": "viaexam.paper/v1",
      "language": "en" | "ar",     the language the paper is printed in (default "en");
                                    an Arabic paper's students label parts (أ) (ب) (ج), write
                                    صح / خطأ, س1, أو — all read here as (a) (b) (c), True/False, Q1, OR
      "questions": [Node, ...]
    }
    Node = {
      "number": 5,                  top level only (printed number); default: position
      "label": "(a)",               parts only (printed label); default: from numbering
      "sourceId": "...",            caller's own id, echoed back in the result
      "type": "mcq" | "true_false" | "fill_in_the_blank" | "very_short_answer"
              | "short_answer" | "long_answer" | "match" | "assertion_reason"
              | "diagram" | "numerical" | "group" | "comprehension" | "case_study",
      "text": "...",
      "passage": {"title": "...", "text": "..."},       comprehension / case study
      "options": ["...", ...],                          mcq
      "assertion": "...", "reason": "...",              assertion_reason
      "match": {"left": [...], "right": [...], "headers": ["Column A", "Column B"]},
      "wordLimit": "80-100 words", "marks": 3, "hasDiagram": false,
      "figures": ["data:image/png;base64,…" | "https://…"],   the question's own figure(s)
      "numbering": "alpha" | "roman" | "numeric" | "upper",   labels of its parts
      "attemptAny": 2,                                  null = attempt all parts
      "answer": {"text": "...", "correctOption": 1, "trueFalse": true,
                 "matchKey": [2, 0, 1], "acceptedAnswers": ["..."],
                 "keywords": ["..."], "markingScheme": "...",
                 "notes": "...",                        the examiner's notes ("accept …")
                 "diagrams": ["data:image/png;base64,…" | "https://…"]},   reference diagram(s)
      "parts": [Node, ...],
      "or": Node                                        internal-choice alternative
    }

    An "answer" on a question WITH parts carries what the teacher wrote for the whole
    question (notes, marking scheme, keywords, reference diagram): every part inherits it
    (inherited_guidance).
"""

from __future__ import annotations

import difflib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import science_text

SCHEMA = "viaexam.paper/v1"

# Containers carry no marks of their own: their marks come from their parts.
CONTAINER_TYPES = {"group", "comprehension", "case_study"}
OBJECTIVE_TYPES = {"mcq", "true_false", "match", "assertion_reason", "fill_in_the_blank"}
VALID_TYPES = OBJECTIVE_TYPES | CONTAINER_TYPES | {
    "very_short_answer", "short_answer", "long_answer", "diagram", "numerical", "subjective",
}

ASSERTION_REASON_OPTIONS = [
    "Both Assertion (A) and Reason (R) are true and Reason (R) is the correct explanation of Assertion (A).",
    "Both Assertion (A) and Reason (R) are true but Reason (R) is not the correct explanation of Assertion (A).",
    "Assertion (A) is true but Reason (R) is false.",
    "Assertion (A) is false but Reason (R) is true.",
]

ROMAN = [
    "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv",
    "xv", "xvi", "xvii", "xviii", "xix", "xx", "xxi", "xxii", "xxiii", "xxiv", "xxv",
]
ROMAN_INDEX = {r: i for i, r in enumerate(ROMAN)}

# Hindi option letters students write instead of a/b/c/d.
HINDI_OPTION_LETTERS = {"क": 0, "ख": 1, "ग": 2, "घ": 3, "अ": 0, "ब": 1, "स": 2, "द": 3}

# ── Arabic papers ────────────────────────────────────────────────────────────────
# An Arabic paper letters its options and parts with the 28 letters in abjad order — (أ) (ب) (ج) (د)
# (هـ) (و) (ز) (ح) (ط) (ي) … — where an English one has (a) (b) (c); its second level is numbered
# (1) (2) (3) instead of (i) (ii). The same list as the paper builder's (paperLocale.ts).
ARABIC_LABEL_LETTERS = [
    "أ", "ب", "ج", "د", "هـ", "و", "ز", "ح", "ط", "ي", "ك", "ل", "م", "ن",
    "س", "ع", "ف", "ص", "ق", "ر", "ش", "ت", "ث", "خ", "ذ", "ض", "ظ", "غ",
]
_AR_ALEF_FORMS = ("ا", "إ", "آ")   # أ written without its hamza, or with another one


def _arabic_letter_table() -> Dict[str, int]:
    """Arabic letter → its position (0 = أ): "هـ" is also read as plain "ه", أ in all its forms."""
    table: Dict[str, int] = {}
    for i, letter in enumerate(ARABIC_LABEL_LETTERS):
        table[letter.rstrip("ـ")] = i
    for form in _AR_ALEF_FORMS:
        table[form] = 0
    return table


# Bare option letters an answer may consist of ("ب", "ب- الماء"); a letter only counts when the
# question has that many options.
ARABIC_OPTION_LETTERS = _arabic_letter_table()
# Students copy those labels. The readers below turn them into the Latin labels the rest of this
# module works with: the n-th letter → the n-th Latin letter (ط → i, ي → j, …). Latin has 26: the
# 27th and 28th (ظ, غ) stay as written, as an English paper's parts after (z) are numbered.
_AR_TO_LATIN = {letter: chr(97 + i) for letter, i in ARABIC_OPTION_LETTERS.items() if i < 26}
_AR_LETTER = "[" + "".join(_AR_TO_LATIN) + "]"
# Only the first five after a number ("5ب", "5-ب"): "5 و 6" is "5 and 6", not 5 (f).
_AR_ATTACHED_LETTER = "[أاإآبجده]"

ASSERTION_REASON_OPTIONS_AR = [
    "كلٌّ من الادعاء (أ) والسبب (ر) صحيح، والسبب (ر) تفسير صحيح للادعاء (أ).",
    "كلٌّ من الادعاء (أ) والسبب (ر) صحيح، لكن السبب (ر) ليس تفسيرًا صحيحًا للادعاء (أ).",
    "الادعاء (أ) صحيح، لكن السبب (ر) خطأ.",
    "الادعاء (أ) خطأ، لكن السبب (ر) صحيح.",
]

# "السؤال الأول" (the first question) → 1.
_AR_ORDINALS = [
    ("الحادي عشر", 11), ("الثاني عشر", 12), ("الأول", 1), ("الاول", 1), ("الثاني", 2), ("الثالث", 3),
    ("الرابع", 4), ("الخامس", 5), ("السادس", 6), ("السابع", 7), ("الثامن", 8), ("التاسع", 9), ("العاشر", 10),
]
_AR_QUESTION_WORDS = r"(?:السؤال|سؤال|الإجابة|الاجابة|إجابة|اجابة|الجواب|جواب)"
_AR_ORDINAL_RE = re.compile(
    rf"^(\s*{_AR_QUESTION_WORDS}\s*)(" + "|".join(re.escape(w) for w, _ in _AR_ORDINALS) + r")(?![^\W\d_])"
)
_AR_ORDINAL_NUMBER = dict(_AR_ORDINALS)
_HAS_ARABIC = re.compile(r"[\u0600-\u06FF]")
_AR_PAREN_LABEL_RE = re.compile(rf"\(\s*({_AR_LETTER})ـ?\s*\)|\)\s*({_AR_LETTER})ـ?\s*\(")
_AR_LEAD_LABEL_RE = re.compile(rf"^(\s*)({_AR_LETTER})ـ?\s*([).:\-–])(?=\s|$|\()", re.MULTILINE)
_AR_AFTER_NUMBER_RE = re.compile(rf"(?<=\d)([.\-]?\s?)({_AR_ATTACHED_LETTER})ـ?(?![^\W\d_])")
# Harakat, Quranic marks and the tatweel: not letters, and they would split words apart.
_AR_MARKS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_AR_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})


def paper_language(value: Any) -> str:
    """"ar" for an Arabic paper ("ar", "ar-SA", "arabic"), else "en"."""
    v = str(value or "").strip().lower()
    return "ar" if v.startswith("ar") else "en"


def fold_arabic(text: str) -> str:
    """Arabic spelled one way for comparison: no harakat / tatweel, one alef, ى → ي, ة → ه."""
    if not text or not _HAS_ARABIC.search(text):
        return text or ""
    return _AR_MARKS_RE.sub("", text).translate(_AR_FOLD)


def latinize_labels(text: str) -> str:
    """Arabic part / option labels → the Latin ones: "(ب)" → "(b)", "ج)" / "ج-" at a line start →
    "c)", "5ب" / "5-ب" → "5b" / "5-b". The rest of the text is left as written, and every
    label keeps its length, so positions in the text stay the same (except "هـ", written with a
    tatweel)."""
    if not text or not _HAS_ARABIC.search(text):
        return text or ""
    s = _AR_PAREN_LABEL_RE.sub(lambda m: f"({_AR_TO_LATIN[m.group(1) or m.group(2)]})", text)
    # "ب-" (how Arabic writers label parts) reads as "b)"; the dash keeps its place.
    s = _AR_LEAD_LABEL_RE.sub(
        lambda m: f"{m.group(1)}{_AR_TO_LATIN[m.group(2)]}{')' if m.group(3) in '-–' else m.group(3)}", s)
    s = _AR_AFTER_NUMBER_RE.sub(lambda m: f"{m.group(1)}{_AR_TO_LATIN[m.group(2)]}", s)
    return s


def _arabic_line_for_parsing(line: str) -> str:
    """A student's line as the label reader sees it: "السؤال الثاني" → "السؤال 2", Arabic labels in Latin."""
    if not line or not _HAS_ARABIC.search(line):
        return line
    line = _AR_ORDINAL_RE.sub(lambda m: f"{m.group(1)}{_AR_ORDINAL_NUMBER[m.group(2)]}", line)
    return latinize_labels(line)

# Paper-builder type names and common aliases → node types.
TYPE_ALIASES = {
    "mcq": "mcq", "multiple choice": "mcq", "multiple_choice": "mcq", "multiplechoice": "mcq",
    "fill in the blanks": "fill_in_the_blank", "fill in the blank": "fill_in_the_blank",
    "fill_in_the_blank": "fill_in_the_blank", "fill_in_the_blanks": "fill_in_the_blank", "blanks": "fill_in_the_blank",
    "true/false": "true_false", "true_false": "true_false", "truefalse": "true_false", "t/f": "true_false",
    "very short answer": "very_short_answer", "very_short_answer": "very_short_answer", "vsa": "very_short_answer",
    "short answer": "short_answer", "short_answer": "short_answer", "sa": "short_answer",
    "long answer": "long_answer", "long_answer": "long_answer", "la": "long_answer", "essay": "long_answer",
    "match the following": "match", "match_the_following": "match", "match": "match",
    "assertion-reason": "assertion_reason", "assertion_reason": "assertion_reason", "assertion reason": "assertion_reason",
    "comprehension": "comprehension", "reading comprehension": "comprehension", "passage": "comprehension",
    "case study": "case_study", "case_study": "case_study", "case": "case_study", "source based": "case_study",
    "map / diagram": "diagram", "map/diagram": "diagram", "diagram": "diagram", "map": "diagram",
    "group": "group", "question with sub-parts": "group", "parts": "group",
    "numerical": "numerical", "numeric": "numerical", "subjective": "subjective",
}


# ═══════════════════════════════════════════════════════════════════════════════
#  Tree
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class AnswerKey:
    text: str = ""
    correct_option: Optional[int] = None
    true_false: Optional[bool] = None
    match_key: List[Optional[int]] = field(default_factory=list)
    accepted: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    marking_scheme: str = ""
    # The examiner's notes ("accept alternative answers such as …", "ignore spelling").
    notes: str = ""
    # Reference diagram(s) of the model answer: data URLs or http(s) URLs.
    diagrams: List[str] = field(default_factory=list)
    # "structured" (typed in the paper builder) or "uploaded" (OCR of a model answer file).
    source: str = "structured"

    def is_empty(self) -> bool:
        return not (self.text.strip() or self.correct_option is not None or self.true_false is not None
                    or any(v is not None for v in self.match_key) or self.accepted or self.diagrams)

    def has_guidance(self) -> bool:
        """Anything that tells the evaluator how to mark (besides the answer itself)."""
        return bool(self.marking_scheme.strip() or self.notes.strip() or self.keywords or self.diagrams)


@dataclass
class PaperNode:
    id: str                       # "Q.5", "Q.5.b.i", "Q.5.or.a"
    token: str                    # last id segment: "5", "b", "i", "or"
    label: str                    # printed: "5", "(b)", "(i)", "5 OR"
    type: str
    text: str = ""
    marks: float = 0.0            # own marks for a leaf; computed for a parent
    source_id: str = ""
    passage_title: str = ""
    passage: str = ""
    options: List[str] = field(default_factory=list)
    assertion: str = ""
    reason: str = ""
    match_left: List[str] = field(default_factory=list)
    match_right: List[str] = field(default_factory=list)
    match_headers: Tuple[str, str] = ("Column A", "Column B")
    word_limit: str = ""
    has_diagram: bool = False
    figures: List[str] = field(default_factory=list)   # the question's own figure(s), as image refs
    numbering: str = "alpha"      # how its parts are labelled
    attempt_any: Optional[int] = None
    answer: AnswerKey = field(default_factory=AnswerKey)
    children: List["PaperNode"] = field(default_factory=list)
    alternative: Optional["PaperNode"] = None   # the OR question
    parent: Optional["PaperNode"] = field(default=None, repr=False)
    ordinal: int = 1              # 1-based position among its siblings (printed number at top level)
    depth: int = 0                # 0 = top-level question
    choice: str = "main"          # "or" for an alternative and everything inside it
    order: int = 0                # position in printed order (set by parse_paper)
    lang: str = "en"              # the paper's language ("ar": Arabic labels, Arabic feedback)

    @property
    def is_leaf(self) -> bool:
        return not self.children

    @property
    def path_label(self) -> str:
        """Printed reference: "5", "5 (b) (i)", "5 OR (a)"."""
        bits: List[str] = []
        node: Optional[PaperNode] = self
        while node is not None:
            bits.append(node.label)
            node = node.parent
        return " ".join(reversed(bits))

    def ancestors(self) -> List["PaperNode"]:
        out: List[PaperNode] = []
        node = self.parent
        while node is not None:
            out.append(node)
            node = node.parent
        return list(reversed(out))


def walk(node: PaperNode) -> Iterable[PaperNode]:
    """Every node: the node, its parts (depth first), then its OR alternative."""
    yield node
    for child in node.children:
        yield from walk(child)
    if node.alternative is not None:
        yield from walk(node.alternative)


def walk_side(node: PaperNode) -> Iterable[PaperNode]:
    """The node and everything inside it, but not its own OR alternative."""
    yield node
    for child in node.children:
        yield from walk(child)


def leaves(roots: Sequence[PaperNode]) -> List[PaperNode]:
    """Every leaf in printed order (an OR alternative right after its main question)."""
    return [n for root in roots for n in walk(root) if n.is_leaf]


def node_index(roots: Sequence[PaperNode]) -> Dict[str, PaperNode]:
    return {n.id: n for root in roots for n in walk(root)}


def computed_marks(node: PaperNode) -> float:
    """Marks a node is worth: its own (leaf), or its parts' (the best N for "attempt any N")."""
    if node.is_leaf:
        return float(node.marks or 0.0)
    values = sorted((computed_marks(c) for c in node.children), reverse=True)
    n = len(values)
    if node.attempt_any and node.attempt_any > 0:
        n = min(node.attempt_any, len(values))
    return round(sum(values[:n]), 2)


def total_marks(roots: Sequence[PaperNode]) -> float:
    """Paper total: every top-level question's main side (an OR alternative is worth the same)."""
    return round(sum(computed_marks(r) for r in roots), 2)


# ═══════════════════════════════════════════════════════════════════════════════
#  Parsing the structured paper
# ═══════════════════════════════════════════════════════════════════════════════

def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return ""
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        return _text(value.get("text") or value.get("value") or value.get("label") or "")
    return re.sub(r"\s+", " ", str(value)).strip()


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if n == n and n not in (float("inf"), float("-inf")) else None


def normalize_type(raw: Any, has_options: bool = False) -> str:
    t = str(raw or "").strip().lower()
    if t in TYPE_ALIASES:
        return TYPE_ALIASES[t]
    spaced = t.replace("-", " ").replace("_", " ")
    for key, value in TYPE_ALIASES.items():
        if key.replace("_", " ") == spaced:
            return value
    if "mcq" in t or "multiple" in t:
        return "mcq"
    if "blank" in t:
        return "fill_in_the_blank"
    if "true" in t or "false" in t:
        return "true_false"
    if "match" in t:
        return "match"
    if "assertion" in t:
        return "assertion_reason"
    if "comprehension" in t or "passage" in t:
        return "comprehension"
    if "case" in t or "source" in t:
        return "case_study"
    if "map" in t or "diagram" in t:
        return "diagram"
    if "very short" in spaced:
        return "very_short_answer"
    if "long" in t:
        return "long_answer"
    if "short" in t:
        return "short_answer"
    if "numer" in t:
        return "numerical"
    return "mcq" if has_options else "short_answer"


def part_token(index: int, numbering: str, lang: str = "en") -> Tuple[str, str]:
    """(id token, printed label) of the part at `index` (0-based).

    The id token is always Latin (Q.5.b.ii), whatever the paper's language; the printed label is
    the paper's own: "(ب)" for letters and "(2)" for Roman numerals on an Arabic paper."""
    tok, label = _part_token_en(index, numbering)
    if lang == "ar":
        if numbering in ("roman", "numeric"):
            label = f"({index + 1})"
        elif index < len(ARABIC_LABEL_LETTERS):
            label = f"({ARABIC_LABEL_LETTERS[index]})"
    return tok, label


def _part_token_en(index: int, numbering: str) -> Tuple[str, str]:
    if numbering == "roman":
        tok = ROMAN[index] if index < len(ROMAN) else str(index + 1)
        return tok, f"({tok})"
    if numbering == "numeric":
        return str(index + 1), f"({index + 1})"
    letter = chr(97 + index) if index < 26 else str(index + 1)
    if numbering == "upper":
        return letter, f"({letter.upper()})"
    return letter, f"({letter})"


def _label_token(label: str) -> str:
    """"(b)" / "b)" / "B." / "(ii)" → "b" / "ii"."""
    return re.sub(r"[()\[\]\s.:]", "", str(label or "")).lower()


def _parse_answer(raw: Any) -> AnswerKey:
    if raw is None:
        return AnswerKey()
    if not isinstance(raw, dict):
        return AnswerKey(text=_text(raw))
    key = AnswerKey(
        text=_text(raw.get("text") or raw.get("answer") or raw.get("modelAnswer") or raw.get("expectedAnswer")),
        marking_scheme=_text(raw.get("markingScheme") or raw.get("marksScheme")),
        source=str(raw.get("source") or "structured"),
    )
    co = raw.get("correctOption")
    if isinstance(co, str):
        co_s = co.strip().lower().strip("()")
        if len(co_s) == 1 and co_s.isalpha():
            co = ord(co_s) - 97
        elif co_s.isdigit():
            co = int(co_s) - 1   # a string number means the n-th option, counted from 1
    if isinstance(co, (int, float)) and not isinstance(co, bool) and int(co) >= 0:
        key.correct_option = int(co)
    tf = raw.get("trueFalse")
    if isinstance(tf, bool):
        key.true_false = tf
    elif isinstance(tf, str) and tf.strip().lower() in ("true", "false", "t", "f"):
        key.true_false = tf.strip().lower() in ("true", "t")
    mk = raw.get("matchKey")
    if isinstance(mk, list):
        key.match_key = [int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else None for v in mk]
    acc = raw.get("acceptedAnswers") or raw.get("accepted")
    if isinstance(acc, list):
        key.accepted = [_text(a) for a in acc if _text(a)]
    kws = raw.get("keywords")
    if isinstance(kws, list):
        key.keywords = [_text(k) for k in kws if _text(k)]
    elif isinstance(kws, str) and kws.strip():
        key.keywords = [k.strip() for k in re.split(r"[,;،؛]", kws) if k.strip()]
    key.notes = _text(raw.get("notes") or raw.get("examinerNotes") or raw.get("note"))
    key.diagrams = _image_refs(raw.get("diagrams"), raw.get("diagram"), raw.get("diagramUrl"), raw.get("diagramDataUrl"))
    return key


def _image_refs(*values: Any) -> List[str]:
    """Image references (data URL, http(s) URL or path) from strings / lists, without duplicates."""
    out: List[str] = []
    for value in values:
        items = value if isinstance(value, list) else [value]
        for item in items:
            if isinstance(item, dict):
                item = item.get("url") or item.get("src") or item.get("dataUrl") or ""
            ref = str(item or "").strip()
            if not ref or ref in out:
                continue
            if ref.startswith(("data:image/", "http://", "https://", "/")) or re.search(
                    r"\.(?:png|jpe?g|webp|gif|bmp)(?:[?#]|$)", ref, re.IGNORECASE):
                out.append(ref)
    return out


def _build_node(raw: Dict[str, Any], node_id: str, token: str, label: str, ordinal: int,
                depth: int, parent: Optional[PaperNode], choice: str, lang: str = "en") -> PaperNode:
    options = [_text(o) for o in (raw.get("options") or []) if o is not None]
    parts_raw = [p for p in (raw.get("parts") or []) if isinstance(p, dict)]
    ntype = normalize_type(raw.get("type"), has_options=len([o for o in options if o]) > 1)
    if parts_raw and ntype not in CONTAINER_TYPES:
        ntype = "group"            # a question with parts is a container whatever its type says
    if not parts_raw and ntype in CONTAINER_TYPES:
        ntype = "short_answer"     # a container without parts is answered as a whole

    passage = raw.get("passage")
    match = raw.get("match") if isinstance(raw.get("match"), dict) else {}
    headers = match.get("headers") if isinstance(match.get("headers"), list) else None
    numbering = str(raw.get("numbering") or ("roman" if depth >= 1 else "alpha")).lower()
    if numbering not in ("alpha", "roman", "numeric", "upper"):
        numbering = "alpha"
    attempt_any = raw.get("attemptAny")
    if not isinstance(attempt_any, (int, float)) or isinstance(attempt_any, bool) or attempt_any <= 0:
        attempt_any = None

    node = PaperNode(
        id=node_id,
        token=token,
        label=label,
        type=ntype,
        text=_text(raw.get("text") or raw.get("question")),
        marks=_num(raw.get("marks")) or 0.0,
        source_id=str(raw.get("sourceId") or raw.get("id") or ""),
        passage_title=_text(passage.get("title")) if isinstance(passage, dict) else "",
        passage=_text(passage.get("text")) if isinstance(passage, dict) else _text(passage),
        options=options if ntype == "mcq" else [],
        assertion=_text(raw.get("assertion")),
        reason=_text(raw.get("reason")),
        match_left=[_text(x) for x in (match.get("left") or [])],
        match_right=[_text(x) for x in (match.get("right") or [])],
        match_headers=(str(headers[0]), str(headers[1])) if headers and len(headers) == 2 else ("Column A", "Column B"),
        word_limit=_text(raw.get("wordLimit")),
        has_diagram=bool(raw.get("hasDiagram")) or ntype == "diagram",
        figures=_image_refs(raw.get("figures"), raw.get("figure"), raw.get("diagramUrl"), raw.get("diagramDataUrl")),
        numbering=numbering,
        attempt_any=int(attempt_any) if attempt_any else None,
        answer=_parse_answer(raw.get("answer")),
        parent=parent,
        ordinal=ordinal,
        depth=depth,
        choice=choice,
        lang=lang,
    )

    for i, part in enumerate(parts_raw):
        tok, printed = part_token(i, numbering, lang)
        given = _text(part.get("label"))
        if given:
            gtok = _label_token(given)
            # Keep a printed label only when it is a real label (a / ii / 3), never a word.
            if re.fullmatch(r"[a-z]|[ivx]{1,5}|\d{1,2}", gtok) and all(c.token != gtok for c in node.children):
                tok, printed = gtok, (given if given.startswith("(") else f"({given.strip('.)')})")
        node.children.append(_build_node(part, f"{node_id}.{tok}", tok, printed, i + 1, depth + 1, node, choice, lang))

    alt = raw.get("or") or raw.get("orQuestion") or raw.get("alternative")
    if isinstance(alt, dict) and choice == "main":
        or_word = "أو" if lang == "ar" else "OR"
        node.alternative = _build_node(alt, f"{node_id}.or", "or", f"{label} {or_word}", ordinal, depth, parent, "or", lang)

    if node.children:
        node.marks = computed_marks(node)
    return node


def parse_paper(data: Any) -> List[PaperNode]:
    """Documented paper JSON (a dict, or a JSON string) → top-level question nodes.

    Raises ValueError for anything that is not a usable paper, so callers can fall back
    to the plain-text parser."""
    if isinstance(data, str):
        data = json.loads(data)
    if not isinstance(data, dict):
        raise ValueError("paper must be a JSON object")
    questions = data.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("paper has no questions")

    lang = paper_language(data.get("language"))
    roots: List[PaperNode] = []
    used: set = set()
    for i, q in enumerate(questions):
        if not isinstance(q, dict):
            continue
        try:
            number = int(q.get("number"))
        except (TypeError, ValueError):
            number = 0
        if number <= 0 or number in used:
            number = (max(used) + 1) if used else i + 1
            while number in used:
                number += 1
        used.add(number)
        roots.append(_build_node(q, f"Q.{number}", str(number), str(number), number, 0, None, "main", lang))
    if not roots:
        raise ValueError("paper has no questions")
    for order, node in enumerate(n for root in roots for n in walk(root)):
        node.order = order
    return roots


# ═══════════════════════════════════════════════════════════════════════════════
#  Text of a node (prompts, model answers)
# ═══════════════════════════════════════════════════════════════════════════════

def _letter(i: int) -> str:
    return chr(97 + i)


def option_label(node: PaperNode, i: int) -> str:
    """An option as the paper prints it: "(b)", or "(ب)" on an Arabic paper."""
    if node.lang == "ar" and i < len(ARABIC_LABEL_LETTERS):
        return f"({ARABIC_LABEL_LETTERS[i]})"
    return f"({_letter(i)})"


def assertion_reason_options(node: PaperNode) -> List[str]:
    """The four fixed Assertion–Reason choices, in the paper's language."""
    return ASSERTION_REASON_OPTIONS_AR if node.lang == "ar" else ASSERTION_REASON_OPTIONS


def question_text(node: PaperNode, with_parent: bool = True) -> str:
    """The question as the student read it: the parent instruction(s), then this part."""
    bits: List[str] = []
    if with_parent:
        bits.extend(anc.text for anc in node.ancestors() if anc.text)
    if node.text:
        bits.append(node.text)
    if node.word_limit:
        bits.append(f"({node.word_limit})")
    ar = node.lang == "ar"
    if node.type == "assertion_reason":
        if node.assertion:
            bits.append(f"{'الادعاء (أ)' if ar else 'Assertion (A)'}: {node.assertion}")
        if node.reason:
            bits.append(f"{'السبب (ر)' if ar else 'Reason (R)'}: {node.reason}")
        bits.append(" ".join(f"{option_label(node, i)} {o}" for i, o in enumerate(assertion_reason_options(node))))
    if node.type == "mcq" and node.options:
        bits.append(" ".join(f"{option_label(node, i)} {o}" for i, o in enumerate(node.options)))
    if node.type == "match" and (node.match_left or node.match_right):
        a, b = node.match_headers
        bits.append(f"{a}: " + ", ".join(f"{i + 1}. {x}" for i, x in enumerate(node.match_left)))
        bits.append(f"{b}: " + ", ".join(f"{option_label(node, i).strip('()')}. {x}" for i, x in enumerate(node.match_right)))
    if node.type == "true_false":
        if ar and not re.search(r"صح|خطأ|خطا", node.text):
            bits.append("(صح أم خطأ)")
        elif not ar and "true" not in node.text.lower():
            bits.append("(State True or False)")
    return re.sub(r"\s+", " ", " ".join(b for b in bits if b)).strip()


@dataclass
class Guidance:
    """How the teacher wants a part marked: its own key's guidance plus what was written for
    the whole question (on its parents). `scope` says where each scheme / note came from."""
    schemes: List[Tuple[str, str]] = field(default_factory=list)   # (scope, text)
    notes: List[Tuple[str, str]] = field(default_factory=list)     # (scope, text)
    keywords: List[str] = field(default_factory=list)              # this part's own keywords
    shared_keywords: List[str] = field(default_factory=list)       # written for the whole question
    diagrams: List[str] = field(default_factory=list)              # reference diagrams (own first)

    @property
    def own_scheme(self) -> str:
        return next((text for scope, text in self.schemes if scope == "part"), "")

    def is_empty(self) -> bool:
        return not (self.schemes or self.notes or self.keywords or self.shared_keywords or self.diagrams)


def inherited_guidance(node: PaperNode) -> Guidance:
    """The part's own marking scheme, notes, keywords and reference diagrams, then those the
    teacher wrote for the whole question (its parents, nearest first)."""
    g = Guidance()
    own = node.answer
    if own.marking_scheme.strip():
        g.schemes.append(("part", own.marking_scheme.strip()))
    if own.notes.strip():
        g.notes.append(("part", own.notes.strip()))
    g.keywords = list(own.keywords)
    g.diagrams = list(own.diagrams)
    for anc in reversed(node.ancestors()):
        key = anc.answer
        scope = f"question {anc.path_label}"
        if key.marking_scheme.strip():
            g.schemes.append((scope, key.marking_scheme.strip()))
        if key.notes.strip():
            g.notes.append((scope, key.notes.strip()))
        g.shared_keywords.extend(k for k in key.keywords if k not in g.keywords and k not in g.shared_keywords)
        g.diagrams.extend(d for d in key.diagrams if d not in g.diagrams)
    return g


def question_figures(node: PaperNode) -> List[str]:
    """The figure(s) printed with the part, or with the question it belongs to."""
    out = list(node.figures)
    for anc in reversed(node.ancestors()):
        out.extend(f for f in anc.figures if f not in out)
    return out


def context_text(node: PaperNode, limit: int = 6000) -> str:
    """The reading passage / case of the comprehension or case study a part belongs to.

    6000 characters: an unseen passage is often 3000–4000, and its last paragraph is
    where many answers are (the old 1500 cut it off)."""
    for anc in reversed(node.ancestors()):
        if anc.passage:
            title = f'"{anc.passage_title}": ' if anc.passage_title else ""
            text = anc.passage
            if len(text) > limit:
                text = text[:limit].rsplit(" ", 1)[0] + " …"
            return f"{title}{text}"
    return ""


def model_answer_text(node: PaperNode) -> str:
    """The node's model answer as one readable text (what the evaluator compares with)."""
    key = node.answer
    bits: List[str] = []
    ar = node.lang == "ar"
    correct_word = "الإجابة الصحيحة" if ar else "Correct option"
    if node.type == "mcq" and key.correct_option is not None:
        opt = node.options[key.correct_option] if key.correct_option < len(node.options) else ""
        bits.append(f"{correct_word}: {option_label(node, key.correct_option)} {opt}".strip())
    elif node.type == "assertion_reason" and key.correct_option is not None and key.correct_option < 4:
        bits.append(f"{correct_word}: {option_label(node, key.correct_option)} {assertion_reason_options(node)[key.correct_option]}")
    elif node.type == "true_false" and key.true_false is not None:
        bits.append(true_false_word(node, key.true_false))
    elif node.type == "match" and any(v is not None for v in key.match_key):
        pairs = []
        for row, col in enumerate(key.match_key):
            if col is None:
                continue
            right = node.match_right[col] if col < len(node.match_right) else ""
            pairs.append(f"{row + 1} {'←' if ar else '→'} {option_label(node, col)} {right}".strip())
        bits.append("; ".join(pairs))
    if key.text and _norm(key.text) not in {_norm(b) for b in bits}:
        bits.append(key.text)
    if key.accepted:
        bits.append(("يُقبل أيضًا: " if ar else "Also accept: ") + " / ".join(key.accepted))
    return re.sub(r"\s+", " ", " ".join(bits)).strip()


# ═══════════════════════════════════════════════════════════════════════════════
#  OCR markdown → plain lines
# ═══════════════════════════════════════════════════════════════════════════════

PAGE_MARKER_RE = re.compile(r"^\[\[PAGE:(\d+)\]\]$")
# Devanagari, Bengali, Arabic (٠١٢) and Persian / Urdu (۰۱۲) digits → ASCII (question numbers
# are often written in them).
INDIC_DIGITS = str.maketrans("०१२३४५६७८९০১২৩৪৫৬৭৮৯٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 4)
_HTML_TAG_RE = re.compile(
    r"</?(?:br|p|div|span|b|strong|i|em|u|sup|sub|table|thead|tbody|tr|td|th|ul|ol|li|h[1-6]|center|font|mark)\b[^>]*>",
    re.IGNORECASE,
)


def clean_ocr_markdown(text: str) -> str:
    """Strip the markdown the OCR server writes, so line-based parsers see the labels.

    "**1.** Photosynthesis…" → "1. Photosynthesis…", "### Q2" → "Q2", "- 3) …" → "3) …",
    "| 4 | Mitochondria |" → "4. Mitochondria", struck-out text (~~…~~) is dropped (the
    student crossed it out), and page separators become [[PAGE:n]] marker lines, so an
    answer that runs onto the next page stays with its question."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text)).replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(INDIC_DIGITS)
    text = re.sub(r"<!--\s*page\s*[:=]?\s*(\d+)\s*-->", r"\n[[PAGE:\1]]\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = _HTML_TAG_RE.sub(" ", text)
    text = re.sub(r"~~.+?~~", " ", text)

    out: List[str] = []
    page = 1
    seen_content = False
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            out.append("")
            continue
        m = (re.fullmatch(r"-{2,}\s*page\s*(\d+)\s*-{2,}", line, re.IGNORECASE)
             or re.fullmatch(r"\[\[PAGE:(\d+)\]\]", line)
             or re.fullmatch(r"page\s+(\d+)\s*(?:of\s+\d+)?", line, re.IGNORECASE))
        if m:
            page = int(m.group(1))
            out.append(f"[[PAGE:{page}]]")
            continue
        if re.fullmatch(r"(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,}|(?:=\s*){3,}", line):
            # The OCR server joins pages with a bare "---": a page break, not a section.
            if seen_content:
                page += 1
                out.append(f"[[PAGE:{page}]]")
            continue
        if re.fullmatch(r"\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?", line):
            continue   # table header separator
        if line.startswith("|") and line.endswith("|") and line.count("|") >= 2:
            cells = [c.strip() for c in line.strip("|").split("|") if c.strip()]
            if not cells:
                continue
            first = re.sub(r"[*_]", "", cells[0])
            if len(cells) > 1 and re.fullmatch(r"(?:Q\.?\s*)?\d{1,3}[a-z]?\.?|\(?[a-z]\)\.?|\(?[ivx]{1,5}\)\.?", first, re.IGNORECASE):
                line = f"{first.rstrip('.')}. {' '.join(cells[1:])}"
            else:
                line = " | ".join(cells)
        line = re.sub(r"^\s{0,3}#{1,6}\s*", "", line)
        line = re.sub(r"^>\s?", "", line)
        line = re.sub(r"^[-*+•●▪◦]\s+(?=\S)", "", line)
        line = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
        line = re.sub(r"__(.+?)__", r"\1", line)
        line = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])", r"\1", line)
        line = _unwrap_formula_label(line)
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            seen_content = True
            out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


# A label the student wrote in angle brackets: "<a>", "<ii>", "1>". The OCR takes it for HTML: "&lt;i&gt;",
# or a tag with the label after it ("<i> ii>").
_ANGLE_SIGN = r"(?:[ivxIVX]{1,5}|[a-hA-H]|\d{1,2})"
_ANGLE_LABEL_RE = re.compile(
    rf"(?:<|&lt;)\s*(?P<framed>{_ANGLE_SIGN})\s*(?:>|&gt;)(?:\s*(?P<again>{_ANGLE_SIGN})\s*(?:>|&gt;))?"
    rf"|(?<!\w)(?P<closed>{_ANGLE_SIGN})(?:>|&gt;)(?=\s|<|$)")
# What may stand before a label on its line: bullets, arrows, table cells and the labels above it ("Q 3]", "1.").
_ANGLE_LEAD_MAX = 160
_ANGLE_LEAD_RE = re.compile(r"(?:[\s\-–—•*·→⇒|?#\\_]|(?:Q\s?[.)\-]?\s?)?[\[(]?\w{1,3}[.)\]:]{1,2}(?=\s|$|[\[(]))*", re.IGNORECASE)


def _angle_label_value(sign: str) -> Tuple[str, int]:
    """("roman", 2) for "ii", ("letter", 1) for "a", ("num", 3) for "3". "iiii" is iv."""
    low = sign.lower()
    if low.isdigit():
        return "num", int(low)
    if low == "iiii":
        return "roman", 4
    return ("roman", ROMAN_INDEX[low] + 1) if low in ROMAN_INDEX else ("letter", ord(low[0]) - 96 if len(low) == 1 else 0)


def _angle_labels(text: str) -> str:
    """"<a> Wind mill" → "a) Wind mill", "<i> ii> Muscle" → "ii) Muscle", "1> Snake" → "1) Snake".

    Only on a sheet that numbers its answers so: one label follows another ("<a>", "<b>"). "<b>" and "<i>"
    that are closed again ("<b>Cell</b>") are bold and italics (Science 10 A, December 2026: a student's
    "<a> <b> <c>" lost seven answers, "<b>" and "<i>" were taken out as formatting)."""
    if ">" not in text and "&gt;" not in text:
        return text

    def closed_again(m: "re.Match[str]") -> bool:
        """"<b>" with its "</b>", before another "<b>" is opened."""
        if not m["framed"] or m[0][0] != "<":
            return False
        shut = re.compile(rf"<(/?)\s*{re.escape(m['framed'])}\s*>", re.IGNORECASE).search(text, m.start() + 1)
        return shut is not None and shut[1] == "/"

    found: List[Tuple["re.Match[str]", Tuple[str, int]]] = []
    begin, line_end = 0, -1                # the line of the label being looked at
    on_line = (-1, ("", 0))                # the last label of a line: where that line starts, and its value
    for m in _ANGLE_LABEL_RE.finditer(text):
        value = _angle_label_value(m["again"] or m["framed"] or m["closed"])
        while line_end < m.start():
            begin, line_end = line_end + 1, text.find("\n", line_end + 1)
            line_end = line_end if line_end >= 0 else len(text)
        goes_on = bool(m["framed"]) and on_line == (begin, (value[0], value[1] - 1))      # "<a> Wind mill <b> Kinetic energy"
        if not value[1] or not (goes_on or m.start() - begin <= _ANGLE_LEAD_MAX) or closed_again(m):
            continue
        if goes_on or _ANGLE_LEAD_RE.fullmatch(re.sub(r"<[^<>]*>", " ", text[begin:m.start()])):
            found.append((m, value))
            on_line = begin, value
    last: Dict[str, int] = {}
    in_order = False
    for _, (kind, n) in found:
        in_order = in_order or last.get(kind) == n - 1
        last[kind] = n
    if not in_order:
        return text
    out, end = [], 0
    for m, _ in found:
        sign = m["again"] or m["framed"] or m["closed"]
        out += [text[end:m.start()], "iv" if sign.lower() == "iiii" else sign, ") "]
        end = m.end()
    return "".join(out) + text[end:]


_FORMULA_LABEL = r"(?:Q\.?\s*)?(?:\d{1,3}|[ivxIVX]{1,4}|[a-hA-H])\s*[.):]{1,2}|\(\s*(?:[ivxIVX]{1,4}|[a-hA-H]|\d{1,2})\s*\)"


def _unwrap_formula_label(line: str) -> str:
    """A label the OCR wrote inside a formula, as a plain label: "$$\\text{ii) } |A| = …$$" →
    "ii) |A| = …$$", "$$38) \\text{ i.) } 7/18$$" → "38) i.) 7/18$$" (else 37 (ii) and 38 were lost)."""
    before = line
    line = re.sub(rf"^\${{1,2}}\s*\\text\s*\{{\s*({_FORMULA_LABEL})\s*\}}\s*", r"\1 ", line)
    line = re.sub(rf"^\${{1,2}}\s*(?=(?:{_FORMULA_LABEL})\s)", "", line)
    line = re.sub(r"(?<=[.):])\s*\\text\s*\{\s*((?:[ivxIVX]{1,4}|[a-hA-H])\s*[.)]{1,2})\s*\}", r" \1", line)
    if line != before and before.startswith("$") and not line.startswith("$"):
        line = re.sub(r"\s*\${1,2}\s*$", "", line)   # the formula's closing "$$" goes with its opening one
    # A stray circled digit before a part label ("① (b) R = …"): the label is what counts.
    line = re.sub(r"^[①-⑳⓪❶-❿]\s*(?=\()", "", line)
    return line


# ═══════════════════════════════════════════════════════════════════════════════
#  Reading the labels the student wrote
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class AnswerSegment:
    node_id: Optional[str]     # most specific node the text belongs to (a leaf, or a parent)
    text: str
    start_line: int
    end_line: int
    page: int = 1
    explicit: bool = True      # a label was written for it
    # The part the student's label named, when the answer's content showed it answers another part
    # (two answers labelled "(i)", or "(i)" written for the answer to (ii)).
    moved_from: Optional[str] = None
    # How the text was placed: "label" (the student's label), "content" (what the question paper
    # says matches it: text under a question number without its part labels, a corrected label).
    how: str = "label"
    # The question number the student wrote, when the whole answer answers another question and was
    # moved there (_renumber_by_content): "Q.23" for an answer numbered 23 that answers 26.
    renumbered_from: Optional[str] = None
    recovered_heading: bool = False
    # Placed without a label by the whole-sheet mapper, and no other part comes close: nothing for the
    # teacher to check (answer_mapper).
    sure: bool = False


# The OCR misspells the Hindi words for "question" / "answer" often — "परश्न 6.", "परश्चन 8:",
# "पर्ययन 15." for "प्रश्न", "उतर" for "उत्तर" — and a whole sheet then fell under one question
# (everything after "परश्न 6." was read as part of question 5). Any short word from प… to …न, or
# उ… to …र, right before a question number is read as that word.
_HI_QUESTION_OCR = r"प[ऀ-ॣॱ-ॿ]{1,5}?न"
_HI_ANSWER_OCR = r"उ[ऀ-ॣॱ-ॿ]{0,4}?र"
_Q_LEAD_WORD = (r"(?:question|ques|que|qn|q|प्रश्न|" + _HI_QUESTION_OCR + r"|प्र|প্রশ্ন|السؤال|سؤال)")
_A_LEAD_WORD = (r"(?:sol(?:ution|n)?|ans(?:wer)?|उत्तर|" + _HI_ANSWER_OCR + r"|উত্তর"
                r"|الإجابة|الاجابة|إجابة|اجابة|الجواب|جواب)")
_LEAD_WORD = rf"(?:{_Q_LEAD_WORD}|{_A_LEAD_WORD})"
# The separators students write between a question word and its number: none, or a run of
# . : - ) ] — "Q5", "Q.5", "Q-5", "Q) 25.)", "Q.) 29.)". (Physics Final, Dec 2026: "Q) 25.)" was not
# read, and the answers on pages 5–7 were cut up by content.) Shared with pipeline6's older parsers.
Q_LEAD_SEP = r"[.:\-)\]]{0,3}"
# After an answer word only one of . : - ("Ans) 3" may be the answer "3", not question 3).
A_LEAD_SEP = r"[.:\-]?"
# Arabic one-letter abbreviations, written right against the number: "س3" (سؤال), "ج3" (جواب).
# Never with a separator: "ج- 5 سم" is part (ج), not the answer to question 5.
_AR_LEAD_LETTER = r"(?:س|ج)"
# The number a line starts with, with the word before it (if any) captured separately.
_MAIN_RE = re.compile(
    rf"^\s*(?:(?P<lead>{_Q_LEAD_WORD})\s*{Q_LEAD_SEP}\s*|(?P<alead>{_A_LEAD_WORD})\s*{A_LEAD_SEP}\s*"
    rf"|(?P<lead2>{_AR_LEAD_LETTER}) ?)?(?P<num>\d{{1,3}})(?!\d)",
    re.IGNORECASE,
)
# "q1 = 2 μC", "Q1/Q2 = tan 60°", "Q1Q2/r", "q1 - q2": a charge (a variable) at the start of a line
# of working, not question 1 — what follows the number is an operator or another variable. A dash
# before words is a label's ("Q1 - Photosynthesis is …", "Q1- (b)"), so only "- q2" counts.
_VARIABLE_AFTER_RE = re.compile(r"^\s*(?:[=/+×*^<>≈≤≥∝]|-\s*[A-Za-z]\d|[A-Za-z]\d|,\s*[A-Za-z]\d)")
# "Q) 1, R) 2" / "Q-4  S-1": the pairs of a match-the-column answer (rows P Q R S), not question 1.
_MATCH_PAIRS_RE = re.compile(r"^\s*[PQRS]\s*[).:\-→=]+\s*\d{1,2}\s*[,;]?\s*[PQRS]\s*[).:\-→=]+\s*\d", re.IGNORECASE)
_OR_WORD = r"(?:or|अथवा|أو|او)"
_OR_LINE_RE = re.compile(rf"^\s*[(\[]?\s*{_OR_WORD}\s*[)\]]?\s*[.:\-]?\s*$", re.IGNORECASE)
# One part label at the start of a text: "(a)", "(ii)", "a)", "ii.", "b:", "(A)", "i.)", "(A.)".
_SUB_RE = re.compile(r"^\s*(?:\(\s*(?P<p>[a-zA-Z]{1,5}|\d{1,2})\s*\.?\s*\)|(?P<b>[a-zA-Z]{1,5}|\d{1,2})\s*[).:]{1,2}(?=\s|$|\())\s*")
# After a question number: "1.) D", "Q21.)", "5:-" — the separator the student wrote, whole.
_NUMBER_SEP_RE = re.compile(r"^\s*[.):\-]{1,3}(?!\d)\s*")
# "111)", "(11)": how the OCR reads a handwritten "iii)" / "(ii)" (see _parse_reference).
_OCR_ROMAN_RE = re.compile(r"^(\s*\(?\s*)(1{2,3})(?=\s*[).:])")
# "विकल्प (ii):", "Option (b)" — how the two alternatives of an OR question are often labelled.
_ALT_WORD_RE = re.compile(r"^\s*(?:विकल्प|option|choice|alternative)\s*[-:.]?\s*(?=\(|[a-zA-Z]{1,3}\s*[).:])", re.IGNORECASE)

# Only an explicit question prefix followed by a complete label at the
# start of a line. Leave working such as Q1/Q2 and Q1 = 2 C to the parser.
COMPACT_LABEL = re.compile(
    rf"^(?:{_Q_LEAD_WORD})\s*{Q_LEAD_SEP}\s*(\d{{1,3}})([a-z]+)(?=$|[\s.):(\-])"
    r"(?!\s*[=+/*^<>])", re.I | re.ASCII)


def compact_label_index(ids: Iterable[str]) -> Dict[str, List[str]]:
    """Index only paths present in this paper, including numeric parts
    written in Roman numerals. Preserve collisions for teacher review.
    """
    labels: Dict[str, List[str]] = {}
    for qid in ids:
        parts = qid.lower().split(".")
        if len(parts) < 3 or parts[0] != "q" or not parts[1].isdecimal() or "or" in parts:
            continue
        suffix = "".join(ROMAN[int(t)-1] if t.isdecimal() and 1 <= int(t) <= len(ROMAN)
                         else t for t in parts[2:])
        if suffix.isalpha():
            labels.setdefault(parts[1] + suffix, []).append(qid)
    return labels


def _expand_compact_labels(roots: Sequence[PaperNode], lines: List[str],
                           conflicts: Dict[str, str]) -> set:
    """Expand 'Q7ia' to the exact path 'Q.7 (i)(a)' before normal parsing."""
    nodes = node_index(roots)
    labels = compact_label_index(k for k, n in nodes.items() if n.choice == "main")
    blocked = set()
    for i, line in enumerate(lines):
        match = COMPACT_LABEL.match(line)
        if not match:
            continue
        number, suffix = match.groups()
        choices = labels.get(number + suffix.lower(), [])
        if len(choices) == 1:
            parts = choices[0].split(".")[2:]
            lines[i] = f"Q.{number} " + "".join(f"({p})" for p in parts) + line[match.end():]
        elif len(choices) > 1:
            blocked.add(i)
            for qid in choices:
                for leaf in walk_side(nodes[qid]):
                    if leaf.is_leaf:
                        conflicts[leaf.id] = match[0]
    return blocked
# Section headings, never an answer: "Section - C", "SECTION B", "Part A", "खंड - ख (व्यावहारिक व्याकरण)".
_SECTION_RE = re.compile(
    r"^(?:section|part)\s*[-:–—]?\s*[a-z]\b"
    r"|^(?:खंड|खण्ड|भाग)\s*[-:–—]?\s*[ऀ-ॿ]{1,2}(?=\s|$|\(|[.:])"
    r"|^القسم\s+\S+",
    re.IGNORECASE,
)


def _is_roman(s: str) -> bool:
    return s.lower() in ROMAN_INDEX


def _child_for_token(parent: PaperNode, raw: str, strict: bool) -> Optional[PaperNode]:
    """The part of `parent` a written label means.

    strict: the exact label, or the position in the parent's own numbering ("ii" under a
    roman-numbered question). Loose also accepts another numbering ("ii" for (b)), which
    students use when they do not copy the paper's labels."""
    if not parent.children:
        return None
    tok = raw.lower()
    if parent.lang == "ar" and parent.numbering == "roman" and not tok.isdigit():
        # An Arabic paper prints these parts (1) (2) (3): a letter here ("i" from ط, "v" from ت)
        # is an Arabic part letter of a question higher up, never a Roman numeral.
        return None
    for c in parent.children:
        if c.token == tok:
            return c
    ordinals: List[int] = []
    numbering = parent.numbering
    if tok.isdigit() and (numbering == "numeric" or (numbering == "roman" and parent.lang == "ar")):
        ordinals.append(int(tok))   # an Arabic paper prints its Roman-numbered parts (1) (2) (3)
    elif numbering == "roman" and _is_roman(tok):
        ordinals.append(ROMAN_INDEX[tok] + 1)
    elif numbering in ("alpha", "upper") and len(tok) == 1 and tok.isalpha():
        ordinals.append(ord(tok) - 96)
    if not strict:
        # Another numbering than the paper's — also when the paper's own reading is out of range:
        # "i" under parts (A) (B) is the first part, not the ninth (as "ii" already meant (b)).
        if tok.isdigit():
            ordinals.append(int(tok))
        if _is_roman(tok):
            ordinals.append(ROMAN_INDEX[tok] + 1)
        if len(tok) == 1 and tok.isalpha():
            ordinals.append(ord(tok) - 96)
    for ordinal in ordinals:
        if 1 <= ordinal <= len(parent.children):
            return parent.children[ordinal - 1]
    return None


_STOP = {"the", "and", "for", "are", "was", "with", "that", "this", "from", "what", "which", "how",
         "answer", "question", "marks", "explain", "write", "give", "following", "any", "two", "three",
         "its", "has", "have", "will", "can", "into", "also", "they", "their", "there", "these", "those",
         # Arabic (folded: ة → ه, one alef)
         "التي", "الذي", "الذين", "هذا", "هذه", "ذلك", "تلك", "على", "الي", "الى", "عن", "من", "في", "مع",
         "كان", "كانت", "يكون", "هو", "هي", "هم", "ما", "ماذا", "كيف", "لماذا", "متي", "اين", "اجب", "اشرح",
         "اكتب", "اذكر", "السوال", "سوال", "الاجابه", "اجابه", "درجه", "الدرجه", "التاليه", "يلي", "مما", "بين",
         "عند", "بعد", "قبل", "كل", "او", "ثم", "لكن", "ايضا", "غير", "قد", "لقد", "انه", "انها", "ان", "الا"}


# ═══════════════════════════════════════════════════════════════════════════════
#  Comparing contents (which question a piece of writing answers)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Python's \w does not match the vowel signs, virama and nukta of Hindi and the other Indic scripts,
# so "लक्ष्मण के वचन" split into "लक", "ष", "मण"… and nothing written in Hindi could be compared.
# Words are read here with those marks, then compared WITHOUT them ("प्रश्न" and the OCR's "परश्न"
# are both "परशन"): OCR gets the marks wrong far more often than the letters. Nearly-equal words
# also count ("सावधानी" / "भावधानी"), weighted by how rare the word is in the paper, so a word
# every question uses ("लिखिए", "explain") decides nothing.

# Indic letters, vowel signs, virama, nukta and nasal marks (U+0900–U+0D7F), without the dandas ।॥.
_INDIC = "ऀ-ॣ०-ൿ"
_TOKEN_RE = re.compile(rf"[\w{_INDIC}]+")
_LATEX_INVERSE_RE = re.compile(r"\^\s*\{?\s*-\s*1\s*\}?")      # A^{-1}, \sin^{-1}  → "inv"
_LATEX_CMD_RE = re.compile(r"\\([a-zA-Z]+)")
# The OCR writes a formula in LaTeX ("2\text{CH}_3\text{CHO}", "H_2SO_4"), the paper as plain text
# ("2CH3CHO", "H2SO4"): without the text wrappers and with the subscripts joined, both are one word
# (Chemistry Mid Term, Dec 2026: no formula of the student's matched the paper's).
_LATEX_WRAP_RE = re.compile(r"\\(?:text|mathrm|mathbf|mathit|textbf|textit|textrm|operatorname|rm|bf)\s*\{([^{}]*)\}")
_LATEX_SUB_RE = re.compile(r"(?<=[A-Za-z0-9)\]])\s*_\s*(?:\{\s*([A-Za-z0-9]{1,3})\s*\}|([A-Za-z0-9]))")

_TOKEN_STOP_WORDS = (
    # English (two letters too: math tokens such as "dx", "ln" are kept)
    "is of to in on at an as be by it or we if so do no up he she his her our you your all not but "
    "the and for are was were with that this from what which how why who whom when where whose "
    "answer answers question questions marks mark explain write give following any two three four five "
    "its has have had will can could would should into also they them their there these those then than "
    "find show prove evaluate compute calculate determine solve using use given let state define describe "
    "name list each some such been being does done did very more most other same only both "
    # Hindi (as written; compared without vowel signs)
    "और है हैं था थी थे पर यह वह इस उस इन उन एक भी तो ही नहीं क्या कि जो लिए किया करते करना करने करके "
    "होता होती होते होने जाता जाती जाते गया गई गए रहा रही रहे उत्तर प्रश्न लिखिए लिखें कीजिए दीजिए "
    "आधार निम्नलिखित शब्दों लगभग किन्हीं किसी विकल्प सही उचित उपयुक्त चयन दिए गये अपने आप आपके "
    "उनके उसके इसके सकते वाले वाली वाला द्वारा तथा एवं अथवा यदि जैसे कर हो कहा जब तब अब सब कुछ बहुत "
    "पाठ प्रश्नों उत्तरों अंक "
    # LaTeX layout words (the OCR writes formulas in LaTeX)
    "begin end bmatrix pmatrix vmatrix matrix array cases left right text mathrm displaystyle quad "
    "hline dfrac tfrac cdot ldots dots"
)


def _skeleton(word: str) -> str:
    """A word without combining marks (Indic vowel signs, virama, nukta, anusvara; Arabic harakat)."""
    return "".join(c for c in word if not unicodedata.category(c).startswith("M"))


_TOKEN_STOP = {_skeleton(w).lower() for w in _TOKEN_STOP_WORDS.split()} | {_skeleton(w) for w in _STOP}


def content_tokens(text: str) -> List[str]:
    """The words of a text for comparing contents, in order: lower case, Arabic folded, Indic words
    without their vowel signs, LaTeX commands as plain words ("\\frac" → "frac"), A^{2} → "a2",
    A^{-1} → "ainv". Stop words, single letters and single digits are left out."""
    s = fold_arabic(unicodedata.normalize("NFC", text or ""))
    s = _LATEX_INVERSE_RE.sub("inv", s)
    s = _LATEX_WRAP_RE.sub(r"\1", s)
    s = _LATEX_SUB_RE.sub(lambda m: m.group(1) or m.group(2), s)
    s = _LATEX_CMD_RE.sub(r" \1 ", s)
    s = re.sub(r"[\^{}]", "", s)
    out: List[str] = []
    for raw in _TOKEN_RE.findall(s):
        tok = _skeleton(raw).lower().strip("_")
        if len(tok) < 2 or tok in _TOKEN_STOP:
            continue
        out.append(tok)
    return out


def _words(text: str) -> set:
    return set(content_tokens(text))


def _node_ref_text(node: PaperNode) -> str:
    """What the question paper says for a node: its text, options, assertion / reason, match columns
    (with its parts', for a question with parts). Never the model answer: answers are placed by the
    question paper, and a wrong answer must not be pulled towards the question it resembles."""
    bits: List[str] = []
    for n in walk_side(node):
        bits.extend([n.text, n.assertion, n.reason, " ".join(n.options), " ".join(n.match_left), " ".join(n.match_right)])
    return " ".join(b for b in bits if b)


def paper_weights(roots: Sequence[PaperNode]) -> Dict[str, float]:
    """How much each word of the paper says about which question an answer belongs to (inverse
    document frequency over the leaves: a word in one question only weighs most)."""
    docs = [set(content_tokens(_node_ref_text(leaf))) for leaf in leaves(roots)]
    if not docs:
        return {}
    df: Dict[str, int] = {}
    for d in docs:
        for t in d:
            df[t] = df.get(t, 0) + 1
    n = len(docs)
    return {t: math.log(1.0 + n / c) for t, c in df.items()}


def _fuzzy_hit(tok: str, pool: set, pool_by_len: Dict[int, List[str]]) -> bool:
    """`tok` is in the pool, or (4+ letters) a word of nearly the same spelling is ("भावधानी" for
    "सावधानी": OCR swaps similar letters)."""
    if tok in pool:
        return True
    if len(tok) < 4:
        return False
    for size in range(len(tok) - 2, len(tok) + 3):
        for other in pool_by_len.get(size, ()):
            sm = difflib.SequenceMatcher(None, tok, other, autojunk=False)
            if sm.real_quick_ratio() >= 0.75 and sm.quick_ratio() >= 0.75 and sm.ratio() >= 0.75:
                return True
    return False


_FRAC_RE = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")


def formula_grams(text: str, n: int = 4) -> set:
    """Character n-grams of the formulas in a text (each with a digit or an operator): the same
    formula typed in the paper ("\\dfrac{x - 1}{2} = \\dfrac{y - 2}{3}") and written by the
    student ("(x-1)/2 = (y-2)/3") share them, words never do."""
    s = (text or "").lower().replace("−", "-").replace("–", "-")
    s = _FRAC_RE.sub(r"\1/\2", s)
    s = _LATEX_CMD_RE.sub(" ", s)
    s = re.sub(r"[^a-z0-9=+\-*/^.]", "", s)
    return {s[i:i + n] for i in range(len(s) - n + 1) if re.search(r"[0-9=+\-*/^]", s[i:i + n])}


def formula_containment(ref_text: str, text: str) -> float:
    """Share of the formulas written in `text` that are also in `ref_text` (0 when `text` has
    fewer than three formula grams)."""
    got = formula_grams(text)
    if len(got) < 3:
        return 0.0
    return len(got & formula_grams(ref_text)) / len(got)


def content_similarity(ref_text: str, text: str, weights: Optional[Dict[str, float]] = None) -> float:
    """How much of what `ref_text` (a question) says is found in `text` (an answer), 0–1: the
    weighted share of its words, or of its formulas, whichever is higher."""
    word_sim = _word_similarity(ref_text, text, weights)
    ref_f = formula_grams(ref_text)
    if len(ref_f) < 3:
        return word_sim
    got_f = formula_grams(text)
    return max(word_sim, len(ref_f & got_f) / len(ref_f) if got_f else 0.0)


def _word_similarity(ref_text: str, text: str, weights: Optional[Dict[str, float]] = None) -> float:
    """Weighted share of the words of `ref_text` found in `text`, 0–1."""
    ref = set(content_tokens(ref_text))
    if not ref:
        return 0.0
    got = set(content_tokens(text))
    if not got:
        return 0.0
    by_len: Dict[int, List[str]] = {}
    for t in got:
        by_len.setdefault(len(t), []).append(t)
    default = max(weights.values()) if weights else 1.0
    total = hit = 0.0
    for t in ref:
        w = weights.get(t, default) if weights else 1.0
        total += w
        if _fuzzy_hit(t, got, by_len):
            hit += w
    return hit / total if total else 0.0


def _overlap(node: PaperNode, text: str, weights: Optional[Dict[str, float]] = None) -> float:
    """How well `text` matches what the question paper says for `node` (0–1)."""
    return content_similarity(_node_ref_text(node), text, weights)


def _or_side(root: Optional[PaperNode], tok: Optional[str]) -> Optional[str]:
    """"main" / "or" when `tok` names a side of a question with an OR alternative: students and
    teachers label the alternatives "(a)" / "(b)", "(i)" / "(ii)", "विकल्प (i)" / "विकल्प (ii)"
    ("Q22(b)", "26 a)", "32(a).").

    A label that is a part of either side is that part, never a side: "(b)" on a question whose main
    side has parts (a) (b). Otherwise sides with parts are named too — the CBSE layout
    "19 (a) … OR (b) (i) … (ii) …" and "31 (a) (i) … OR (b) (i) …" (Physics Final, Dec 2026: 19's two
    alternatives were read as one answer, the correct (b) scored 0 and "keep the better" never ran)."""
    if root is None or tok is None or root.alternative is None:
        return None
    if root.type in ("mcq", "assertion_reason"):
        return None   # there the letters are the options
    t = tok.strip().lower()
    side = "main" if t in ("a", "i") else "or" if t in ("b", "ii") else None
    if side is None:
        return None
    # Numbered like a part deeper down ("(A)" where 31 (i) has parts (A) (B), "ii)" where a side has
    # parts (i) (ii)): that part. A side's own parts count in any numbering.
    style = "roman" if t in ("i", "ii") else ("upper" if tok.strip().isupper() else "alpha")
    for s in (root, root.alternative):
        for n in walk_side(s):
            if n.children and (n is s or n.numbering == style) and _child_for_token(n, t, strict=True) is not None:
                return None
    return side


_CHOICE_ONLY_RE = re.compile(r"[(\[]?\s*(?:[a-eA-E]|[कखगघ])\s*[)\].]?")


def _choice_answer(root: PaperNode, text: str) -> bool:
    """`text` is nothing but an objective answer for `root`: "C", "(c)", "c)", "True", "ख" — what
    follows the number in a run of MCQ answers ("9.) C")."""
    if not root.is_leaf or root.type not in ("mcq", "assertion_reason", "true_false"):
        return False
    t = text.strip()
    if not t or len(t.split()) > 2:
        return False
    if root.type == "true_false":
        return read_true_false(t) is not None
    return bool(_CHOICE_ONLY_RE.fullmatch(t))


class _Reader:
    """Where in the paper the student is while their sheet is read top to bottom."""

    def __init__(self, roots: Sequence[PaperNode], weights: Optional[Dict[str, float]] = None):
        self.by_number = {r.ordinal: r for r in roots}
        self.side: Optional[PaperNode] = None   # main or OR side of the current question
        self.node: Optional[PaperNode] = None   # deepest node reached
        self.list_no: Optional[int] = None      # last number read as a list item inside an answer
        self.roman_group: Optional[str] = None
        self.weights = weights if weights is not None else paper_weights(roots)
        self.side_label = False                 # the last reference named a side: "(a)" / "(b)", "विकल्प (ii)"
        self.head: Optional[Tuple[int, bool]] = None   # last line's question number: (number, read as a label)

    def main_root(self) -> Optional[PaperNode]:
        """The main side of the question the student is in."""
        return self.by_number.get(self.side.ordinal) if self.side is not None else None

    def enter_side(self, side: str) -> Optional[PaperNode]:
        """Go to the main ("main") or OR ("or") side of the current question."""
        main = self.main_root()
        if main is None:
            return None
        target = main.alternative if side == "or" else main
        if target is None:
            return None
        self.side = target
        self.node = target
        return target

    def main_of(self, node: PaperNode) -> PaperNode:
        return self.by_number.get(node.ordinal, node) if node.depth == 0 else node

    def enter(self, number: int, alt: bool = False) -> PaperNode:
        self.roman_group = None
        root = self.by_number[number]
        if alt and root.alternative is not None:
            root = root.alternative
        self.side = root
        self.node = root
        self.list_no = None
        return root

    def switch_to_or(self) -> bool:
        if self.side is None:
            return False
        main = self.by_number.get(self.side.ordinal)
        if main is None or main.alternative is None:
            return False
        self.side = main.alternative
        self.node = self.side
        return True

    def resolve_part(self, tok: str, *, exact_only: bool = False) -> Optional[PaperNode]:
        """A part label written on its own line: the current part's own part, a sibling,
        or a part higher up — strict labels first, then other numberings."""
        if self.side is None:
            return None
        for strict in ((True,) if exact_only else (True, False)):
            node = self.node or self.side
            while True:
                child = _child_for_token(node, tok, strict)
                if child is not None:
                    return child
                if node is self.side or node.parent is None:
                    break
                node = node.parent
            if self.side is not None and node is not self.side:
                child = _child_for_token(self.side, tok, strict)
                if child is not None:
                    return child
        return None


def _descend(node: PaperNode, tail: str, reader: _Reader) -> Tuple[PaperNode, str]:
    """Follow labels written right after a reference: "(b)(ii)", "b (ii)", "b.ii", "bii"."""
    while node.children:
        tail = re.sub(r"^[.\-\s]+", "", tail) if re.match(r"^[.\-]\s*[a-zA-Z(]", tail) else tail
        m = _SUB_RE.match(tail)
        tok = None
        end = 0
        if m:
            tok = m.group("p") or m.group("b")
            end = m.end()
        else:
            # Attached without brackets: "b ii" / "bii" / "b " right after the number.
            am = re.match(r"^\s*([a-zA-Z]{1,5})(?=\s|$|[(.:\-])", tail)
            if am:
                tok, end = am.group(1), am.end()
        if tok is None:
            break
        child = _child_for_token(node, tok, strict=False)
        if child is None:
            # "bii": a letter then a Roman numeral, attached.
            two = re.match(r"^([a-zA-Z])([ivx]{1,4})$", tok, re.IGNORECASE)
            first = _child_for_token(node, two.group(1), strict=True) if two else None
            second = _child_for_token(first, two.group(2), strict=True) if first is not None and first.children else None
            if second is None:
                break
            node, tail = second, tail[end:]
            reader.roman_group = first.id
            continue
        # "Q1 i) Mercury" starts the same sequence as "Q1" then "i) Mercury".
        reader.roman_group = node.id if _is_roman(tok) else None
        node, tail = child, tail[end:]
        tail = re.sub(r"^\s*[.):\-]{1,3}\s*", "", tail)
    return node, tail.strip()


def number_is_a_value(lead: str, after: str, line: str = "") -> bool:
    """The number written after `lead` belongs to the working, not a question label: a charge
    "q1 = 2 μC" / "Q1/Q2 = …" (lead "q"), a final value "Ans: 12 V" / "Ans. 2.34 × 10^-12 m" (an
    answer word), or the pairs of a match-the-column answer "Q) 1, R) 2" (rows P Q R S).
    `after` is the text after the number, `line` the whole line. Every reader of question numbers
    asks this (here and pipeline6._question_header_match), so they read the same labels."""
    lead = (lead or "").strip()
    if lead.lower() == "q" and (_VARIABLE_AFTER_RE.match(after) or _MATCH_PAIRS_RE.match(line or "")):
        return True
    return bool(lead) and bool(re.fullmatch(_A_LEAD_WORD, lead, re.IGNORECASE)) and science_text.looks_like_value(after)


def _not_a_question_number(m: "re.Match[str]", line: str, reader: _Reader) -> bool:
    """The number at the start of `line` (matched by _MAIN_RE) belongs to the working, not a label
    (number_is_a_value), or names a row of the match question being answered."""
    after = line[m.end():]          # `line` is stripped, as _MAIN_RE matched it
    q_lead = m.group("lead")
    if number_is_a_value(q_lead or m.group("alead") or "", after, line):
        return True
    if q_lead and q_lead.lower() == "q":
        node = reader.node
        if node is not None and node.is_leaf and node.type == "match":
            return True   # "Q) 4" on its own line under a match question: row Q, column 4
    return False


def _drop_repeated_number(tail: str, number: int) -> str:
    """The answer after a question number, without the same number written again: the OCR's own
    list number then the student's label, "1. 1.) C" → "C" (Chemistry Mid Term, Dec 2026: all 16
    multiple-choice letters were read as "1.) C", found no option and scored 0). Only a number
    closed by "." or ")" with an answer after it: "1. 1.5 m", "5. 5 - 3 = 2" and an option number
    written alone ("3. 3)") are kept."""
    m = re.match(rf"^\s*(?:(?:{_Q_LEAD_WORD})\s*{Q_LEAD_SEP}\s*)?0*{number}\s*[.)]{{1,2}}(?=\s|$|\()\s*",
                 tail, re.IGNORECASE)
    if m and tail[m.end():].strip():
        return tail[m.end():]
    return tail


def _parse_reference(line: str, reader: _Reader, peek: str = "",
                     forced: Optional[int] = None) -> Tuple[Optional[PaperNode], str, bool]:
    """(node the line starts, rest of the line, "OR" seen).

    Recognises "5.", "Q5", "Ans 5:", "5(a)", "5 (b) (ii)", "5b(ii)", "5.a.ii", "(a)", "ii)",
    "5 OR", and a bare "OR". A part label is only taken when the paper has that part, so
    an MCQ answer like "(b) Ribosome" under a question without parts stays answer text.
    On a question whose OR alternative and main side have no parts, "(a)" / "(i)" names the
    main side and "(b)" / "(ii)" the OR side ("Q22(b)", "26 a)", "विकल्प (ii):").
    `peek` is the next line, used when a bare number stands alone on its line.
    `forced`: the question this line's number really is (_renumber_by_content) — the line is read
    as that question's label, whatever number the student wrote.
    Sets reader.head to (number written, read as a question label) when the line starts with a
    question number of the paper."""
    s = line.strip()
    reader.side_label = False
    reader.head = None
    if _OR_LINE_RE.match(s):
        return None, "", True
    # "111) B.) …": the OCR's digits for the student's "iii)" — the part label, when the paper has no
    # such question number and the question being answered has that part.
    om = _OCR_ROMAN_RE.match(s)
    if om and reader.side is not None and int(om.group(2)) not in reader.by_number:
        roman = "i" * len(om.group(2))
        if reader.resolve_part(roman) is not None:
            s = s[:om.start(2)] + roman + s[om.end(2):]

    m = _MAIN_RE.match(s)
    if forced is not None and m is not None and forced in reader.by_number:
        s = s[:m.start("num")] + str(forced) + s[m.end("num"):]
        m = _MAIN_RE.match(s)
    if m and int(m.group("num")) in reader.by_number and (forced is not None or not _not_a_question_number(m, s, reader)):
        number = int(m.group("num"))
        lead = m.group("lead") or m.group("alead") or m.group("lead2")
        after = s[m.end():]
        root = reader.by_number[number]
        sep = _NUMBER_SEP_RE.match(after)
        or_m = re.match(rf"^\s*[(\[]?\s*{_OR_WORD}\s*[)\]]?(?=\s|$|[.:\-])\s*[.:\-]?\s*", after if not sep else after[sep.end():], re.IGNORECASE)
        bracket = re.match(r"^\s*\(\s*([a-zA-Z]{1,5}|\d{1,2})\s*\.?\s*\)", after)
        attached = re.match(r"^([a-zA-Z]{1,5})(?=$|[\s().:\-])", after)
        # "26 a) …", "34 b. …": a part label after a space, closed by a bracket or a dot.
        spaced = None if (bracket or attached) else re.match(r"^\s+([a-zA-Z]{1,4})\s*[).]{1,2}(?=\s|$)", after)
        label_m = bracket or attached or spaced
        tok = label_m.group(1) if label_m else None
        side = _or_side(root, tok)
        # "19) a) …", "31.) (b) (i) …": the side label written after the number's own separator.
        side_after_sep = None
        if side is None and label_m is None and sep:
            sm2 = _SUB_RE.match(after[sep.end():])
            if sm2:
                side = _or_side(root, sm2.group("p") or sm2.group("b"))
                side_after_sep = sm2 if side is not None else None
        has_part = side is not None or bool(tok and _child_for_token(root, tok, strict=False)) or \
            bool(attached and re.fullmatch(r"[a-zA-Z][ivx]{1,4}", attached.group(1), re.IGNORECASE))
        alt = (bool(or_m) and root.alternative is not None) or side == "or"
        bare = not lead and not has_part and not alt
        is_ref = bool(lead) or has_part or alt or bool(sep) or not after.strip() or forced is not None
        if is_ref and bare and reader.side is not None and forced is None:
            current = reader.side.ordinal
            text_after = (after[sep.end():] if sep else after).strip()
            probe = text_after or peek   # the next line only when the number stands alone
            # Students number points inside an answer ("1. Mitochondria  2. Ribosome"), and
            # sometimes answer out of order. A bare number that goes back, or continues such
            # a list, starts a question only if what follows reads like that question's answer.
            previous = reader.node
            if (previous and previous.parent and previous.parent.numbering == "numeric"
                    and previous.ordinal + 1 == number <= len(previous.parent.children)
                    and ((not text_after and peek.startswith("→"))
                         or (previous.parent.parent and previous.parent.parent.numbering == "upper"
                             and (re.match(r"^i[.)]\s+", text_after, re.I)
                                  or after.startswith(".)"))))):
                # The next row of the same numbered group, with the booklet's
                # answer arrow on the next line. An explicit Q number still wins.
                is_ref = False
            elif number <= current or (reader.list_no is not None and number == reader.list_no + 1):
                if _choice_answer(root, text_after):
                    is_ref = True   # "9.) C" in a run of MCQ answers written out of order
                else:
                    there = _overlap(root, probe, reader.weights)
                    is_ref = there >= 0.12 and there > _overlap(reader.node or reader.side, probe, reader.weights) + 0.05
            if not is_ref:
                reader.list_no = number
        # A number written like a label ("25.) ii) …", "Q25") that the reader took as a list item may
        # still be a question label (_renumber_by_content); "7A = [[21, 14] …" is working.
        if is_ref or sep or lead:
            reader.head = (number, is_ref)
        if is_ref:
            root_node = reader.enter(number, alt=alt)
            tail = after
            if side is not None and label_m is not None:
                tail = re.sub(r"^\s*[.):\-]{1,3}\s*", "", after[label_m.end():])
            elif side_after_sep is not None:
                tail = after[sep.end():][side_after_sep.end():]
            elif sep:
                tail = after[sep.end():]
            if or_m and alt and side is None:
                tail = (after[sep.end():] if sep else after)[or_m.end():]
            tail = _drop_repeated_number(tail, number)
            node, tail = _descend(root_node, tail, reader)
            reader.node = node
            return node, tail, alt

    # "विकल्प (ii): …" under a question whose two alternatives have no parts: the label alone.
    main = reader.main_root()
    if main is not None and _or_side(main, "a") is not None:
        s = _ALT_WORD_RE.sub("", s, count=1)
    sm = _SUB_RE.match(s)
    if sm and reader.side is not None:
        tok = sm.group("p") or sm.group("b")
        # A capital letter + "." starts many sentences ("A cell is …"): a label only in
        # brackets, or when this question really numbers its parts (A), (B).
        if not s.lstrip().startswith("(") and len(tok) == 1 and tok.isupper():
            parent = reader.node if reader.node is not None and reader.node.children else (
                reader.node.parent if reader.node is not None and reader.node.parent is not None else reader.side)
            # After A.1, A.2, ... the next "B)" belongs to the upper-case
            # section one level up, even though the last parent used numbers.
            section = reader.resolve_part(tok, exact_only=True)
            if (parent is None or parent.numbering != "upper") and not (
                section and section.parent and section.parent.numbering == "upper"
            ):
                return None, s, False
        side = _or_side(main, tok)
        if side is not None:
            node = reader.enter_side(side)
            if node is not None:
                reader.side_label = True
                tail = re.sub(r"^\s*[.):\-]{1,3}\s*", "", s[sm.end():]).strip()
                node, tail = _descend(node, tail, reader)   # "b) i) R = …": part (i) of the OR side
                reader.node = node
                return node, tail, side == "or"
        # A roman list inside a labelled answer isn't a request to start
        # again at (a), (b) or (1), (2). Keep genuine roman parts and the
        # alternative numbering students use directly under a group.
        in_answer = reader.node is not None and reader.node.is_leaf
        alternate = (in_answer and reader.node.parent is not None
                     and reader.node.parent.id == reader.roman_group)
        node = reader.resolve_part(tok, exact_only=in_answer and _is_roman(tok) and not alternate)
        if node is not None:
            reader.roman_group = node.parent.id if _is_roman(tok) and node.parent else None
            node, tail = _descend(node, s[sm.end():], reader)
            reader.node = node
            return node, tail, False
    return None, s, False


def _statement_label(node: PaperNode, label: str) -> bool:
    """An upper-case Roman label ("(IV)") printed in the question's own text or options: a
    statement numbered in the question ("कथन (I), (III) और (IV) सही हैं"), not a part label."""
    compact = re.sub(r"\s+", "", label)
    if not re.fullmatch(r"\(?[IVX]{1,4}\)", compact):
        return False
    hay = re.sub(r"\s+", "", " ".join([node.text] + list(node.options)))
    inner = compact.strip("()")
    return f"({inner})" in hay or f"{inner})" in hay


def _split_inline(start: PaperNode, rest: str, shown: Optional[str] = None) -> List[Tuple[PaperNode, str]]:
    """"(a) mitochondria (b) ribosome" on one line → one piece per part.

    Splits only at labels of real parts that come LATER in the paper than the current
    piece, and only after some answer text — so "(a) (b)" (an MCQ answer right after its
    label) or a list inside an answer is not cut up. `rest` is read for labels; the pieces are
    cut from `shown` (the student's own text, with Arabic labels) when it lines up with it."""
    if shown is None or len(shown) != len(rest):
        shown = rest
    labels = list(re.finditer(r"(?:(?<=\s)|(?<=;)|(?<=,)|(?<=،)|^)(\(\s*[a-zA-Z]{1,5}\s*\)|[a-zA-Z]{1,5}\))\s*", rest))
    if not labels:
        return [(start, shown)]
    pieces: List[Tuple[PaperNode, str]] = []
    current = start
    piece_start = 0
    side_root = start
    while side_root.parent is not None:
        side_root = side_root.parent
    for m in labels:
        tok = _label_token(m.group(1))
        body = rest[piece_start:m.start()].strip(" ;,،")
        if not body:
            continue
        # The label means a part next to (or inside) the current one, strictly numbered.
        target = None
        node: Optional[PaperNode] = current
        while node is not None and target is None:
            target = _child_for_token(node, tok, strict=True)
            node = node.parent
        if target is None or target.order <= current.order or target is current:
            continue
        if current.is_leaf and current.type in ("mcq", "assertion_reason") and len(tok) == 1 \
                and read_option_choice(current, body) is None:
            continue   # "(a) the answer is (b)": that letter is the option chosen
        if current.is_leaf and current.type in ("mcq", "assertion_reason") and _statement_label(current, m.group(1)):
            continue   # "(C) कथन (I), (III) और (IV) सही हैं": the statements of the question, not part (iv)
        pieces.append((current, shown[piece_start:m.start()].strip(" ;,،")))
        current = target
        piece_start = m.end()
    pieces.append((current, shown[piece_start:].strip(" ;,،")))
    return [(n, t) for n, t in pieces if t or n is current]


def _is_option_line(node: PaperNode, line: str) -> bool:
    """"(b)" or "(b) Ribosome" written as the answer to an MCQ / Assertion–Reason part."""
    m = _SUB_RE.match(line)
    if not m:
        return False
    tok = m.group("p") or m.group("b")
    if len(tok) != 1 or not tok.isalpha():
        return False
    idx = ord(tok.lower()) - 97
    options = node.options if node.type == "mcq" and node.options else assertion_reason_options(node)
    if idx >= len(options):
        return False
    rest = line[m.end():].strip()
    if not rest:
        return True
    return _similar(rest, options[idx]) >= 0.6 or any(_similar(rest, o) >= 0.8 for o in options) or len(rest.split()) <= 2


_FORM_HEADER = re.compile(r"^(?:(?:[QST]\.\s*No\.|प्र\.\s*क्र\.)\s*)+$", re.I)
_ANSWER_GUIDE = re.compile(r"(?:\\?_){3,}\s*\?\s*$")
_BOOKLET_TOKEN = r"(?:\d{1,2}|[a-zA-Z]|[ivxIVX]{2,4}|[①-⑳])"
_BOOKLET_GUIDE = re.compile(r"(?:[-—]*→|—+>|—{2,}|(?:\\?_){3,})\s*\?(?:\s*—\?)?$")
_BOOKLET_LABEL = re.compile(rf"^\(?({_BOOKLET_TOKEN})\)?$")


def _booklet_rows(lines: List[str]) -> List[str]:
    """Read a ruled form's label column before parsing the answer column.

    A repeated answer guide is required. A circled number inside an answer
    without a guide stays a list item, and chemical arrows stay intact.
    """
    normalized = [re.sub(r"\$\\rightarrow\s*(\??)\$", r"→\1", s) for s in lines]
    if sum(bool(_BOOKLET_GUIDE.search(s)) for s in normalized) < 2:
        return lines
    form = any(_FORM_HEADER.fullmatch(s) or _BOOKLET_GUIDE.fullmatch(s) for s in normalized)
    out = []
    for i, s in enumerate(normalized):
        following = next((row for row in normalized[i+1:i+3] if row), "")
        guide = _BOOKLET_GUIDE.search(s)
        prefix = s[:guide.start()].rstrip() if guide else s
        if (guide and not prefix) or (form and re.fullmatch(r"[-—]*→", s)):
            continue
        # In chemistry and algebra even a single letter can be a reagent
        # or variable. Only interpret letter labels in a printed form.
        if not form and not prefix.isdecimal():
            out.append(lines[i])
            continue
        if guide or _BOOKLET_GUIDE.fullmatch(following):
            label = _BOOKLET_LABEL.fullmatch(prefix)
            if label and label[1].lower() != "q":
                s = unicodedata.normalize("NFKC", label[1]) + ")"
            elif guide and re.fullmatch(r"Q[.)]?\s*\d{1,3}\s*\(?[a-zA-Z①-⑳]?\)?", prefix, re.I):
                s = re.sub(r"([①-⑳])$", lambda m: "(" + unicodedata.normalize("NFKC", m[1]) + ")", prefix)
            elif not label and not s.startswith("Q"):
                s = lines[i]
        elif not s.startswith("→"):
            s = lines[i]
        # A guide followed by an arrow and a lettered subpart.
        s = re.sub(r"^→\s*(?=[a-zA-Z]\)\s*→)", "", s)
        s = re.sub(r"^→\s*([ivx]+)$", r"\1)", s)
        if re.fullmatch(r"[ivx]+\)", s) and next((t for t in reversed(out[-3:]) if t), "") == s:
            continue
        out.append(s)
    return out


# Printed on the cover of a board's answer book, in the words of one or more boards. No student writes
# four of these in an answer.
_COVER_PRINT = [re.compile(p, re.IGNORECASE) for p in (
    r"bar\s?code|बारकोड",
    r"candidate'?s?\s+sign|sign(?:ature)?\s+of\s+(?:the\s+)?candidate|क्षार्थीची\s+सही",
    r"(?:supervisor|invigilator)'?s?\s+sign|sign(?:ature)?\s+of\s+(?:the\s+)?(?:supervisor|invigilator)|पर्यवेक्षक",
    r"\bcent(?:er|re)\s+(?:no|number)\b|के(?:ं|न्)द्र\s+क्रमांक",
    r"\bseat\s+(?:no|number)\b|बैठक\s+क्रमांक",
    r"paper\s+set\s+code",
    r"main\s+answer\s+book|supplementary\s+answer|उत्तरपत्रिके",
    r"suppl[ie]ments?\s+attached|no\.?\s+of\s+suppl[ie]ments?",
    r"\bhol+ow?\s?craft\s+sticker",
    r"\bUID\b",
    r"remarks\s+of\s+(?:the\s+)?cent(?:er|re)|malpractices?|गैरमार्ग",
    r"language\s+of\s+answer|medium\s+of\s+answer|उत्तर\s+लेखनाची\s+भाषा",
    r"to\s+be\s+filled\s+(?:in\s+)?by\s+the\s+(?:candidate|student|examiner|invigilator)",
    r"instructions?\s+(?:to|for)\s+(?:the\s+)?(?:candidate|student|examinee)s?",
)]
_COVER_PRINT_MIN = 4
_ANSWER_HEADING_RE = re.compile(r"\s*(?:q(?:uestion)?|ans)\s*[.)-]?\s*\d", re.IGNORECASE)
# The first line of the student's own under the print: "Q.1", "1) (b) metaphase", "A] Interferon".
_FIRST_ANSWER_RE = re.compile(r"\W*(?:(?:q(?:uestion)?|ans)\s*[.)-]?\s*\d|[\[(]?(?:\d{1,2}|[a-h]|[ivx]{1,4})[.)\]]{1,2}\s*\S)",
                              re.IGNORECASE)


def without_cover(page: List[str]) -> List[str]:
    """The first page of a sheet without the print of an answer book's cover. Answers that start below the
    print stay; a page with fewer of its phrases, or with "Q.1" above the last of them, is left alone."""
    text = "\n".join(page)
    hits = [list(rx.finditer(text)) for rx in _COVER_PRINT]
    if sum(bool(h) for h in hits) < _COVER_PRINT_MIN:
        return page
    last = text.count("\n", 0, max(m.end() for h in hits for m in h))
    if any(_ANSWER_HEADING_RE.match(line) for line in page[:last + 1]):
        return page
    below = page[last + 1:]
    return below[next((i for i, line in enumerate(below) if _FIRST_ANSWER_RE.match(line)), len(below)):]


def clean_answer_sheet(text: str) -> str:
    """Remove printed form fields before both label reading and free-text search."""
    # OCR sometimes puts all handwritten rows of a ruled booklet on one HTML line.
    text = re.sub(r"</tr>\s*(?=<tr\b)", "</tr>\n", text or "", flags=re.I)
    text = _angle_labels(text)
    cleaned = clean_ocr_markdown(text)
    # A printed page counter between two form headers. Keep numeric answers
    # when there is no second header.
    cleaned = re.sub(r"(?im)^(Q\.\s*No\.\n+)\d{1,3}\n+(?=(?:प्र\.\s*क्र\.\s*)?Q\.\s*No\.)", r"\1", cleaned)
    # Truncated empty HTML tables sometimes end in an escaped partial tag.
    if re.search(r"<td\b", text, re.I):
        cleaned = re.sub(r"(?im)[ \t]*&lt;/?(?:td|tr)?[ \t]*$", "", cleaned)
    cleaned = re.sub(r"(?mi)^(\[\[PAGE:\d+\]\]\n+)\d{1,3}\s*\n+(?=Q\.\s*No\.)", r"\1", cleaned)
    # Only a printed sequence of column headings, not "1. No." as an answer.
    cleaned = re.sub(r"(?m)^1\. No\.\n+2\. No\.\n+P\. G\s*→\?\s*$", "", cleaned)
    if "Q. No." in cleaned:
        cleaned = re.sub(r"(?m)^(\[\[PAGE:\d+\]\]\n+)1\. No\.\n+2\. No\.$", r"\1", cleaned)
    lines = cleaned.splitlines()
    out: List[str] = []
    # Only suppress a recognizable cover, never an arbitrary first page.
    starts = [i for i, line in enumerate(lines) if PAGE_MARKER_RE.match(line)]
    if len(starts) >= 2:
        cover = "\n".join(lines[starts[0]+1:starts[1]])
        if (re.search(r"barcode sticker", cover, re.I)
                and re.search(r"question paper set code|main answer book", cover, re.I)
                and not re.search(r"(?im)^\s*(?:q(?:uestion)?|ans)\s*[.)-]?\s*\d", cover)):
            del lines[starts[0]+1:starts[1]]
        else:
            lines[starts[0]+1:starts[1]] = without_cover(lines[starts[0]+1:starts[1]])
    for line in _booklet_rows(lines):
        if _FORM_HEADER.fullmatch(line) or re.fullmatch(r"(?:पृ\.\s*क्र\.|प्र\.\s*(?:सू|सं)\.|又第)", line):
            continue
        if _ANSWER_GUIDE.search(line):
            line = _ANSWER_GUIDE.sub("", line).rstrip()
            if line.isdecimal():
                line += "."
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out))


def _numbered_parent(roots: Sequence[PaperNode], lines: List[str], start: int) -> Optional[PaperNode]:
    """Two consecutive answers after a lost page can identify a missing section.

    Require distinct prompt terms in BOTH answers, in order. Never infer a
    section from just the numbering or a generic term shared across sections.
    """
    first = int(lines[start][:-1])
    if first < 1:
        return None
    rows = [[], []]
    pos = 0
    for line in lines[start+1:start+41]:
        if PAGE_MARKER_RE.match(line):
            break
        if not pos and re.fullmatch(rf"{first+1}[.)]", line):
            pos = 1
        elif _MAIN_RE.match(line) or _SUB_RE.match(line):
            break
        else:
            rows[pos].append(line)
    if not pos:
        return None

    written = [_question_terms(" ".join(r)) for r in rows]
    refs = {r.id: _question_terms(_node_ref_text(r)) for r in roots}
    matches = []
    for root in roots:
        if root.numbering != "numeric" or len(root.children) <= first:
            continue
        other = set().union(*(v for k, v in refs.items() if k != root.id))
        a, b = (_question_terms(_node_ref_text(c)) for c in root.children[first-1:first+1])
        left, right = (written[0] & a) - b - other, (written[1] & b) - a - other
        if left and right and len(left | right) >= 3:
            matches.append(root)
    return matches[0] if len(matches) == 1 else None


def _restore_section_starts(roots: Sequence[PaperNode], lines: List[str]) -> Dict[int, str]:
    """Restore a missing parent only when the paper identifies a unique group.

    Require consecutive printed labels and distinctive terms from the corresponding
    questions. Never consult the answer key or replace a valid question number.
    """
    starts: Dict[int, str] = {}
    numbers = {root.ordinal for root in roots}
    candidates = []
    previous_empty = False
    has_page = False
    seen_text = False
    for i, line in enumerate(lines):
        if PAGE_MARKER_RE.match(line):
            previous_empty = has_page and not seen_text
            has_page, seen_text = True, False
            continue
        if not line:
            continue
        # A bare, out-of-range number followed by a second part number ("9.) 1)").
        head = re.fullmatch(r"(?:Q[.)]?\s*)?(\d{1,3})[.)]{1,2}\s+\(?(\d{1,2})[.)]{1,2}", line, re.I)
        if head and int(head[1]) not in numbers:
            candidates.append((i, head[2]))
        elif previous_empty and not seen_text:
            if re.match(r"^\(?[a-z][.)]", line, re.I):
                candidates.append((i, None))
            elif re.fullmatch(r"\d{1,2}[.)]", line):
                parent = _numbered_parent(roots, lines, i)
                if parent:
                    starts[i] = parent.id
                    lines[i] = f"Q.{parent.ordinal} ({line[:-1]})"
                    seen_text = True
                    continue
                # A bare item number after a lost page can also be a main
                # question. Only restore its parent for a unique, strong
                # match that the main question itself does not support.
                words = set()
                for row in lines[i+1:i+9]:
                    if PAGE_MARKER_RE.match(row) or _MAIN_RE.match(row) or _SUB_RE.match(row):
                        break
                    words.update(_words(row))
                token = line[:-1]
                main = next((r for r in roots if r.ordinal == int(token)), None)
                if len(words) >= 3:
                    options = [(root, group) for root in roots for group in root.children
                               if group.numbering == "numeric" and any(
                                   leaf.is_leaf and leaf.token == token
                                   and len(words & _words(leaf.text)) >= 3 for leaf in group.children)]
                    if len(options) == 1:
                        root, group = options[0]
                        # A root includes its descendants in _node_ref_text.
                        # The matching child cannot count against itself.
                        if main is root or not main or not (words & _words(_node_ref_text(main))):
                            starts[i] = root.id
                            lines[i] = f"Q.{root.ordinal} ({group.token}) {line}"
        seen_text = True
    if not candidates:
        return starts

    owners: Dict[str, set] = {}
    for leaf in leaves(roots):
        for word in _words(_node_ref_text(leaf)):
            if len(word) >= 4:
                owners.setdefault(word, set()).add(leaf.id)
    for i, part in candidates:
        # Do not borrow evidence from a later question or a different page.
        labels = []
        for line in lines[i + int(part is not None):i + 32]:
            if PAGE_MARKER_RE.match(line) or _MAIN_RE.match(line):
                break
            m = _SUB_RE.match(line)
            if m:
                token = (m["p"] or m["b"]).lower()
                if len(token) == 1 and token.isalpha() and not _is_roman(token):
                    labels.append((token, _words(line[m.end():])))
        if len(labels) < 2:
            continue
        matches = []
        for root in roots:
            for group in root.children:
                if not group.children or (part and group.token != part):
                    continue
                hits = set()
                last = None
                for tok, words in labels:
                    child = _child_for_token(group, tok, strict=True)
                    if not child or (last is not None and child.ordinal != last + 1):
                        break
                    hits.update(w for w in words if child.id in owners.get(w, ())
                                and all(owner.startswith(group.id + ".") for owner in owners[w]))
                    last = child.ordinal
                else:
                    if len(hits) >= (1 if part else 2):
                        matches.append((root, group))
        if len(matches) == 1:
            root, group = matches[0]
            starts[i] = root.id
            lines[i] = f"Q.{root.ordinal} ({group.token})" + ("" if part else " " + lines[i])
    return starts


def _named_part_lines(roots: Sequence[PaperNode], lines: List[str]) -> Dict[int, PaperNode]:
    """A run of headings naming the paper's items, written out of order.

    Require at least three distinct, unique sibling names as headings. A name
    merely mentioned in a sentence is not a label. Do not use the teacher key.
    """
    groups = {}
    for root in roots:
        for group in walk_side(root):
            if len(group.children) < 3 or not all(n.is_leaf for n in group.children):
                continue
            names = {}
            stems = set()
            for child in group.children:
                m = re.fullmatch(r"(.*?)([^\W\d_]{4,})[.:]?", child.text.strip())
                if not m:
                    break
                stems.add(m[1].strip().casefold())
                names[m[2].casefold()] = child
            if len(stems) == 1 and len(names) == len(group.children):
                groups[group.id] = names
    if not groups:
        return {}
    hits = {}
    for i, line in enumerate(lines):
        m = re.fullmatch(r"(?:\(?([a-z])\)?\s+)?[•*−-]?\s*([^\W\d_]{4,})[.:]?(?:\s*→\s*.+)?", line)
        if not m:
            continue
        word = m[2].casefold()
        matches = [(gid, names[word]) for gid, names in groups.items()
                   if word in names and (not m[1] or m[1] == names[word].token)]
        if len(matches) == 1:
            gid, child = matches[0]
            hits.setdefault(gid, {})[i] = child
    out = {}
    for parts in hits.values():
        if (len(parts) >= 3 and len({n.id for n in parts.values()}) == len(parts)
                and sum(bool(PAGE_MARKER_RE.match(s)) for s in lines[min(parts):max(parts)]) <= 1):
            out.update(parts)
    return out


def _question_terms(text: str) -> set:
    """Conservative prompt comparison, without looking at the key."""
    return {w[:-3] if w.endswith("ying") and len(w) >= 7 else
            w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) >= 5 else w
            for w in _words(text) if len(w) >= 4}


def _recover_repeated_part(first: AnswerSegment, second: AnswerSegment,
                           parent: PaperNode) -> Optional[List[AnswerSegment]]:
    """A duplicated letter can conceal a third response on the same page.

    Only separate three written parts when each passage identifies a distinct
    sibling by at least two distinct words. Ambiguous overlaps leave the
    original segments untouched.
    """
    if (len(parent.children) != 3 or parent.attempt_any or parent.numbering != "alpha"
            or first.page != second.page or not first.text or not second.text
            or not all(c.is_leaf and c.type in _CONTENT_CHECKED_TYPES | {"very_short_answer"}
                       for c in parent.children)):
        return None
    children = parent.children
    if first.node_id != children[0].id or second.node_id != children[1].id:
        return None
    duplicate = list(re.finditer(r"(?m)^" + re.escape(children[1].token) + r"[ \t]+(?=\w)", second.text))
    if len(duplicate) != 1 or not duplicate[0].start():
        return None
    split = duplicate[0]
    passages = [first.text, second.text[:split.start()].strip(), second.text[split.end():].strip()]
    refs = [_question_terms(c.text) for c in children]
    unique = [ref - set().union(*(r for j, r in enumerate(refs) if j != i)) for i, ref in enumerate(refs)]
    targets = []
    for passage in passages:
        words = _question_terms(passage)
        hits = [c.id for c, terms in zip(children, unique) if len(words & terms) >= 2]
        if len(hits) != 1 or len(words) < 3:
            return None
        targets.append(hits[0])
    if len(set(targets)) != 3 or targets[-1] != second.node_id:
        return None
    line = second.start_line + second.text[:split.start()].count("\n")
    return [replace(src, text=text, node_id=dest, how="content", recovered_heading=True,
                    moved_from=src.node_id if dest != src.node_id else None,
                    start_line=line if i == 2 else src.start_line,
                    end_line=line-1 if i == 1 else src.end_line)
            for i, (src, text, dest) in enumerate(zip((first, second, second), passages, targets))]


def _separate_mixed_answers(roots: Sequence[PaperNode], segments: List[AnswerSegment]) -> None:
    """Resolve only boundaries supported by both the paper and sheet layout."""
    index = node_index(roots)
    answered = {seg.node_id for seg in segments if seg.text}
    for i in reversed(range(len(segments))):
        seg = segments[i]
        node = index.get(seg.node_id or "")
        if not node or not seg.text or not seg.explicit:
            continue
        # A definition followed by a separately numbered list of examples.
        # Do not distribute the same writing across every later part.
        if (len(node.children) >= 2 and not node.attempt_any
                and all(c.is_leaf and c.type not in OBJECTIVE_TYPES and c.id not in answered
                        for c in node.children)):
            a, b = node.children[:2]
            split = re.search(r"(?m)^①\s+\S", seg.text)
            if (split and "②" in seg.text[split.start():]
                    and re.search(r"\bdefine\b", a.text, re.I)
                    and re.search(r"\b(?:list|names?|examples?)\b", b.text, re.I)
                    and len(_question_terms(a.text) & _question_terms(seg.text[:split.start()])) >= 2):
                line = seg.start_line + seg.text[:split.start()].count("\n")
                segments[i:i+1] = [
                    replace(seg, node_id=a.id, text=seg.text[:split.start()].strip(),
                            end_line=line-1, recovered_heading=True),
                    replace(seg, node_id=b.id, text=seg.text[split.start():],
                            start_line=line, recovered_heading=True)]
                answered.update((a.id, b.id))
        if not node.parent:
            continue
        siblings = node.parent.children
        # An impossible number followed by a fresh answer guide can hide the
        # next sibling. Both halves must independently identify their prompts.
        if (node.parent.numbering == "numeric" and node.ordinal < len(siblings)
                and node.type in _CONTENT_CHECKED_TYPES and "\n" in seg.text):
            target = siblings[node.ordinal]
            m = re.search(r"(?m)^(\d{1,2})\)\n+→\s", seg.text)
            if (m and int(m[1]) > len(siblings) and target.type in _CONTENT_CHECKED_TYPES
                    and target.id not in answered):
                left, right = seg.text[:m.start()].strip(), seg.text[m.end():].strip()
                others = set().union(*(_question_terms(c.text) for c in siblings
                                       if c is not node and c is not target))
                a, b = _question_terms(node.text) - others, _question_terms(target.text) - others
                first_terms, second_terms = _question_terms(left), _question_terms(right)
                if (len((a - b) & first_terms) >= 2 + len((b - a) & first_terms)
                        and len((b - a) & second_terms) >= 3 + len((a - b) & second_terms)):
                    line = seg.start_line + seg.text[:m.start()].count("\n")
                    segments[i:i+1] = [replace(seg, text=left, end_line=line-1),
                                       replace(seg, text=right, start_line=line, node_id=target.id,
                                               moved_from=node.id, how="content", recovered_heading=True)]
                    answered.add(target.id)
                    continue
        if not i:
            continue
        prev = segments[i-1]
        if len(siblings) == 3 and siblings[-1].id not in answered:
            parts = _recover_repeated_part(prev, seg, node.parent)
            if parts:
                segments[i-1:i+1] = parts
                answered.add(siblings[-1].id)
                continue
        # Two consecutive identical labels on different pages. Keep the
        # original text answer. A separate flowchart has a destination only
        # when exactly one sibling explicitly requests a chart.
        if (node.is_leaf and prev.node_id == node.id and prev.page != seg.page
                and node.type in _CONTENT_CHECKED_TYPES
                and re.search(r"(?m)^(?:graph|flowchart)\s+(?:TD|TB|LR|RL|BT)\b", seg.text)
                and "-->" in seg.text):
            refs = _question_terms(node.text)
            charts = [c for c in siblings if c.type == "diagram" and re.search(r"\b(?:flow)?chart\b", c.text, re.I)]
            if (len(charts) == 1 and charts[0].id not in answered
                    and len(refs & _question_terms(prev.text)) >= 2 and not refs & _question_terms(seg.text)):
                seg.moved_from, seg.node_id, seg.how = node.id, charts[0].id, "content"
                seg.recovered_heading = True
                answered.add(seg.node_id)


def segment_answers(roots: Sequence[PaperNode], text: str, correct_labels: bool = True,
                    weights: Optional[Dict[str, float]] = None,
                    label_conflicts: Optional[Dict[str, str]] = None) -> List[AnswerSegment]:
    """Split OCR text into answer segments, each labelled with the node it answers.

    Text before any recognised label, or after a number this paper has no question for,
    is kept as an unlabelled segment (node_id None) for the content-based mapper. Text written
    under a question number without its part labels goes to the part it answers, and with
    `correct_labels` a part label the question paper clearly contradicts is corrected
    (_place_container_text, _correct_labels_by_content). With `correct_labels`, a whole answer
    numbered as another question than the one it answers is first moved to that question, and an
    earlier copy of an answer written again further down is dropped (_renumber_by_content)."""
    lines = clean_answer_sheet(text).split("\n")
    blocked = _expand_compact_labels(roots, lines, label_conflicts if label_conflicts is not None else {})
    restored = _restore_section_starts(roots, lines) if correct_labels else {}
    weights = weights if weights is not None else paper_weights(roots)
    named = _named_part_lines(roots, lines) if correct_labels else {}
    segments, heads = _read_sheet(roots, lines, weights, named=named, blocked=blocked)
    if correct_labels:
        moves, dropped = _renumber_by_content(roots, lines, heads, weights)
        if moves or dropped:
            segments, _ = _read_sheet(roots, lines, weights, {line: m[0] for line, m in moves.items()},
                                      dropped, named, blocked)
            for seg in segments:
                for line, (_target, written, end) in moves.items():
                    if line <= seg.start_line < end:
                        seg.renumbered_from = f"Q.{written}"
        segments = _split_at_unlabelled_questions(roots, segments, weights)
        _separate_mixed_answers(roots, segments)
    _place_container_text(roots, segments, weights)
    if correct_labels:
        _correct_labels_by_content(roots, segments, weights)
    for start, root_id in restored.items():
        end = next((line for line, _, hard in heads if hard and line > start), len(lines))
        for seg in segments:
            if start <= seg.start_line < end and (seg.node_id or "").startswith(root_id + "."):
                seg.recovered_heading = True
    for seg in segments:
        if seg.start_line in named:
            seg.recovered_heading = True
    return segments


def _read_sheet(roots: Sequence[PaperNode], lines: Sequence[str], weights: Dict[str, float],
                renumber: Optional[Dict[int, int]] = None, dropped: Optional[set] = None,
                named: Optional[Dict[int, PaperNode]] = None, blocked: Optional[set] = None
                ) -> Tuple[List[AnswerSegment], List[Tuple[int, int, bool]]]:
    """One reading of the sheet's lines, top to bottom (segment_answers): the answer segments, and
    the lines that start with a question number of the paper — (line, number, read as a label).
    `renumber`: {line: the question that line's number really is}; `dropped`: lines not read."""
    renumber = renumber or {}
    dropped = dropped or set()
    reader = _Reader(roots, weights)
    heads: List[Tuple[int, int, bool]] = []
    segments: List[AnswerSegment] = []
    cur: Optional[PaperNode] = None
    buf: List[str] = []
    start = 0
    page = 1
    seg_page = 1
    explicit = False
    seg_from_side = False   # the current segment was started by a side label ("(b)", "विकल्प (ii)")
    list_point = 0
    roman_offset = 0

    def flush(end: int) -> None:
        nonlocal buf
        body = "\n".join(buf).strip()
        if not re.search(r"[^\W_]", body):
            body = ""   # what a label left behind ("33. (A)." → "."): no answer
        if body or (cur is not None and explicit):
            segments.append(AnswerSegment(cur.id if cur is not None else None, body, start, max(end, start), seg_page, explicit))
        buf = []

    for i, line in enumerate(lines):
        stripped = line.strip()
        pm = PAGE_MARKER_RE.match(stripped)
        if pm:
            page = int(pm.group(1))
            continue
        if i in dropped:
            continue
        if blocked and i in blocked:
            flush(i-1)
            cur = reader.node = reader.side = None
            start, seg_page, explicit, buf = i, page, False, [stripped]
            continue
        if not stripped:
            if buf:
                buf.append("")
            continue
        if re.fullmatch(r"Q\s*→\s*\?", stripped):
            # A new, unreadable label. Keep the writing for retrieval, rather
            # than appending it to the last answer on the previous page.
            flush(i - 1)
            cur, explicit, reader.node = None, False, reader.side
            continue
        if _SECTION_RE.match(stripped) and len(stripped) < 60:
            continue   # "खंड - ख (व्यावहारिक व्याकरण)" was marked as the answer to 2 (v)
        # Read with Arabic labels / ordinals in the Latin form the reader knows; the answer text
        # kept is the student's own.
        parsed = _arabic_line_for_parsing(stripped)
        peek = next((l.strip() for l in lines[i + 1:i + 4] if l.strip() and not PAGE_MARKER_RE.match(l.strip())), "")
        # The OCR adds a Markdown number before an already numbered point.
        # Keep the student's circled point inside the current written answer.
        circled = re.match(r"^(\d{1,2})\.\s+([①-⑳])\s+", parsed)
        if (circled and cur and cur.is_leaf and cur.type not in OBJECTIVE_TYPES
                and circled[1] == unicodedata.normalize("NFKC", circled[2])
                and ((circled[1] == "1" and re.match(r"^2\.\s+②\s", peek))
                     or (list_point and int(circled[1]) == list_point+1))
                and any(t.strip() for t in buf)):
            list_point = int(circled[1])
            buf.append(stripped)
            continue
        # "1. 1) i) ..." starts a numbered part containing a roman list.
        # Keep the student's own label and ignore the Markdown counter.
        if (cur and not cur.is_leaf and cur.numbering == "numeric"
                and re.match(r"^1\.\s+1\)\s+i[.)]\s", parsed, re.I)
                and re.match(r"^2\.\s+ii[.)]\s", peek, re.I)):
            parsed = parsed.split(maxsplit=1)[1]
            stripped = stripped.split(maxsplit=1)[1]
            list_point, roman_offset = 1, 0
        # OCR sometimes adds Markdown numbers to the student's roman list.
        # Confirm a run (1. i), 2. ii), ...) before ignoring a numeric label.
        point = re.match(r"^(\d{1,2})\.\s+([ivx]+)[.)]{1,2}\s+", parsed, re.I)
        if point and cur and cur.is_leaf and point[2].lower() in ROMAN_INDEX:
            # A Markdown list can restart at 1 after the first handwritten
            # point on the part's own line ("2) i)...", "1. ii)...").
            if point[1] == "1":
                roman_offset = int(bool(buf and re.match(r"^i[.)]\s", buf[0], re.I)
                                        and re.match(r"^2\.\s+iii[.)]", peek, re.I)))
            if (int(point[1]) + roman_offset == ROMAN_INDEX[point[2].lower()] + 1
                    and ((point[1] == "1" and (roman_offset or re.match(r"^2\.\s+ii[.)]", peek, re.I)))
                         or (list_point and int(point[1]) == list_point + 1))):
                list_point = int(point[1])
                buf.append(stripped)
                continue
        if not (cur and not cur.is_leaf and list_point == 1 and re.match(r"^1\)\s+i[.)]\s", parsed, re.I)):
            list_point = roman_offset = 0
        if named and i in named:
            node, rest, saw_or = named[i], stripped, False
            reader.enter(node.ancestors()[0].ordinal)
            reader.head = None
        else:
            node, rest, saw_or = _parse_reference(parsed, reader, _arabic_line_for_parsing(peek), renumber.get(i))
        if reader.head is not None:
            heads.append((i, reader.head[0], reader.head[1]))
        # The same tail in the student's own writing (labels keep their length, so it lines up).
        shown_rest = stripped[len(stripped) - len(rest):] if len(parsed) == len(stripped) and rest else rest
        if saw_or and node is None:
            if reader.switch_to_or():
                flush(i - 1)
                cur, start, seg_page, explicit = reader.side, i, page, True
            continue
        if node is not None:
            # An option letter right after an objective part that has no answer yet is that
            # part's answer ("5 (a)" then "(b) Ribosome" for an MCQ), not the next part.
            if (cur is not None and cur.is_leaf and cur.type in ("mcq", "assertion_reason")
                    and not "\n".join(buf).strip() and not _MAIN_RE.match(parsed) and _is_option_line(cur, parsed)):
                buf.append(stripped)
                reader.node = cur
                continue
            # "प्रश्न 12. विज्ञापन / बधाई संदेश" then "विकल्प (i): …": the short line after the question
            # number, right before a side label, is the question's heading (it names both
            # alternatives), not the first alternative's answer.
            if (reader.side_label and not seg_from_side and cur is not None
                    and node.ordinal == cur.ordinal and node.depth == cur.depth == 0):
                heading = [b for b in buf if b.strip()]
                if len(heading) == 1 and len(heading[0].split()) <= 8:
                    buf = []
            flush(i - 1)
            pieces = _split_inline(node, rest, shown_rest)
            for k, (piece_node, piece_text) in enumerate(pieces):
                if k < len(pieces) - 1:
                    segments.append(AnswerSegment(piece_node.id, piece_text, i, i, page, True))
                else:
                    cur, buf, start, seg_page, explicit = piece_node, ([piece_text] if piece_text else []), i, page, True
                    seg_from_side = reader.side_label
                    reader.node = piece_node
            continue
        if not buf and cur is None:
            start, seg_page, explicit = i, page, False
        buf.append(stripped)
    flush(len(lines) - 1)
    return segments, heads


# ═══════════════════════════════════════════════════════════════════════════════
#  Whole answers under another question's number
# ═══════════════════════════════════════════════════════════════════════════════
#
# Students number answers from another layout of the paper (another set, a sample paper), skip a
# number, or answer out of order. Chemistry Mid Term, Dec 2026: from Section B on, every answer was
# numbered 2–6 lower than the paper (17 → Q19 OR, 18 → Q20, … 33 → Q38), each was marked against the
# question it was NOT answering, and the questions it answered were shown as unanswered.
#
# An answer is moved only on clear evidence from the question paper (never the model answer): much
# more of another question is in it than of the one it is numbered as, that question has no answer
# of its own, and no other free question fits about as well. Weaker evidence is enough when the
# answer is moved by the same amount as the answer next to it (a numbering shifted by k). A moved
# answer keeps its part labels, now read under the question it answers, and is flagged for the
# teacher (AnswerSegment.renumbered_from).

_RENUMBER_MIN_TOKENS = 6     # fewer words than this say too little about which question it answers
_RENUMBER_MIN = 0.35         # share of the other question found in the answer
_RENUMBER_MARGIN = 0.2       # … more than of the question it is numbered as
_RENUMBER_GAP = 0.08         # … and more than of any other question it could go to
_RENUMBER_OWN_MAX = 0.3      # an answer that fits its own number this well stays
_SHIFT_MIN = 0.2             # with the same shift as its neighbour on the sheet
_SHIFT_MARGIN = 0.1
_SHIFT_SLACK = 0.05          # … the shifted question may be this much below the best one
_LEAF_FULL_MASS = 30.0       # word weight from which a part's own words say as much as a whole question's
_DUPLICATE_MIN_TOKENS = 12
_DUPLICATE_SHARE = 0.9


@dataclass
class _Unit:
    """One answer the student began with a question number: lines start … end - 1."""
    start: int
    end: int
    number: int                  # the number written
    soft: bool = False           # a number the first reading took as a list item of the answer before
    objective: bool = False      # reads as an answer to the objective question it is numbered as
    text: str = ""
    tokens: List[str] = field(default_factory=list)
    own: float = 0.0
    cands: List[Tuple[float, int]] = field(default_factory=list)
    target: Optional[int] = None


def _unit_text(lines: Sequence[str], start: int, end: int) -> str:
    """The answer on lines start … end - 1, without the question number on its first line."""
    out: List[str] = []
    for j in range(start, end):
        line = lines[j].strip()
        if j == start:
            m = _MAIN_RE.match(line)
            if m:
                line = _NUMBER_SEP_RE.sub("", line[m.end():], count=1)
        if not line or PAGE_MARKER_RE.match(line) or (_SECTION_RE.match(line) and len(line) < 60):
            continue
        out.append(line)
    return "\n".join(out).strip()


def _sides(root: PaperNode) -> List[PaperNode]:
    return [root] + ([root.alternative] if root.alternative is not None else [])


class _Fit:
    """How much of each question is found in a piece of writing (content_similarity): the better of
    its two alternatives, as a whole or one part at a time — a part's own words count fully only
    when they say enough (a five-word part matches any answer about its topic)."""

    def __init__(self, roots: Sequence[PaperNode], weights: Dict[str, float]):
        self.weights = weights
        default = max(weights.values()) if weights else 1.0
        self.refs: Dict[int, List[Tuple[str, float]]] = {}
        for root in roots:
            refs: List[Tuple[str, float]] = []
            for side in _sides(root):
                refs.append((_node_ref_text(side), 1.0))
                for leaf in walk_side(side):
                    if leaf.is_leaf and leaf is not side:
                        ref = _node_ref_text(leaf)
                        mass = sum(weights.get(t, default) for t in set(content_tokens(ref)))
                        refs.append((ref, min(1.0, mass / _LEAF_FULL_MASS)))
            self.refs[root.ordinal] = refs

    def __call__(self, number: int, text: str) -> float:
        return max((content_similarity(ref, text, self.weights) * k for ref, k in self.refs.get(number, [])), default=0.0)


def _token_share(a: Sequence[str], b: Sequence[str]) -> float:
    """Share of the words of `a` found in `b` as copied runs (three words or more in the same order):
    a passage written twice, not two answers that use the same words here and there."""
    if not a or not b:
        return 0.0
    blocks = difflib.SequenceMatcher(None, list(a), list(b), autojunk=False).get_matching_blocks()
    return sum(bl.size for bl in blocks if bl.size >= 3) / len(a)


def _reads_as_objective(root: PaperNode, text: str) -> bool:
    """`text` is an answer of the kind objective question `root` asks: an option it picks, true /
    false, match pairs (a written explanation may follow)."""
    if not root.is_leaf or root.type not in OBJECTIVE_TYPES:
        return False
    if root.type in ("mcq", "assertion_reason"):
        return read_option_choice(root, text) is not None
    if root.type == "true_false":
        return read_true_false(text) is not None
    if root.type == "match":
        return bool(read_match_pairs(root, text))
    return len(content_tokens(text)) < _DUPLICATE_MIN_TOKENS   # a filled-in blank is short


def _renumber_by_content(roots: Sequence[PaperNode], lines: Sequence[str], heads: Sequence[Tuple[int, int, bool]],
                         weights: Dict[str, float]) -> Tuple[Dict[int, Tuple[int, int, int]], set]:
    """Which whole answers go to another question than the number written on them says, and which
    earlier copies of an answer are not read (see the comment above). Returns ({first line: (question
    it answers, number written, end line)}, lines dropped)."""
    by_number = {r.ordinal: r for r in roots}
    hard = [(line, number) for line, number, is_label in heads if is_label]
    if not hard:
        return {}, set()
    soft = [(line, number) for line, number, is_label in heads if not is_label]
    fit = _Fit(roots, weights)

    def best_of(text: str, exclude: int = 0) -> Tuple[float, int]:
        return max(((fit(r.ordinal, text), r.ordinal) for r in roots if r.ordinal != exclude), default=(0.0, 0))

    # Units: from each question label to the next. A number the first reading took for a list item
    # ("25.) ii) …" written after 26) starts a unit of its own when what follows it answers another
    # question than what comes before it — never inside a numbered list ("1. … 2. …").
    units: List[_Unit] = []
    for k, (line, number) in enumerate(hard):
        end = hard[k + 1][0] if k + 1 < len(hard) else len(lines)
        inner_numbers = {n for l, n in soft if line < l < end}
        cut = line
        pieces: List[Tuple[int, int, bool]] = []    # (start line, number, soft)
        for s_line, s_number in [(l, n) for l, n in soft if line < l < end]:
            if s_number == number or s_number - 1 in inner_numbers or s_number + 1 in inner_numbers:
                continue
            nxt = next((l for l, n in soft if l > s_line and l < end), end)
            before, after = _unit_text(lines, cut, s_line), _unit_text(lines, s_line, nxt)
            if len(content_tokens(after)) < _RENUMBER_MIN_TOKENS:
                continue
            b_score, b_q = best_of(before)
            a_score, a_q = best_of(after)
            if a_q != b_q and a_score >= _SHIFT_MIN and a_score - fit(b_q, after) >= _SHIFT_MARGIN:
                pieces.append((s_line, s_number, True))
                cut = s_line
        starts = [(line, number, False)] + pieces
        for j, (s_line, s_number, is_soft) in enumerate(starts):
            s_end = starts[j + 1][0] if j + 1 < len(starts) else end
            units.append(_Unit(s_line, s_end, s_number, soft=is_soft))
    for u in units:
        u.text = _unit_text(lines, u.start, u.end)
        u.tokens = content_tokens(u.text)

    # An answer written again further down (a crossed-out draft, then the fair copy; Chemistry Mid
    # Term page 8): the earlier copy is not read, so it is neither marked twice nor taken as the
    # answer to another question.
    dropped: set = set()
    gone: set = set()
    for i, u in enumerate(units):
        if len(u.tokens) < _DUPLICATE_MIN_TOKENS:
            continue
        if any(_token_share(u.tokens, v.tokens) >= _DUPLICATE_SHARE for v in units[i + 1:]):
            gone.add(i)
            dropped.update(range(u.start, u.end))

    holders: Dict[int, set] = {}
    for i, u in enumerate(units):
        if i not in gone and not u.soft and u.text:
            holders.setdefault(u.number, set()).add(i)
    pending: set = set()
    for i, u in enumerate(units):
        if i in gone or len(u.tokens) < _RENUMBER_MIN_TOKENS:
            continue
        # "Answer: (A) For a bright fringe …" under an MCQ reads as that MCQ's answer: it moves only on
        # clear evidence ("17.) (B) i) Scandium and titanium …": the "(B)" was the OR side of Q19).
        u.objective = _reads_as_objective(by_number[u.number], u.text)
        u.own = fit(u.number, u.text)
        u.cands = sorted(((fit(r.ordinal, u.text), r.ordinal) for r in roots
                          if r.ordinal != u.number and not (r.is_leaf and r.type in OBJECTIVE_TYPES)), reverse=True)
        if u.own < _RENUMBER_OWN_MAX and u.cands and u.cands[0][0] >= _SHIFT_MIN:
            pending.add(i)

    comparable = [i for i, u in enumerate(units) if i not in gone and len(u.tokens) >= _RENUMBER_MIN_TOKENS]

    def shifted(i: int, q: int) -> bool:
        """The nearest comparable answer before or after this one was moved by the same amount."""
        k = q - units[i].number
        pos = comparable.index(i)
        for j in (pos - 1, pos + 1):
            if 0 <= j < len(comparable):
                v = units[comparable[j]]
                if v.target is not None and v.target - v.number == k:
                    return True
        return False

    def state(q: int, i: int, final: bool) -> str:
        others = holders.get(q, set()) - {i}
        if not others:
            return "free"
        return "wait" if not final and others & pending else "held"

    def decide(i: int, final: bool) -> Optional[object]:
        u = units[i]
        free: List[Tuple[float, int]] = []
        for score, q in u.cands:
            if score < _SHIFT_MIN:
                break
            st = state(q, i, final)
            if st == "wait":
                return "wait"
            if st == "free":
                free.append((score, q))
        if not free:
            return None
        top, top_q = free[0]
        second = free[1][0] if len(free) > 1 else 0.0
        if top >= _RENUMBER_MIN and top - u.own >= _RENUMBER_MARGIN and top >= 2 * u.own and top - second >= _RENUMBER_GAP:
            return top_q
        if u.objective:
            return None
        for score, q in free:
            if top - score > _SHIFT_SLACK:
                break
            if shifted(i, q) and score - u.own >= _SHIFT_MARGIN and score >= 1.5 * u.own:
                return q
        return None

    def move(i: int, q: int) -> None:
        u = units[i]
        u.target = q
        pending.discard(i)
        holders.get(u.number, set()).discard(i)
        holders.setdefault(q, set()).add(i)

    for final in (False, True):
        changed = True
        while changed:
            changed = False
            for i in sorted(pending, key=lambda j: -(units[j].cands[0][0] - units[j].own)):
                if i not in pending:
                    continue
                q = decide(i, final)
                if isinstance(q, int):
                    move(i, q)
                    changed = True
    moves = {u.start: (u.target, u.number, u.end) for u in units if u.target is not None}
    return moves, dropped


# Parts whose answers are compared with the question by their words. Very short answers (one word,
# a sentence changed as told) and objective ones say too little, or repeat their question.
_CONTENT_CHECKED_TYPES = {"short_answer", "long_answer", "subjective", "numerical"}


def _root_number(node_id: Optional[str]) -> Optional[int]:
    m = re.match(r"Q\.(\d+)", node_id or "")
    return int(m.group(1)) if m else None


def _line_evidence(ref_text: str, line: str, weights: Optional[Dict[str, float]]) -> float:
    """How strongly one line of an answer reads like a question: its words, or the share of its
    formulas printed in the question."""
    return max(content_similarity(ref_text, line, weights), formula_containment(ref_text, line))


def _split_at_unlabelled_questions(roots: Sequence[PaperNode], segments: List[AnswerSegment],
                                   weights: Optional[Dict[str, float]]) -> List[AnswerSegment]:
    """An answer whose number the OCR lost ("27." read as "Ex.", "35.)" as "35.7") runs on inside
    the answer before it. A question with no answer at all, numbered between that answer's
    question and the next answer's, is looked for in it: where the lines start to match what the
    question paper says for the missing question (and no longer the one they are under), the
    answer is split and the rest goes to the missing question. Returns the new segment list."""
    index = node_index(roots)
    by_number = {r.ordinal: r for r in roots}

    def has_text(root: PaperNode) -> bool:
        return any(s.node_id and s.text.strip() and (s.node_id == root.id or s.node_id.startswith(root.id + "."))
                   for s in segments)

    out: List[AnswerSegment] = []
    for k, seg in enumerate(segments):
        node = index.get(seg.node_id) if seg.node_id else None
        lines = seg.text.split("\n")
        number = _root_number(seg.node_id)
        if node is None or number is None or sum(1 for l in lines if l.strip()) < 4:
            out.append(seg)
            continue
        nxt = next((_root_number(s.node_id) for s in segments[k + 1:] if s.node_id and s.text.strip()), None)
        upper = nxt if nxt is not None and nxt > number else max(by_number) + 1
        gaps = [by_number[n] for n in sorted(by_number) if number < n < upper and not has_text(by_number[n])]
        current, cur_lines = seg, lines
        for gap in gaps:
            gap_ref, own_ref = _node_ref_text(gap), _node_ref_text(index[current.node_id])
            filled = [j for j, l in enumerate(cur_lines) if l.strip()]
            # Per line: how much more it reads like the missing question than the one it is under.
            lean = [_line_evidence(gap_ref, cur_lines[j], weights) - _line_evidence(own_ref, cur_lines[j], weights)
                    for j in filled]
            suffix = [0.0] * (len(filled) + 1)
            for pos in range(len(filled) - 1, -1, -1):
                suffix[pos] = suffix[pos + 1] + lean[pos]
            best_pos: Optional[int] = None
            best_key: Tuple[float, int, int] = (0.0, 0, 0)
            for pos in range(1, len(filled)):
                j = filled[pos]
                line = cur_lines[j].strip()
                label_like = bool(re.match(r"^[^\w\s]*\w{1,4}[.):•\-]", line))
                # A split starts a paragraph, or a line that begins like a lost label ("Ex.", "35.7 •").
                if cur_lines[j - 1].strip() and not label_like:
                    continue
                # The point after which the lines read most like the missing question; on a tie, a
                # line that looks like a lost label, then the later line.
                key = (round(suffix[pos], 3), int(label_like), pos)
                if suffix[pos] > 0.3 and key > best_key:
                    best_pos, best_key = pos, key
            if best_pos is None:
                continue
            rest = "\n".join(cur_lines[j] for j in filled[best_pos:])
            there = content_similarity(gap_ref, rest, weights)
            if there < 0.25 or there - content_similarity(own_ref, rest, weights) < 0.15:
                continue
            best_j = filled[best_pos]
            head = "\n".join(cur_lines[:best_j]).strip()
            tail = "\n".join(cur_lines[best_j:]).strip()
            if not head or not tail:
                continue
            current.text = head
            out.append(current)
            current = AnswerSegment(gap.id, tail, current.start_line + best_j, seg.end_line, current.page,
                                    explicit=False, how="content")
            cur_lines = tail.split("\n")
        out.append(current)
    return out


def _place_container_text(roots: Sequence[PaperNode], segments: List[AnswerSegment],
                          weights: Optional[Dict[str, float]]) -> None:
    """Text written under a question (or part) number before any of its part labels — "37) The
    conditions give …" then "(ii) …", "iii) A cofactors …" for an "attempt any one" of (a) / (b) —
    belongs to one of its parts: the part the question paper says it answers, or the only part
    not answered yet before the next label. A heading ("अपठित काव्यांश") followed by the first
    part's label stays where it is. Changes `segments` in place."""
    index = node_index(roots)
    answered = {s.node_id for s in segments
                if s.node_id and s.text.strip() and s.node_id in index and index[s.node_id].is_leaf}
    # Rounds: a placement can settle another one ("ii)" written for 31 (i)(B) moves first, then the
    # text under 31 (i) is the answer to the one part of (i) left, (A)).
    for _round in range(3):
        moved = False
        for k, seg in enumerate(segments):
            node = index.get(seg.node_id) if seg.node_id else None
            if node is None or node.is_leaf or not seg.text.strip():
                continue
            candidates = [leaf for leaf in walk_side(node) if leaf.is_leaf and leaf.id not in answered]
            nxt = next((s for s in segments[k + 1:] if s.node_id and s.explicit), None)
            nxt_node = index.get(nxt.node_id) if nxt is not None else None
            inside = nxt_node is not None and nxt_node.id.startswith(node.id + ".")
            before = [leaf for leaf in candidates if not inside or leaf.order < nxt_node.order]
            target = _cousin_it_answers(node, seg.text, before, answered, weights)
            if target is None and not before:
                continue   # a heading: the next label is the first part
            if target is None:
                scored = sorted(((content_similarity(_node_ref_text(leaf), seg.text, weights), leaf) for leaf in before),
                                key=lambda x: -x[0])
                best_score, best = scored[0]
                second = scored[1][0] if len(scored) > 1 else 0.0
                if inside and len(before) == 1:
                    target = before[0]                  # the only part before the next label
                elif best_score >= 0.15 and best_score >= second + 0.05 and (node.attempt_any == 1 or len(before) == 1):
                    target = best                       # "attempt any one": the part the paper says it answers
                elif best_score >= 0.25 and best_score >= second + 0.1:
                    target = best
            if target is not None:
                seg.moved_from, seg.node_id, seg.how = seg.node_id, target.id, "content"
                answered.add(target.id)
                moved = True
        if not moved:
            break


# Moving text under a part label to ANOTHER part of the question takes clear evidence: the paper
# says it answers that part well, and much better than any part the student's label names.
_COUSIN_MIN = 0.5
_COUSIN_MARGIN = 0.25


def _cousin_it_answers(node: PaperNode, text: str, own: Sequence[PaperNode], answered: set,
                       weights: Optional[Dict[str, float]]) -> Optional[PaperNode]:
    """A written-answer part of the same question (same side), outside `node`, with no answer yet,
    that `text` clearly answers instead of `node`'s own parts — "ii) Decreasing frequency …
    the bulb glows brighter" under 31 has parts (i)(A) (i)(B) (ii)(A)…: the student's "ii)" was
    31 (i)(B), not 31 (ii) (Physics Final, Dec 2026)."""
    side_root = node
    while side_root.parent is not None:
        side_root = side_root.parent
    cousins = [leaf for leaf in walk_side(side_root)
               if leaf.is_leaf and leaf.id not in answered and not leaf.id.startswith(node.id + ".")
               and leaf.type in _CONTENT_CHECKED_TYPES]
    if not cousins:
        return None
    own_best = max((content_similarity(_node_ref_text(leaf), text, weights) for leaf in own), default=0.0)
    best_score, best = max(((content_similarity(_node_ref_text(leaf), text, weights), leaf) for leaf in cousins),
                           key=lambda x: x[0])
    if best_score >= _COUSIN_MIN and best_score >= own_best + _COUSIN_MARGIN:
        return best
    return None


def _correct_labels_by_content(roots: Sequence[PaperNode], segments: List[AnswerSegment],
                               weights: Optional[Dict[str, float]]) -> None:
    """A part label the student got wrong — "(i)" written for the answer to (ii), two answers both
    labelled "(i)" — is corrected when the question paper clearly says the answer belongs to another
    part of the same question that has no answer of its own. Only written answers long enough to
    compare (_CONTENT_CHECKED_TYPES, 6+ words). Changes `segments` in place."""
    index = node_index(roots)
    by_leaf: Dict[str, List[AnswerSegment]] = {}
    for s in segments:
        if s.node_id and s.text.strip():
            by_leaf.setdefault(s.node_id, []).append(s)
    for seg in segments:
        node = index.get(seg.node_id) if seg.node_id else None
        if node is None or not node.is_leaf or node.parent is None or node.type not in _CONTENT_CHECKED_TYPES:
            continue
        if len(content_tokens(seg.text)) < 6:
            continue
        siblings = [c for c in node.parent.children if c.is_leaf and c.type in _CONTENT_CHECKED_TYPES and c is not node]
        own = content_similarity(_node_ref_text(node), seg.text, weights)
        best: Optional[PaperNode] = None
        best_score = 0.0
        for sib in siblings:
            if any(o is not seg for o in by_leaf.get(sib.id, [])):
                continue   # that part has its own answer
            score = content_similarity(_node_ref_text(sib), seg.text, weights)
            if score > best_score:
                best, best_score = sib, score
        if best is not None and best_score >= 0.2 and best_score >= own + 0.15:
            by_leaf[node.id] = [o for o in by_leaf.get(node.id, []) if o is not seg]
            by_leaf.setdefault(best.id, []).append(seg)
            seg.moved_from, seg.node_id, seg.how = seg.node_id, best.id, "content"


def texts_by_node(segments: Sequence[AnswerSegment]) -> Dict[str, str]:
    """Joined text per labelled node (an answer continued on the next page is one answer)."""
    out: Dict[str, List[str]] = {}
    for seg in segments:
        if seg.node_id and seg.text.strip():
            out.setdefault(seg.node_id, []).append(seg.text.strip())
    return {k: "\n".join(v) for k, v in out.items()}


# ═══════════════════════════════════════════════════════════════════════════════
#  OR choice: which alternative did the student answer?
# ═══════════════════════════════════════════════════════════════════════════════

def _position(root: PaperNode, node_id: str) -> Optional[List[int]]:
    """Part positions from `root` down to `node_id` on root's own side, e.g. [2, 1] for (b)(i)."""
    def find(n: PaperNode, path: List[int]) -> Optional[List[int]]:
        if n.id == node_id:
            return path
        for c in n.children:
            r = find(c, path + [c.ordinal])
            if r is not None:
                return r
        return None
    return find(root, [])


def _at_position(root: PaperNode, path: List[int]) -> Optional[PaperNode]:
    node = root
    for ordinal in path:
        if ordinal > len(node.children):
            return None
        node = node.children[ordinal - 1]
    return node


def _move_side(segs: List[AnswerSegment], src: PaperNode, dst: PaperNode) -> None:
    """Put answers written under one side of an OR on the other (parts matched by position)."""
    for s in segs:
        path = _position(src, s.node_id)
        target = _at_position(dst, path) if path is not None else None
        if target is not None:
            s.moved_from, s.node_id, s.how = s.node_id, target.id, "content"


def resolve_or_choices(roots: Sequence[PaperNode], segments: List[AnswerSegment],
                       weights: Optional[Dict[str, float]] = None) -> Dict[str, str]:
    """For each question with an OR: the side the student answered ("main", "or" or "both"), or
    "none" when neither side has an answer (the main side is then the one shown, never with "the
    student answered the other alternative").

    The answers are compared with what the question paper says for both alternatives and moved
    to the side they clearly match better (the parts are matched by position, so Q.5.b ↔
    Q.5.or.b): when the student did not write "OR" (or wrote "(i)" for the second alternative,
    as on many Hindi sheets), and — with a wider margin — when the label says OR but the
    content is the main question's."""
    weights = weights if weights is not None else paper_weights(roots)
    choices: Dict[str, str] = {}
    for root in roots:
        alt = root.alternative
        if alt is None:
            continue
        alt_prefix = alt.id
        mine = [s for s in segments if s.node_id and (s.node_id == root.id or s.node_id.startswith(root.id + "."))]
        on_alt = [s for s in mine if s.node_id == alt_prefix or s.node_id.startswith(alt_prefix + ".")]
        on_main = [s for s in mine if s not in on_alt]
        main_text = " ".join(s.text for s in on_main).strip()
        alt_text = " ".join(s.text for s in on_alt).strip()
        if not main_text and not alt_text:
            choices[root.id] = "none"
        elif alt_text and main_text:
            choices[root.id] = "both"
        elif alt_text:
            if _overlap(root, alt_text, weights) > _overlap(alt, alt_text, weights) + 0.15:
                _move_side(on_alt, alt, root)
                choices[root.id] = "main"
            else:
                choices[root.id] = "or"
        elif _overlap(alt, main_text, weights) > _overlap(root, main_text, weights) + 0.05:
            _move_side(on_main, root, alt)
            choices[root.id] = "or"
        else:
            choices[root.id] = "main"
    return choices


# ═══════════════════════════════════════════════════════════════════════════════
#  Uploaded model answer → each leaf's key
# ═══════════════════════════════════════════════════════════════════════════════

def apply_key_text(roots: Sequence[PaperNode], key_text: str, overwrite: bool = False) -> Dict[str, str]:
    """Fills each leaf's answer key from an uploaded (OCR-ed) model answer sheet.

    The key sheet is read with the same label reader as a student's sheet. For objective
    leaves the written choice ("(b)", "True", "1-c 2-a") also becomes the structured key,
    so those are still marked deterministically. Returns {leaf id: key text} for the
    leaves it filled. Leaves that already have a typed key keep it unless `overwrite`."""
    if not key_text or not key_text.strip():
        return {}
    # A teacher's labels are taken as written: model answers need not repeat their question's words.
    found = texts_by_node(segment_answers(roots, key_text, correct_labels=False))
    index = node_index(roots)
    applied: Dict[str, str] = {}
    for node_id, text in found.items():
        node = index.get(node_id)
        if node is None or not node.is_leaf:
            continue
        text = re.sub(r"^\s*(?:expected\s+answer|model\s+answer|answer|ans|उत्तर|الإجابة النموذجية|الاجابة النموذجية"
                      r"|الإجابة|الاجابة|إجابة|اجابة|الجواب|جواب)\s*[:.\-]\s*|^\s*ج\s*:\s*", "", text, flags=re.IGNORECASE).strip()
        if not text or (not node.answer.is_empty() and not overwrite):
            continue
        node.answer.text = text
        node.answer.source = "uploaded"
        if node.type in ("mcq", "assertion_reason"):
            choice = read_option_choice(node, text)
            if choice is not None:
                node.answer.correct_option = choice
        elif node.type == "true_false":
            tf = read_true_false(text)
            if tf is not None:
                node.answer.true_false = tf
        elif node.type == "match":
            pairs = read_match_pairs(node, text)
            if pairs and len(pairs) >= max(1, (len(node.match_left) + 1) // 2):
                key: List[Optional[int]] = [None] * max(len(node.match_left), max(pairs) + 1)
                for row, col in pairs.items():
                    key[row] = col
                node.answer.match_key = key
        applied[node_id] = text
    return applied


# ═══════════════════════════════════════════════════════════════════════════════
#  Deterministic marking of objective questions
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ObjectiveGrade:
    score: float
    max_marks: float
    method: str
    reasoning: str
    feedback: str
    confidence: float = 0.95


def _norm(text: str) -> str:
    text = fold_arabic(unicodedata.normalize("NFKC", text or "")).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _similar(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


_ANSWER_WORD_RE = re.compile(
    r"^\s*(?:ans(?:wer)?|उत्तर|correct\s+option|option"
    r"|الإجابة الصحيحة|الاجابة الصحيحة|الخيار الصحيح|الإجابة|الاجابة|إجابة|اجابة|الجواب|جواب|الخيار|خيار)"
    r"(?=[\s:.\-(]|$)\s*[:.\-]?\s*"   # a whole word: "answering" keeps its letters
    r"|^\s*ج\s*:\s*",                    # "ج:" (جواب); a bare "ج" is option (ج), "جذر" a word
    re.IGNORECASE,
)


def _strip_answer_label(text: str) -> str:
    """The answer without its "Ans:" / "الإجابة:" label, digits in ASCII, Arabic labels in Latin."""
    s = _ANSWER_WORD_RE.sub("", (text or "").translate(INDIC_DIGITS))
    return latinize_labels(s).strip()


def read_option_choice(node: PaperNode, text: str) -> Optional[int]:
    """The option (0-based) a written answer picks: "(b)", "b)", "Option B", "Ans: b",
    "ख", or the option's own text. None when unclear or when several options are picked."""
    # A separator the label left behind (") D" from "1.) D") is not part of the answer, nor the
    # question's own number written again ("1.) C" under question 1).
    s = _strip_answer_label(text)
    if node.depth == 0:
        s = _drop_repeated_number(s, node.ordinal)
    s = re.sub(r"^[\s).:\-–]+(?=\S)", "", s)
    if not s:
        return None
    n_opts = len(node.options) if node.type == "mcq" and node.options else 4
    picked: List[int] = []

    def add(ch: str) -> None:
        idx = ord(ch.lower()) - 97
        if 0 <= idx < n_opts and idx not in picked:
            picked.append(idx)

    # Any letter: add() keeps only this question's options ("(i)" on a four-option question is not
    # one), so an Arabic paper's options after the eighth — (ط) (ي) (ك) → (i) (j) (k) — are read too.
    for m in re.finditer(r"\(\s*([a-zA-Z])\s*\)", s[:80]):
        add(m.group(1))
    # Accept '[B]' and the OCR fragment 'B]' in an option list. A
    # concentration such as 'rate = k[A]' is not a marked option.
    if re.match(r"^(?:[①-⑳]\s*)?\[?[A-Za-z]\s*\](?!\s*[=+/*^<>])", s):
        for m in re.finditer(r"(?:^|[\s,;/①-⑳])\[?([A-Za-z])\s*\]", s[:80]):
            add(m[1])
    for m in re.finditer(r"\boption\s*[:\-]?\s*([a-zA-Z])\b", s[:80], re.IGNORECASE):
        add(m.group(1))
    if not picked:
        lead = re.match(r"^\s*([a-zA-Z])\s*(?:[)\].:]|$)", s)
        if lead and (len(s.strip()) <= 2 or lead.group(0).strip()[-1:] in ")].:"):
            add(lead.group(1))
    if not picked:
        for ch, idx in HINDI_OPTION_LETTERS.items():
            if re.match(rf"^\s*\(?\s*{ch}\s*(?:\)|[.:]|\s|$)", s):
                if idx < n_opts:
                    picked.append(idx)
                break
    if not picked:
        # An Arabic letter on its own ("ب", "ب- الماء"); bracketed ones were turned into Latin above.
        for ch, idx in ARABIC_OPTION_LETTERS.items():
            if re.match(rf"^\s*{ch}ـ?\s*(?:[.:\-–]|\s|$)", s):
                if idx < n_opts:
                    picked.append(idx)
                break
    if len(picked) == 1:
        return picked[0]
    # "(a) is wrong because … Answer: (c)": the student's own statement of the answer settles it.
    explicit = _stated_choice(s, n_opts)
    if len(picked) > 1:
        return explicit
    if explicit is not None:
        return explicit
    # Physics / chemistry: the working first, the option at its end — "… I = 3/(5+10) = 0.2 A (C)."
    trailing = re.search(r"\(\s*([a-zA-Z])\s*\)[\s.,;:!]*$", s)
    if trailing and 0 <= ord(trailing.group(1).lower()) - 97 < n_opts:
        return ord(trailing.group(1).lower()) - 97
    options = node.options if node.type == "mcq" else assertion_reason_options(node)
    if not options:
        return None
    ns = _norm(science_text.plain_science(s))
    normed = [_norm(science_text.plain_science(o)) for o in options]
    contained = [i for i, o in enumerate(normed) if len(o) >= 3 and re.search(rf"(?<!\w){re.escape(o)}(?!\w)", ns)]
    if len(contained) == 1:
        return contained[0]
    scores = [_similar(s, o) for o in options]
    ranked = sorted(range(len(options)), key=lambda i: scores[i], reverse=True)
    if scores[ranked[0]] >= 0.8 and (len(ranked) == 1 or scores[ranked[0]] - scores[ranked[1]] >= 0.15):
        return ranked[0]
    if node.type == "mcq":
        return _option_by_value(options, s)
    return None


# "Answer (D)", "Ans: c", "correct option is (b)", "उत्तर (ग)" is not covered here (Hindi letters above).
_STATED_CHOICE_RE = re.compile(
    r"(?:\bans(?:wer)?s?\b|\bcorrect\s+(?:option|answer|choice)\b)\s*(?:is\b)?\s*[:.\-=]?\s*\(?\s*([a-zA-Z])\s*\)?(?![A-Za-z])",
    re.IGNORECASE,
)


def _stated_choice(s: str, n_opts: int) -> Optional[int]:
    """The option the student states as the answer anywhere in `s`; the last statement when they
    corrected themselves. None when there is none."""
    found = [ord(m.group(1).lower()) - 97 for m in _STATED_CHOICE_RE.finditer(s)]
    found = [i for i in found if 0 <= i < n_opts]
    return found[-1] if found else None


def _option_by_value(options: Sequence[str], answer: str) -> Optional[int]:
    """The one option whose value the answer's final value is: options "0·3 A" "0·6 A" "0·2 A" "0",
    answer "… I = 3/15 = 0.2 A" → (c). Units and prefixes count (2 μF = 2 × 10^-6 F)."""
    values = [science_text.option_value(o) for o in options]
    if sum(v is not None for v in values) < 2:
        return None
    student = science_text.final_quantity(answer)
    if student is None:
        return None
    hits = [i for i, v in enumerate(values) if v is not None and science_text.same_value(student, v)]
    return hits[0] if len(hits) == 1 else None


_TF_EXPLICIT = re.compile(
    r"(?<![\w'])(true|false|t|f|सत्य|असत्य|सही|गलत|ग़लत|मिथ्या|সত্য|অসত্য|মিথ্যা|ভুল"
    r"|صحيحة|صحيحه|صحيح|صح|صواب|خاطئة|خاطئه|خاطئ|خطأ|خطا|غلط)(?![\w'])",
    re.IGNORECASE,
)
_TF_TRUE = {"true", "t", "सत्य", "सही", "সত্য", "صحيحة", "صحيحه", "صحيح", "صح", "صواب"}
# "غير صحيحة" / "ليست صحيحة" (not correct) is False.
_TF_AR_NOT_TRUE = re.compile(r"(?<![\w'])(?:غير|ليس|ليست)\s+(?:صحيحة|صحيحه|صحيح|صح)(?![\w'])")
# A tick or a cross, as Arabic (and many other) students mark True / False.
_TF_MARKS = {"✓": True, "✔": True, "☑": True, "√": True, "✗": False, "✘": False, "☒": False, "×": False}


def true_false_word(node: PaperNode, value: bool) -> str:
    """True / False as the paper says it: "صح" / "خطأ" on an Arabic paper."""
    if node.lang == "ar":
        return "صح" if value else "خطأ"
    return "True" if value else "False"


def read_true_false(text: str) -> Optional[bool]:
    """True / False from an answer ("False, because …", "T", "सत्य"). The first one written
    counts; "correct" / "wrong" count only as the first word of the answer."""
    s = _strip_answer_label(text)
    if not s:
        return None
    mark = re.sub(r"[\s()\[\].:،\-]", "", s)
    if mark in _TF_MARKS:
        return _TF_MARKS[mark]
    if _TF_AR_NOT_TRUE.search(s):
        return False
    m = _TF_EXPLICIT.search(s)
    if m:
        return m.group(1).lower() in _TF_TRUE
    first = re.match(r"^\s*(correct|right|incorrect|wrong)\b", s, re.IGNORECASE)
    if first:
        return first.group(1).lower() in ("correct", "right")
    return None


def _left_index(node: PaperNode, raw: str) -> Optional[int]:
    tok = raw.strip("().").lower()
    n = len(node.match_left)
    if tok.isdigit():
        i = int(tok) - 1
    elif _is_roman(tok):
        i = ROMAN_INDEX[tok]
    else:
        return None
    return i if 0 <= i < n else None


def _right_index(node: PaperNode, raw: str) -> Optional[int]:
    tok = raw.strip("().").lower()
    n = len(node.match_right)
    if tok in _AR_TO_LATIN:
        tok = _AR_TO_LATIN[tok]
    if len(tok) == 1 and tok.isalpha():
        i = ord(tok) - 97
    elif tok.isdigit():
        i = int(tok) - 1
    else:
        return None
    return i if 0 <= i < n else None


def read_match_pairs(node: PaperNode, text: str) -> Dict[int, int]:
    """{left row: right row} from "1-c, 2-a", "(i) → (b)", "1. c", "A-3" or "Lion – Forest"."""
    s = _strip_answer_label(text)
    pairs: Dict[int, int] = {}
    tok = rf"\d{{1,2}}|[ivx]{{1,5}}|[a-hA-H]|{_AR_LETTER}"
    for m in re.finditer(rf"\(?\b({tok})\b\)?\s*(?:[-–—=:→←<>]+|\.)\s*\(?\b({tok})\b\)?(?![a-zA-Z])", s):
        a, b = m.group(1), m.group(2)
        li, ri = _left_index(node, a), _right_index(node, b)
        if li is None or ri is None:
            li2, ri2 = _left_index(node, b), _right_index(node, a)   # written the other way: "c - 1"
            if li2 is not None and ri2 is not None:
                li, ri = li2, ri2
        if li is not None and ri is not None and li not in pairs:
            pairs[li] = ri
    if not node.match_left or len(pairs) >= (len(node.match_left) + 1) // 2:
        return pairs
    for chunk in re.split(r"[\n;,،؛]+", s):   # item text: "Lion – Forest"
        bits = re.split(r"\s*(?:[-–—=:→←<>]+)\s*", chunk.strip(), maxsplit=1)
        if len(bits) != 2 or not bits[0] or not bits[1] or not node.match_right:
            continue
        ls = [_similar(bits[0], x) for x in node.match_left]
        rs = [_similar(bits[1], x) for x in node.match_right]
        li = max(range(len(ls)), key=lambda i: ls[i])
        ri = max(range(len(rs)), key=lambda i: rs[i])
        if ls[li] >= 0.7 and rs[ri] >= 0.7 and li not in pairs:
            pairs[li] = ri
    return pairs


def _blank_count(node: PaperNode) -> int:
    return len(re.findall(r"_{3,}|…{2,}|\.{4,}", node.text or ""))


def _split_items(text: str) -> List[str]:
    s = _strip_answer_label(text)
    parts = re.split(r"\s*(?:[;\n؛]|[,،](?!\d)|\(\s*(?:[ivx]{1,4}|[a-h]|\d)\s*\)|(?<!\w)(?:[ivx]{1,4}|[a-h]|\d)\))\s*", s)
    return [p.strip(" .") for p in parts if p and p.strip(" .")]


def _blank_matches(student: str, expected: str) -> bool:
    alternatives = [a.strip() for a in re.split(r"\s*/\s*|\s+or\s+|\s+अथवा\s+|\s+أو\s+|\s+او\s+", expected) if a.strip()]
    st = _norm(student)
    for alt in alternatives or [expected]:
        a = _norm(alt)
        if not a:
            continue
        if re.search(rf"(?<!\w){re.escape(a)}(?!\w)", st):
            return True
        if len(st.split()) <= max(4, len(a.split()) + 2) and _similar(st, a) >= 0.85:
            return True
    return False


# What rule-marked answers say, in the paper's language (an Arabic paper's students and teachers read Arabic).
_RULE_TEXT = {
    "en": {
        "chose": "Chose {chosen}; the correct option is {right}.",
        "option_ok": "Correct option.",
        "option_wrong": "Incorrect option. The correct answer is {right}.",
        "option_unread": "The option chosen could not be read; your teacher will check it.",
        "tf_reason": "Answered {said}; the statement is {expected}.",
        "tf_ok": "Correct.",
        "tf_wrong": "Incorrect. The statement is {expected}.",
        "match_reason": "{right} of {total} pairs matched correctly.",
        "match_all": "All pairs matched correctly.",
        "match_some": "{right} of {total} pairs are correct.",
        "blank_reason": "The blank is filled with the expected answer.",
        "blank_ok": "Correct.",
        "blanks_reason": "{right} of {total} blanks filled correctly.",
        "blanks_all": "All blanks are correct.",
        "blanks_some": "{right} of {total} blanks are correct.",
    },
    "ar": {
        "chose": "اختار الطالب {chosen}؛ والإجابة الصحيحة {right}.",
        "option_ok": "إجابة صحيحة.",
        "option_wrong": "إجابة غير صحيحة. الإجابة الصحيحة هي {right}.",
        "option_unread": "تعذّرت قراءة الخيار المختار؛ سيراجعه المعلم.",
        "tf_reason": "أجاب الطالب «{said}»؛ والعبارة {expected}.",
        "tf_ok": "إجابة صحيحة.",
        "tf_wrong": "إجابة غير صحيحة. العبارة {expected}.",
        "match_reason": "{right} من {total} أزواج صحيحة.",
        "match_all": "جميع الأزواج صحيحة.",
        "match_some": "{right} من {total} أزواج صحيحة.",
        "blank_reason": "مُلئ الفراغ بالإجابة المطلوبة.",
        "blank_ok": "إجابة صحيحة.",
        "blanks_reason": "{right} من {total} فراغات صحيحة.",
        "blanks_all": "جميع الفراغات صحيحة.",
        "blanks_some": "{right} من {total} فراغات صحيحة.",
    },
}


def rule_text(node: PaperNode, key: str, **values: Any) -> str:
    """A rule-marked answer's reasoning / feedback, in the paper's language."""
    return _RULE_TEXT["ar" if node.lang == "ar" else "en"][key].format(**values)


def grade_objective(node: PaperNode, student_answer: str) -> Optional[ObjectiveGrade]:
    """Deterministic marks for an objective leaf, or None when the model should decide (no
    structured key, or a True/False, match or blank answer that cannot be read with certainty).
    An MCQ / assertion-reason choice that cannot be read gets 0 with a low confidence (< 0.5):
    the evaluator then sends it to the teacher ("Needs Review"), never to the model."""
    marks = float(node.marks or 0.0)
    ans = (student_answer or "").strip()
    if not ans or marks <= 0:
        return None
    key = node.answer

    if node.type in ("mcq", "assertion_reason") and key.correct_option is not None:
        choice = read_option_choice(node, ans)
        if choice is None:
            # A lone letter that is not one of the options ("E" on a four-option question): the
            # OCR misread a handwritten letter. No marks by rule, flagged — never a model's guess.
            lone = re.fullmatch(r"[(\[]?\s*([a-zA-Z])\s*[)\].]?", re.sub(r"^[\s).:\-–]+", "", ans))
            n_opts = len(node.options) if node.type == "mcq" and node.options else 4
            if lone and ord(lone.group(1).lower()) - 97 >= n_opts:
                letter = lone.group(1).upper()
                return ObjectiveGrade(
                    score=0.0, max_marks=marks, method=f"rule_{node.type}", confidence=0.4,
                    reasoning=f"Option ({letter}) is not one of this question's options — the OCR may have misread "
                              f"the handwritten letter; please check it on the sheet.",
                    feedback=rule_text(node, "option_wrong", right=option_label(node, key.correct_option)),
                )
            # No option can be read from the answer: no marks by rule, flagged for the teacher —
            # never the model's guess (it marked a stray "Answer (D" correct against key (a)).
            return ObjectiveGrade(
                score=0.0, max_marks=marks, method=f"rule_{node.type}", confidence=0.3,
                reasoning=f"Could not read which option the student chose — please check the answer on the sheet "
                          f"(the correct option is {option_label(node, key.correct_option)}).",
                feedback=rule_text(node, "option_unread"),
            )
        correct = choice == key.correct_option
        right = option_label(node, key.correct_option)
        return ObjectiveGrade(
            score=marks if correct else 0.0, max_marks=marks, method=f"rule_{node.type}",
            reasoning=rule_text(node, "chose", chosen=option_label(node, choice), right=right),
            feedback=rule_text(node, "option_ok") if correct else rule_text(node, "option_wrong", right=right),
        )

    if node.type == "true_false" and key.true_false is not None:
        said = read_true_false(ans)
        if said is None:
            return None
        # Worth more than 1 mark: the question usually also asks to correct a false
        # statement. True/False is certain; the rest is the model's to judge.
        if marks > 1 and len(ans.split()) > 2:
            return None
        correct = said == key.true_false
        expected = true_false_word(node, key.true_false)
        return ObjectiveGrade(
            score=marks if correct else 0.0, max_marks=marks, method="rule_true_false",
            reasoning=rule_text(node, "tf_reason", said=true_false_word(node, said), expected=expected),
            feedback=rule_text(node, "tf_ok") if correct else rule_text(node, "tf_wrong", expected=expected),
        )

    if node.type == "match" and any(v is not None for v in key.match_key):
        rows = [i for i, v in enumerate(key.match_key) if v is not None]
        pairs = read_match_pairs(node, ans)
        if not rows or len(pairs) < (len(rows) + 1) // 2:
            return None
        right = sum(1 for i in rows if pairs.get(i) == key.match_key[i])
        return ObjectiveGrade(
            score=round(marks * right / len(rows), 2), max_marks=marks, method="rule_match",
            reasoning=rule_text(node, "match_reason", right=right, total=len(rows)),
            feedback=rule_text(node, "match_all") if right == len(rows) else rule_text(node, "match_some", right=right, total=len(rows)),
            confidence=0.9 if len(pairs) >= len(rows) else 0.75,
        )

    if node.type == "fill_in_the_blank" and (key.text or key.accepted):
        blanks = _blank_count(node)
        expected = _split_items(key.text) if (key.text and blanks >= 2) else ([key.text] if key.text else [])
        if key.accepted and len(expected) <= 1:
            expected = [" / ".join(([key.text] if key.text else []) + key.accepted)]
        if not expected:
            return None
        if len(expected) == 1:
            if _blank_matches(ans, expected[0]):
                return ObjectiveGrade(score=marks, max_marks=marks, method="rule_blank",
                                      reasoning=rule_text(node, "blank_reason"), feedback=rule_text(node, "blank_ok"))
            return None   # a synonym or a spelling slip: the model decides
        got = _split_items(ans)
        right = sum(1 for i, exp in enumerate(expected) if i < len(got) and _blank_matches(got[i], exp))
        if right == 0:
            return None
        return ObjectiveGrade(
            score=round(marks * right / len(expected), 2), max_marks=marks, method="rule_blank",
            reasoning=rule_text(node, "blanks_reason", right=right, total=len(expected)),
            feedback=rule_text(node, "blanks_all") if right == len(expected) else rule_text(node, "blanks_some", right=right, total=len(expected)),
            confidence=0.85,
        )
    return None


# ═══════════════════════════════════════════════════════════════════════════════
#  Totals: parents, attempt any N, OR
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class LeafScore:
    obtained: float
    maximum: float
    answered: bool


@dataclass
class NodeTotal:
    id: str
    obtained: float
    maximum: float
    answered: bool
    counted: bool = True
    reason: str = ""          # why a node does not count toward the total
    chosen: str = ""          # nodes with an OR: "main" or "or"


def aggregate(roots: Sequence[PaperNode], scores: Dict[str, LeafScore],
              or_choices: Optional[Dict[str, str]] = None) -> Tuple[Dict[str, NodeTotal], float, float]:
    """Totals for every node, and the paper's (obtained, maximum).

    • A parent adds up its parts; with "attempt any N" the N parts that scored best count.
    • A node with an OR counts the side the student answered; when both were answered the
      better one counts. Everything not counted says why (`reason`)."""
    totals: Dict[str, NodeTotal] = {}
    choices = or_choices or {}

    def mark_uncounted(nodes: Iterable[PaperNode], reason: str) -> None:
        for n in nodes:
            t = totals.get(n.id)
            if t is not None and t.counted:
                t.counted = False
                t.reason = reason

    def side_total(node: PaperNode) -> NodeTotal:
        if node.is_leaf:
            s = scores.get(node.id) or LeafScore(0.0, float(node.marks or 0.0), False)
            t = NodeTotal(node.id, round(min(max(s.obtained, 0.0), s.maximum), 2), round(s.maximum, 2), s.answered)
        else:
            kids = [(c, chosen_total(c)) for c in node.children]
            counted = kids
            if node.attempt_any and 0 < node.attempt_any < len(kids):
                ranked = sorted(kids, key=lambda ct: (ct[1].obtained, ct[1].answered, -ct[1].maximum), reverse=True)
                counted, dropped = ranked[:node.attempt_any], ranked[node.attempt_any:]
                for child, _ in dropped:
                    mark_uncounted(walk(child), f"Attempt any {node.attempt_any}: this part does not count")
            t = NodeTotal(node.id, round(sum(ct.obtained for _, ct in counted), 2), computed_marks(node),
                          any(ct.answered for _, ct in kids))
        totals[node.id] = t
        return t

    def chosen_total(node: PaperNode) -> NodeTotal:
        main = side_total(node)
        if node.alternative is None:
            return main
        alt = side_total(node.alternative)
        choice = choices.get(node.id, "")
        if choice == "or":
            chosen = alt
        elif choice == "main":
            chosen = main
        elif alt.answered and (not main.answered or alt.obtained > main.obtained):
            chosen = alt
        else:
            chosen = main
        other = node if chosen is alt else node.alternative
        mark_uncounted(walk_side(other), "OR: neither alternative was answered" if not (main.answered or alt.answered)
                       else "OR: the other alternative counts")
        main.chosen = alt.chosen = "or" if chosen is alt else "main"
        return chosen

    obtained = 0.0
    maximum = 0.0
    for root in roots:
        obtained += chosen_total(root).obtained
        maximum += computed_marks(root)
    return totals, round(obtained, 2), round(maximum, 2)
