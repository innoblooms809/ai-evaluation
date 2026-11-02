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
      "numbering": "alpha" | "roman" | "numeric" | "upper",   labels of its parts
      "attemptAny": 2,                                  null = attempt all parts
      "answer": {"text": "...", "correctOption": 1, "trueFalse": true,
                 "matchKey": [2, 0, 1], "acceptedAnswers": ["..."],
                 "keywords": ["..."], "markingScheme": "..."},
      "parts": [Node, ...],
      "or": Node                                        internal-choice alternative
    }
"""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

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
    # "structured" (typed in the paper builder) or "uploaded" (OCR of a model answer file).
    source: str = "structured"

    def is_empty(self) -> bool:
        return not (self.text.strip() or self.correct_option is not None or self.true_false is not None
                    or any(v is not None for v in self.match_key) or self.accepted)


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


def part_token(index: int, numbering: str) -> Tuple[str, str]:
    """(id token, printed label) of the part at `index` (0-based)."""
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
        key.keywords = [k.strip() for k in re.split(r"[,;]", kws) if k.strip()]
    return key


def _build_node(raw: Dict[str, Any], node_id: str, token: str, label: str, ordinal: int,
                depth: int, parent: Optional[PaperNode], choice: str) -> PaperNode:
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
        numbering=numbering,
        attempt_any=int(attempt_any) if attempt_any else None,
        answer=_parse_answer(raw.get("answer")),
        parent=parent,
        ordinal=ordinal,
        depth=depth,
        choice=choice,
    )

    for i, part in enumerate(parts_raw):
        tok, printed = part_token(i, numbering)
        given = _text(part.get("label"))
        if given:
            gtok = _label_token(given)
            # Keep a printed label only when it is a real label (a / ii / 3), never a word.
            if re.fullmatch(r"[a-z]|[ivx]{1,5}|\d{1,2}", gtok) and all(c.token != gtok for c in node.children):
                tok, printed = gtok, (given if given.startswith("(") else f"({given.strip('.)')})")
        node.children.append(_build_node(part, f"{node_id}.{tok}", tok, printed, i + 1, depth + 1, node, choice))

    alt = raw.get("or") or raw.get("orQuestion") or raw.get("alternative")
    if isinstance(alt, dict) and choice == "main":
        node.alternative = _build_node(alt, f"{node_id}.or", "or", f"{label} OR", ordinal, depth, parent, "or")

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
        roots.append(_build_node(q, f"Q.{number}", str(number), str(number), number, 0, None, "main"))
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


def question_text(node: PaperNode, with_parent: bool = True) -> str:
    """The question as the student read it: the parent instruction(s), then this part."""
    bits: List[str] = []
    if with_parent:
        bits.extend(anc.text for anc in node.ancestors() if anc.text)
    if node.text:
        bits.append(node.text)
    if node.word_limit:
        bits.append(f"({node.word_limit})")
    if node.type == "assertion_reason":
        if node.assertion:
            bits.append(f"Assertion (A): {node.assertion}")
        if node.reason:
            bits.append(f"Reason (R): {node.reason}")
        bits.append(" ".join(f"({_letter(i)}) {o}" for i, o in enumerate(ASSERTION_REASON_OPTIONS)))
    if node.type == "mcq" and node.options:
        bits.append(" ".join(f"({_letter(i)}) {o}" for i, o in enumerate(node.options)))
    if node.type == "match" and (node.match_left or node.match_right):
        a, b = node.match_headers
        bits.append(f"{a}: " + ", ".join(f"{i + 1}. {x}" for i, x in enumerate(node.match_left)))
        bits.append(f"{b}: " + ", ".join(f"{_letter(i)}. {x}" for i, x in enumerate(node.match_right)))
    if node.type == "true_false" and "true" not in node.text.lower():
        bits.append("(State True or False)")
    return re.sub(r"\s+", " ", " ".join(b for b in bits if b)).strip()


def context_text(node: PaperNode, limit: int = 1500) -> str:
    """The reading passage / case of the comprehension or case study a part belongs to."""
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
    if node.type == "mcq" and key.correct_option is not None:
        opt = node.options[key.correct_option] if key.correct_option < len(node.options) else ""
        bits.append(f"Correct option: ({_letter(key.correct_option)}) {opt}".strip())
    elif node.type == "assertion_reason" and key.correct_option is not None and key.correct_option < 4:
        bits.append(f"Correct option: ({_letter(key.correct_option)}) {ASSERTION_REASON_OPTIONS[key.correct_option]}")
    elif node.type == "true_false" and key.true_false is not None:
        bits.append("True" if key.true_false else "False")
    elif node.type == "match" and any(v is not None for v in key.match_key):
        pairs = []
        for row, col in enumerate(key.match_key):
            if col is None:
                continue
            right = node.match_right[col] if col < len(node.match_right) else ""
            pairs.append(f"{row + 1} → ({_letter(col)}) {right}".strip())
        bits.append("; ".join(pairs))
    if key.text and _norm(key.text) not in {_norm(b) for b in bits}:
        bits.append(key.text)
    if key.accepted:
        bits.append("Also accept: " + " / ".join(key.accepted))
    return re.sub(r"\s+", " ", " ".join(bits)).strip()


# ═══════════════════════════════════════════════════════════════════════════════
#  OCR markdown → plain lines
# ═══════════════════════════════════════════════════════════════════════════════

PAGE_MARKER_RE = re.compile(r"^\[\[PAGE:(\d+)\]\]$")
# Devanagari and Bengali digits → ASCII (question numbers are often written in them).
INDIC_DIGITS = str.maketrans("०१२३४५६७८९০১২৩৪৫৬৭৮৯", "01234567890123456789")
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
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            seen_content = True
            out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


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


_LEAD_WORD = r"(?:question|ques|que|qn|q|ans(?:wer)?|उत्तर|प्रश्न|प्र|উত্তর|প্রশ্ন)"
# The number a line starts with, with the word before it (if any) captured separately.
_MAIN_RE = re.compile(rf"^\s*(?:(?P<lead>{_LEAD_WORD})\s*[.:\-]?\s*)?(?P<num>\d{{1,3}})(?!\d)", re.IGNORECASE)
_OR_WORD = r"(?:or|अथवा)"
_OR_LINE_RE = re.compile(rf"^\s*[(\[]?\s*{_OR_WORD}\s*[)\]]?\s*[.:\-]?\s*$", re.IGNORECASE)
# One part label at the start of a text: "(a)", "(ii)", "a)", "ii.", "b:", "(A)".
_SUB_RE = re.compile(r"^\s*(?:\(\s*(?P<p>[a-zA-Z]{1,5}|\d{1,2})\s*\)|(?P<b>[a-zA-Z]{1,5}|\d{1,2})\s*[).:](?=\s|$|\())\s*")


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
    for c in parent.children:
        if c.token == tok:
            return c
    ordinal: Optional[int] = None
    numbering = parent.numbering
    if tok.isdigit() and numbering == "numeric":
        ordinal = int(tok)
    elif numbering == "roman" and _is_roman(tok):
        ordinal = ROMAN_INDEX[tok] + 1
    elif numbering in ("alpha", "upper") and len(tok) == 1 and tok.isalpha():
        ordinal = ord(tok) - 96
    elif not strict:
        if tok.isdigit():
            ordinal = int(tok)
        elif _is_roman(tok):
            ordinal = ROMAN_INDEX[tok] + 1
        elif len(tok) == 1 and tok.isalpha():
            ordinal = ord(tok) - 96
    if ordinal and 1 <= ordinal <= len(parent.children):
        return parent.children[ordinal - 1]
    return None


def _words(text: str) -> set:
    return {w.lower() for w in re.findall(r"[^\W\d_]{3,}", text or "", re.UNICODE)} - _STOP


_STOP = {"the", "and", "for", "are", "was", "with", "that", "this", "from", "what", "which", "how",
         "answer", "question", "marks", "explain", "write", "give", "following", "any", "two", "three",
         "its", "has", "have", "will", "can", "into", "also", "they", "their", "there", "these", "those"}


def _overlap(node: PaperNode, text: str) -> float:
    """Share of the node's words (question + model answer) found in `text`."""
    ref = set()
    for n in walk_side(node):
        ref |= _words(n.text) | _words(model_answer_text(n)) | _words(" ".join(n.options))
    got = _words(text)
    if not ref or not got:
        return 0.0
    return len(ref & got) / len(ref)


class _Reader:
    """Where in the paper the student is while their sheet is read top to bottom."""

    def __init__(self, roots: Sequence[PaperNode]):
        self.by_number = {r.ordinal: r for r in roots}
        self.side: Optional[PaperNode] = None   # main or OR side of the current question
        self.node: Optional[PaperNode] = None   # deepest node reached
        self.list_no: Optional[int] = None      # last number read as a list item inside an answer

    def main_of(self, node: PaperNode) -> PaperNode:
        return self.by_number.get(node.ordinal, node) if node.depth == 0 else node

    def enter(self, number: int, alt: bool = False) -> PaperNode:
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

    def resolve_part(self, tok: str) -> Optional[PaperNode]:
        """A part label written on its own line: the current part's own part, a sibling,
        or a part higher up — strict labels first, then other numberings."""
        if self.side is None:
            return None
        for strict in (True, False):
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


def _descend(node: PaperNode, tail: str) -> Tuple[PaperNode, str]:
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
            continue
        node, tail = child, tail[end:]
        tail = re.sub(r"^\s*[.):\-]\s*", "", tail)
    return node, tail.strip()


def _parse_reference(line: str, reader: _Reader, peek: str = "") -> Tuple[Optional[PaperNode], str, bool]:
    """(node the line starts, rest of the line, "OR" seen).

    Recognises "5.", "Q5", "Ans 5:", "5(a)", "5 (b) (ii)", "5b(ii)", "5.a.ii", "(a)", "ii)",
    "5 OR", and a bare "OR". A part label is only taken when the paper has that part, so
    an MCQ answer like "(b) Ribosome" under a question without parts stays answer text.
    `peek` is the next line, used when a bare number stands alone on its line."""
    s = line.strip()
    if _OR_LINE_RE.match(s):
        return None, "", True

    m = _MAIN_RE.match(s)
    if m and int(m.group("num")) in reader.by_number:
        number = int(m.group("num"))
        lead = m.group("lead")
        after = s[m.end():]
        root = reader.by_number[number]
        sep = re.match(r"^\s*[.):\-](?!\d)\s*", after)
        or_m = re.match(rf"^\s*[(\[]?\s*{_OR_WORD}\s*[)\]]?(?=\s|$|[.:\-])\s*[.:\-]?\s*", after if not sep else after[sep.end():], re.IGNORECASE)
        bracket = re.match(r"^\s*\(\s*([a-zA-Z]{1,5}|\d{1,2})\s*\)", after)
        attached = re.match(r"^([a-zA-Z]{1,5})(?=$|[\s().:\-])", after)
        has_part = bool(bracket and _child_for_token(root, bracket.group(1), strict=False)) or \
            bool(attached and _child_for_token(root, attached.group(1), strict=False)) or \
            bool(attached and re.fullmatch(r"[a-zA-Z][ivx]{1,4}", attached.group(1), re.IGNORECASE))
        alt = bool(or_m) and root.alternative is not None
        bare = not lead and not has_part and not alt
        is_ref = bool(lead) or has_part or alt or bool(sep) or not after.strip()
        if is_ref and bare and reader.side is not None:
            current = reader.side.ordinal
            text_after = (after[sep.end():] if sep else after).strip()
            probe = text_after or peek   # the next line only when the number stands alone
            # Students number points inside an answer ("1. Mitochondria  2. Ribosome"), and
            # sometimes answer out of order. A bare number that goes back, or continues such
            # a list, starts a question only if what follows reads like that question's answer.
            if number <= current or (reader.list_no is not None and number == reader.list_no + 1):
                there = _overlap(root, probe)
                is_ref = there >= 0.12 and there > _overlap(reader.node or reader.side, probe) + 0.05
            if not is_ref:
                reader.list_no = number
        if is_ref:
            root_node = reader.enter(number, alt=alt)
            tail = after
            if sep:
                tail = after[sep.end():]
            if or_m and alt:
                tail = (after[sep.end():] if sep else after)[or_m.end():]
            node, tail = _descend(root_node, tail)
            reader.node = node
            return node, tail, alt

    sm = _SUB_RE.match(s)
    if sm and reader.side is not None:
        tok = sm.group("p") or sm.group("b")
        # A capital letter + "." starts many sentences ("A cell is …"): a label only in
        # brackets, or when this question really numbers its parts (A), (B).
        if not s.lstrip().startswith("(") and len(tok) == 1 and tok.isupper():
            parent = reader.node if reader.node is not None and reader.node.children else (
                reader.node.parent if reader.node is not None and reader.node.parent is not None else reader.side)
            if parent is None or parent.numbering != "upper":
                return None, s, False
        node = reader.resolve_part(tok)
        if node is not None:
            node, tail = _descend(node, s[sm.end():])
            reader.node = node
            return node, tail, False
    return None, s, False


def _split_inline(start: PaperNode, rest: str) -> List[Tuple[PaperNode, str]]:
    """"(a) mitochondria (b) ribosome" on one line → one piece per part.

    Splits only at labels of real parts that come LATER in the paper than the current
    piece, and only after some answer text — so "(a) (b)" (an MCQ answer right after its
    label) or a list inside an answer is not cut up."""
    labels = list(re.finditer(r"(?:(?<=\s)|(?<=;)|(?<=,)|^)(\(\s*[a-zA-Z]{1,5}\s*\)|[a-zA-Z]{1,5}\))\s*", rest))
    if not labels:
        return [(start, rest)]
    pieces: List[Tuple[PaperNode, str]] = []
    current = start
    piece_start = 0
    side_root = start
    while side_root.parent is not None:
        side_root = side_root.parent
    for m in labels:
        tok = _label_token(m.group(1))
        body = rest[piece_start:m.start()].strip(" ;,")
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
        pieces.append((current, body))
        current = target
        piece_start = m.end()
    pieces.append((current, rest[piece_start:].strip(" ;,")))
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
    options = node.options if node.type == "mcq" and node.options else ASSERTION_REASON_OPTIONS
    if idx >= len(options):
        return False
    rest = line[m.end():].strip()
    if not rest:
        return True
    return _similar(rest, options[idx]) >= 0.6 or any(_similar(rest, o) >= 0.8 for o in options) or len(rest.split()) <= 2


def segment_answers(roots: Sequence[PaperNode], text: str) -> List[AnswerSegment]:
    """Split OCR text into answer segments, each labelled with the node it answers.

    Text before any recognised label, or after a number this paper has no question for,
    is kept as an unlabelled segment (node_id None) for the content-based mapper."""
    lines = clean_ocr_markdown(text).split("\n")
    reader = _Reader(roots)
    segments: List[AnswerSegment] = []
    cur: Optional[PaperNode] = None
    buf: List[str] = []
    start = 0
    page = 1
    seg_page = 1
    explicit = False

    def flush(end: int) -> None:
        nonlocal buf
        body = "\n".join(buf).strip()
        if body or (cur is not None and explicit):
            segments.append(AnswerSegment(cur.id if cur is not None else None, body, start, max(end, start), seg_page, explicit))
        buf = []

    for i, line in enumerate(lines):
        stripped = line.strip()
        pm = PAGE_MARKER_RE.match(stripped)
        if pm:
            page = int(pm.group(1))
            continue
        if not stripped:
            if buf:
                buf.append("")
            continue
        if re.match(r"^section\s*[-:]?\s*[a-z]\b", stripped, re.IGNORECASE) and len(stripped) < 40:
            continue
        peek = next((l.strip() for l in lines[i + 1:i + 4] if l.strip() and not PAGE_MARKER_RE.match(l.strip())), "")
        node, rest, saw_or = _parse_reference(stripped, reader, peek)
        if saw_or and node is None:
            if reader.switch_to_or():
                flush(i - 1)
                cur, start, seg_page, explicit = reader.side, i, page, True
            continue
        if node is not None:
            # An option letter right after an objective part that has no answer yet is that
            # part's answer ("5 (a)" then "(b) Ribosome" for an MCQ), not the next part.
            if (cur is not None and cur.is_leaf and cur.type in ("mcq", "assertion_reason")
                    and not "\n".join(buf).strip() and not _MAIN_RE.match(stripped) and _is_option_line(cur, stripped)):
                buf.append(stripped)
                reader.node = cur
                continue
            flush(i - 1)
            pieces = _split_inline(node, rest)
            for k, (piece_node, piece_text) in enumerate(pieces):
                if k < len(pieces) - 1:
                    segments.append(AnswerSegment(piece_node.id, piece_text, i, i, page, True))
                else:
                    cur, buf, start, seg_page, explicit = piece_node, ([piece_text] if piece_text else []), i, page, True
                    reader.node = piece_node
            continue
        if not buf and cur is None:
            start, seg_page, explicit = i, page, False
        buf.append(stripped)
    flush(len(lines) - 1)
    return segments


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


def resolve_or_choices(roots: Sequence[PaperNode], segments: List[AnswerSegment]) -> Dict[str, str]:
    """For each question with an OR: the side the student answered ("main", "or" or "both").

    When the student did not write "OR", the answers under the question's number are
    compared with both alternatives and moved to the side they match better (the parts
    are matched by position, so Q.5.b ↔ Q.5.or.b)."""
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
        if not mine:
            choices[root.id] = "main"
        elif on_alt and main_text:
            choices[root.id] = "both"
        elif on_alt:
            choices[root.id] = "or"
        elif _overlap(alt, main_text) > _overlap(root, main_text) + 0.05:
            for s in on_main:
                path = _position(root, s.node_id)
                target = _at_position(alt, path) if path is not None else None
                if target is not None:
                    s.node_id = target.id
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
    found = texts_by_node(segment_answers(roots, key_text))
    index = node_index(roots)
    applied: Dict[str, str] = {}
    for node_id, text in found.items():
        node = index.get(node_id)
        if node is None or not node.is_leaf:
            continue
        text = re.sub(r"^\s*(?:expected\s+answer|model\s+answer|answer|ans|उत्तर)\s*[:.\-]\s*", "", text, flags=re.IGNORECASE).strip()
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
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _similar(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _strip_answer_label(text: str) -> str:
    return re.sub(r"^\s*(?:ans(?:wer)?|उत्तर|correct\s+option|option)\s*[:.\-]?\s*", "", text or "", flags=re.IGNORECASE).strip()


def read_option_choice(node: PaperNode, text: str) -> Optional[int]:
    """The option (0-based) a written answer picks: "(b)", "b)", "Option B", "Ans: b",
    "ख", or the option's own text. None when unclear or when several options are picked."""
    s = _strip_answer_label(text)
    if not s:
        return None
    n_opts = len(node.options) if node.type == "mcq" and node.options else 4
    picked: List[int] = []

    def add(ch: str) -> None:
        idx = ord(ch.lower()) - 97
        if 0 <= idx < n_opts and idx not in picked:
            picked.append(idx)

    for m in re.finditer(r"\(\s*([a-hA-H])\s*\)", s[:80]):
        add(m.group(1))
    for m in re.finditer(r"\boption\s*[:\-]?\s*([a-hA-H])\b", s[:80], re.IGNORECASE):
        add(m.group(1))
    if not picked:
        lead = re.match(r"^\s*([a-hA-H])\s*(?:[).:]|$)", s)
        if lead and (len(s.strip()) <= 2 or lead.group(0).strip()[-1:] in ").:"):
            add(lead.group(1))
    if not picked:
        for ch, idx in HINDI_OPTION_LETTERS.items():
            if re.match(rf"^\s*\(?\s*{ch}\s*(?:\)|[.:]|\s|$)", s):
                if idx < n_opts:
                    picked.append(idx)
                break
    if len(picked) == 1:
        return picked[0]
    if len(picked) > 1:
        return None
    options = node.options if node.type == "mcq" else ASSERTION_REASON_OPTIONS
    if not options:
        return None
    ns = _norm(s)
    contained = [i for i, o in enumerate(options) if len(_norm(o)) >= 3 and re.search(rf"(?<!\w){re.escape(_norm(o))}(?!\w)", ns)]
    if len(contained) == 1:
        return contained[0]
    scores = [_similar(s, o) for o in options]
    ranked = sorted(range(len(options)), key=lambda i: scores[i], reverse=True)
    if scores[ranked[0]] >= 0.8 and (len(ranked) == 1 or scores[ranked[0]] - scores[ranked[1]] >= 0.15):
        return ranked[0]
    return None


_TF_EXPLICIT = re.compile(r"(?<![\w'])(true|false|t|f|सत्य|असत्य|सही|गलत|ग़लत|मिथ्या|সত্য|অসত্য|মিথ্যা|ভুল)(?![\w'])", re.IGNORECASE)
_TF_TRUE = {"true", "t", "सत्य", "सही", "সত্য"}


def read_true_false(text: str) -> Optional[bool]:
    """True / False from an answer ("False, because …", "T", "सत्य"). The first one written
    counts; "correct" / "wrong" count only as the first word of the answer."""
    s = _strip_answer_label(text)
    if not s:
        return None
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
    for m in re.finditer(r"\(?\b(\d{1,2}|[ivx]{1,5}|[a-hA-H])\b\)?\s*(?:[-–—=:→>]+|\.)\s*\(?\b(\d{1,2}|[a-hA-H]|[ivx]{1,5})\b\)?(?![a-zA-Z])", s):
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
    for chunk in re.split(r"[\n;,]+", s):   # item text: "Lion – Forest"
        bits = re.split(r"\s*(?:[-–—=:→>]+)\s*", chunk.strip(), maxsplit=1)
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
    parts = re.split(r"\s*(?:[;\n]|,(?!\d)|\(\s*(?:[ivx]{1,4}|[a-h]|\d)\s*\)|(?<!\w)(?:[ivx]{1,4}|[a-h]|\d)\))\s*", s)
    return [p.strip(" .") for p in parts if p and p.strip(" .")]


def _blank_matches(student: str, expected: str) -> bool:
    alternatives = [a.strip() for a in re.split(r"\s*/\s*|\s+or\s+|\s+अथवा\s+", expected) if a.strip()]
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


def grade_objective(node: PaperNode, student_answer: str) -> Optional[ObjectiveGrade]:
    """Deterministic marks for an objective leaf, or None when the model should decide
    (no structured key, or an answer that cannot be read with certainty)."""
    marks = float(node.marks or 0.0)
    ans = (student_answer or "").strip()
    if not ans or marks <= 0:
        return None
    key = node.answer

    if node.type in ("mcq", "assertion_reason") and key.correct_option is not None:
        choice = read_option_choice(node, ans)
        if choice is None:
            return None
        correct = choice == key.correct_option
        right = f"({_letter(key.correct_option)})"
        return ObjectiveGrade(
            score=marks if correct else 0.0, max_marks=marks, method=f"rule_{node.type}",
            reasoning=f"Chose ({_letter(choice)}); the correct option is {right}.",
            feedback="Correct option." if correct else f"Incorrect option. The correct answer is {right}.",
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
        expected = "True" if key.true_false else "False"
        return ObjectiveGrade(
            score=marks if correct else 0.0, max_marks=marks, method="rule_true_false",
            reasoning=f"Answered {'True' if said else 'False'}; the statement is {expected}.",
            feedback="Correct." if correct else f"Incorrect. The statement is {expected}.",
        )

    if node.type == "match" and any(v is not None for v in key.match_key):
        rows = [i for i, v in enumerate(key.match_key) if v is not None]
        pairs = read_match_pairs(node, ans)
        if not rows or len(pairs) < (len(rows) + 1) // 2:
            return None
        right = sum(1 for i in rows if pairs.get(i) == key.match_key[i])
        return ObjectiveGrade(
            score=round(marks * right / len(rows), 2), max_marks=marks, method="rule_match",
            reasoning=f"{right} of {len(rows)} pairs matched correctly.",
            feedback="All pairs matched correctly." if right == len(rows) else f"{right} of {len(rows)} pairs are correct.",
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
                                      reasoning="The blank is filled with the expected answer.", feedback="Correct.")
            return None   # a synonym or a spelling slip: the model decides
        got = _split_items(ans)
        right = sum(1 for i, exp in enumerate(expected) if i < len(got) and _blank_matches(got[i], exp))
        if right == 0:
            return None
        return ObjectiveGrade(
            score=round(marks * right / len(expected), 2), max_marks=marks, method="rule_blank",
            reasoning=f"{right} of {len(expected)} blanks filled correctly.",
            feedback="All blanks are correct." if right == len(expected) else f"{right} of {len(expected)} blanks are correct.",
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
        mark_uncounted(walk_side(other), "OR: the other alternative counts")
        main.chosen = alt.chosen = "or" if chosen is alt else "main"
        return chosen

    obtained = 0.0
    maximum = 0.0
    for root in roots:
        obtained += chosen_total(root).obtained
        maximum += computed_marks(root)
    return totals, round(obtained, 2), round(maximum, 2)
