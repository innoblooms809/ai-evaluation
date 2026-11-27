"""
marking_plan.py — how the marks of one part are earned (its "marking plan").

Before a part is marked it gets a plan: a list of criteria whose marks add up to the
part's marks. The model only says how much the answer earns on each criterion; Python
caps each one and adds them up, so the teacher's scheme decides the split.

    Teacher wrote                                      Plan
    "Diagram 2, explanation 3"                        diagram 2 + explanation 3
    "diagram 30%"            (a 10-mark part)         diagram 3 + written answer 7
    "1 mark each keyword"    + keywords a, b, c       one criterion per keyword
    "1 mark each point" / "any 4 points, ½ each"      correct points: 4 × ½
    "Formula 1, substitution 1, answer with unit 1"   three step criteria
    "Format 1, Content 3, Expression 1"               three writing criteria
    nothing                                           defaults by question type (default_plan)

Defaults when the teacher wrote no split:
    • a question that asks only for a drawing / map work      → all marks on the diagram
    • a Map / Diagram question that also asks to write        → diagram 70 %, writing 30 %
    • any other question that also asks for a diagram          → diagram 30 %, writing 70 %
    • everything else                                          → one overall criterion
Marks are given in steps of ½ (¼ when the teacher's scheme uses quarters).

Pure Python (no model, no torch), unit-tested on its own (tests/test_marking_plan.py).
A scheme with marks this module can't read is handed to the model to turn into criteria
(pipeline6.read_scheme_with_model); plan_from_model_reply checks what it returns.
"""

from __future__ import annotations

import difflib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import paper_structure as ps

KINDS = ("diagram", "keyword", "point", "step", "writing", "overall")

# Default diagram shares (see the module docstring).
DIAGRAM_SHARE_WITH_WRITING = 0.3     # a written question that also asks for a diagram
DIAGRAM_SHARE_IN_DIAGRAM_QUESTION = 0.7   # a Map / Diagram question that also asks to write
DEFAULT_UNIT = 0.5


# ═══════════════════════════════════════════════════════════════════════════════
#  Plan
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Criterion:
    id: str                 # "C1"
    kind: str               # diagram | keyword | point | step | writing | overall
    label: str              # "Labelled diagram", "Key term: chlorophyll", "Formula"
    marks: float
    keywords: List[str] = field(default_factory=list)   # keyword criteria: the term(s)
    pick: int = 0           # pooled criteria: "any N" (N terms / points), 0 = each / all
    per: float = 0.0        # pooled criteria: marks per term / point

    def describe(self) -> str:
        """The criterion as the model reads it."""
        if self.kind == "keyword":
            if self.pick and len(self.keywords) > 1:
                return f"Any {self.pick} of these key terms ({self.per:g} each): {', '.join(self.keywords)}"
            return f"Uses the key term \"{self.keywords[0] if self.keywords else self.label}\" (or the same idea in other words)"
        if self.kind == "point" and self.pick:
            return f"{self.label}: any {self.pick} correct points, {self.per:g} mark(s) each"
        if self.kind == "overall":
            return "Overall answer: correct and complete compared with the model answer"
        return self.label


@dataclass
class MarkingPlan:
    total: float
    criteria: List[Criterion]
    source: str = "default"          # "teacher" | "teacher_model_read" | "default"
    unit: float = DEFAULT_UNIT
    scheme_text: str = ""            # the part's own scheme as written (always shown to the model)
    warnings: List[str] = field(default_factory=list)
    # The part's own scheme has marks the reader couldn't place: the pipeline asks the model.
    needs_model_read: bool = False

    @property
    def diagram_marks(self) -> float:
        return round(sum(c.marks for c in self.criteria if c.kind == "diagram"), 2)

    @property
    def text_marks(self) -> float:
        return round(max(self.total - self.diagram_marks, 0.0), 2)

    def text_criteria(self) -> List[Criterion]:
        return [c for c in self.criteria if c.kind != "diagram"]

    def diagram_criteria(self) -> List[Criterion]:
        return [c for c in self.criteria if c.kind == "diagram"]

    def keyword_criteria(self) -> List[Criterion]:
        return [c for c in self.criteria if c.kind == "keyword"]


def round_to_unit(value: float, unit: float = DEFAULT_UNIT) -> float:
    """Nearest step of `unit` (halves round up): 1.3 → 1.5, 1.2 → 1.0 with unit ½."""
    if unit <= 0:
        return round(value, 2)
    return round(math.floor(value / unit + 0.5 + 1e-9) * unit, 2)


def split_marks(total: float, n: int, unit: float = DEFAULT_UNIT) -> List[float]:
    """`total` in `n` near-equal shares, each a multiple of `unit` when possible."""
    if n <= 0:
        return []
    steps = total / unit if unit > 0 else 0
    if unit > 0 and abs(steps - round(steps)) < 1e-6 and round(steps) >= n:
        steps = int(round(steps))
        base, extra = divmod(steps, n)
        return [round((base + (1 if i < extra else 0)) * unit, 2) for i in range(n)]
    share = round(total / n, 2)
    out = [share] * n
    out[-1] = round(total - share * (n - 1), 2)
    return out


def _renumber(criteria: List[Criterion]) -> List[Criterion]:
    for i, c in enumerate(criteria, start=1):
        c.id = f"C{i}"
    return criteria


# ═══════════════════════════════════════════════════════════════════════════════
#  What the question asks for
# ═══════════════════════════════════════════════════════════════════════════════

_DRAW_RE = re.compile(
    r"\b(draw|drawn|sketch|plot|construct|shade|trace|locate)\b"
    r"|\blabel(?:l?ed|l?ing)?\s+(?:the\s+)?(?:neat\s+)?(?:diagram|figure|parts?|sketch|map)"
    r"|\b(?:neat|well[- ]?labell?ed|labell?ed)\s+(?:diagram|figure|sketch)"
    r"|\bwith\s+(?:the\s+help\s+of\s+)?(?:a\s+)?(?:neat\s+|suitable\s+|labell?ed\s+|simple\s+)*(?:diagram|figure|sketch|graph)"
    r"|\b(?:mark|show|identify)\b[^.?!]{0,40}\b(?:outline\s+)?map\b|\bon\s+the\s+(?:outline\s+|political\s+|physical\s+)?map\b"
    r"|चित्र\s*(?:बनाइए|बनाएँ|बनाएं|बनाओ|खींचिए|द्वारा)|आरेख\s*(?:बनाइए|खींचिए|बनाएँ|द्वारा)|नामांकित\s*(?:चित्र|आरेख)"
    r"|रेखाचित्र|मानचित्र\s*(?:पर|में)"
    r"|ارسم|بالرسم|وضح\s+بالرسم|رسم\s+تخطيطي|على\s+الخريطة|حدد\s+على",
    re.IGNORECASE,
)
# A diagram the student only reads ("study the diagram", "in the given figure").
_READ_FIGURE_RE = re.compile(
    r"\b(?:given|following|above|below|adjoining|shown)\s+(?:diagram|figure|map|graph)\b"
    r"|\b(?:diagram|figure|map|graph)\s+(?:given|shown|above|below)\b"
    r"|\b(?:study|observe|look\s+at|refer\s+to|from|in)\s+the\s+(?:diagram|figure|map|graph)\b"
    r"|\bmarked\s+(?:as\s+)?[A-H]\b|\blabell?ed\s+(?:as\s+)?[A-H]\b",
    re.IGNORECASE,
)
_WRITE_RE = re.compile(
    r"\b(explain|describe|write|state|define|discuss|mention|list|differentiate|distinguish|compare"
    r"|justify|elaborate|enumerate|outline(?!\s+map)|summari[sz]e|comment|why|how|what|which|give|calculate|find"
    r"|derive|prove|name|identify|function|functions|role|significance|difference|importance)\b"
    r"|समझाइए|वर्णन|लिखिए|बताइए|क्यों|कैसे|परिभाषित|स्पष्ट\s*कीजिए|अंतर"
    r"|اشرح|وضح(?!\s+بالرسم)|اكتب|اذكر|عرف|عرّف|لماذا|كيف|قارن|علل|ما\s+(?:هو|هي)",
    re.IGNORECASE,
)
# Writing verbs that are part of drawing work ("name the parts", "identify on the map").
_WEAK_WRITE = {"name", "identify", "what", "which", "give", "find"}
_MAP_RE = re.compile(r"\bmaps?\b|मानचित्र|خريطة|الخريطة", re.IGNORECASE)


def needs_drawing(qtype: str, question_text: str) -> bool:
    """The student has to draw, label or mark something (a diagram, a map, a graph)."""
    text = question_text or ""
    if _DRAW_RE.search(text):
        return True
    if qtype == "diagram":
        # A Map / Diagram question is drawing work unless it only asks to read a printed figure
        # ("name the parts marked A–D in the given figure": written answers).
        return not (_READ_FIGURE_RE.search(text) and asks_writing(text))
    return False


def asks_writing(question_text: str) -> bool:
    """The question also asks for a written answer (explain, describe, state …)."""
    text = question_text or ""
    found = {m.group(0).lower() for m in _WRITE_RE.finditer(text)}
    if not found:
        return False
    if _DRAW_RE.search(text) and found <= _WEAK_WRITE:
        return False      # "draw … and name its parts": the names are labels
    return True


def is_map_work(question_text: str) -> bool:
    return bool(_MAP_RE.search(question_text or ""))


# ═══════════════════════════════════════════════════════════════════════════════
#  Reading the teacher's marking scheme
# ═══════════════════════════════════════════════════════════════════════════════

_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पाँच": 5, "पांच": 5, "छह": 6,
}
_MARK_WORDS = r"(?:marks?|mks?|m|pts?|points?\s+marks?|अंक|अंकों|नंबर|درجة|درجات|درجتان|درجتين|علامة|علامات|نقطة|نقاط)"
_NUM = r"\d+(?:\.\d+)?"

_DIAGRAM_LABEL = re.compile(
    r"diagram|figure|\bfig\b|drawing|\bdraw|sketch|\bmap\b|graph|labell?ing|labels?\b|neatness|chart"
    r"|चित्र|आरेख|रेखाचित्र|मानचित्र|नामांकन|رسم|الرسم|الشكل|مخطط|خريطة|الخريطة", re.IGNORECASE)
_STEP_LABEL = re.compile(
    r"formula|substitut|calculation|working|steps?\b|method|final\s+answer|answer\s+with\s+unit|\bunits?\b|result"
    r"|conversion|derivation|given\b|to\s+find|solution|equation|सूत्र|गणना|उत्तर\s*इकाई|इकाई|القانون|التعويض|الناتج|الوحدة",
    re.IGNORECASE)
_WRITING_LABEL = re.compile(
    r"format|content|expression|organi[sz]ation|grammar|language|presentation|spelling|vocabulary|fluency"
    r"|introduction|\bintro\b|conclusion|\bbody\b|salutation|subject\s+line|address|accuracy|style|coherence"
    r"|प्रारूप|विषय\s*वस्तु|अभिव्यक्ति|भाषा|الشكل\s+العام|المضمون|الأسلوب|اللغة", re.IGNORECASE)
_KEYWORD_LABEL = re.compile(r"key\s*-?\s*words?|key\s+terms?|\bterms?\b|keywords?|मुख्य\s*शब्द|كلمات\s+مفتاحية|المصطلحات", re.IGNORECASE)
_EACH_RE = re.compile(r"\b(?:each|per|every|apiece)\b|प्रत्येक|हर\s|لكل|كل\s", re.IGNORECASE)
_DEDUCT_RE = re.compile(r"\b(?:deduct|minus|cut|negative|penalty|lose|loses|less)\b|काट|कम|خصم|يخصم", re.IGNORECASE)
_ANY_N_RE = re.compile(r"\bany\s+(\d+)\b|कोई\s*(?:भी\s*)?(\d+)|أي\s+(\d+)", re.IGNORECASE)
_COUNT_ITEMS_RE = re.compile(
    r"\b(\d+)\s+(?:correct\s+|valid\s+|relevant\s+)?(points?|keywords?|key\s+terms?|terms?|reasons?|examples?|differences?"
    r"|steps?|features?|uses?|functions?|advantages?|disadvantages?|characteristics?|properties|labels?|parts?)\b",
    re.IGNORECASE)


def _normalise_scheme(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "").translate(ps.INDIC_DIGITS)
    # NFKC turns "½" into "1⁄2": fractions → decimals ("1½" → 1.5, "½" → 0.5, "1/2" → 0.5).
    s = re.sub(r"(\d)\s*1\s*[⁄/]\s*2\b", lambda m: f"{m.group(1)}.5", s)
    s = re.sub(r"(\d)\s*1\s*[⁄/]\s*4\b", lambda m: f"{m.group(1)}.25", s)
    s = re.sub(r"(\d)\s*3\s*[⁄/]\s*4\b", lambda m: f"{m.group(1)}.75", s)
    s = re.sub(r"(?<![\d.])1\s*[⁄/]\s*2\b", "0.5", s)
    s = re.sub(r"(?<![\d.])1\s*[⁄/]\s*4\b", "0.25", s)
    s = re.sub(r"(?<![\d.])3\s*[⁄/]\s*4\b", "0.75", s)
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)          # "1,5" (decimal comma) → 1.5
    s = s.lower()
    for word, n in _WORD_NUMBERS.items():
        s = re.sub(rf"(?<![\w]){re.escape(word)}(?![\w])", str(n), s)
    return re.sub(r"[ \t]+", " ", s).strip()


_MARKS_AFTER = rf"(?:\s*(?:{_MARK_WORDS})(?!\w))?"
# "intro 1 body 2 conclusion 1": several "label number" pairs with no separator.
_PAIR_RE = re.compile(rf"\s*([^\d%]*?[^\d%\s][^\d%]*?)\s*[:=\-–—]?\s*({_NUM})\s*(%?){_MARKS_AFTER}\s*")


_TOTAL_PREFIX_RE = re.compile(
    rf"^(?:(?:total|max(?:imum)?|full\s+marks|out\s+of)\s*[:=\-–]?\s*)?{_NUM}\s*(?:{_MARK_WORDS})(?!\w)\s*[:\-–=]\s*", re.IGNORECASE)
_TOTAL_LABEL_RE = re.compile(r"^(?:total|max(?:imum)?(?:\s+marks)?|full\s+marks|out\s+of|कुल|المجموع)$", re.IGNORECASE)


def _segments(s: str) -> List[str]:
    pieces = [p.strip(" .:-–") for p in re.split(r"[;\n,،؛|]+|\s*\+\s*", s) if p.strip(" .:-–")]
    out: List[str] = []
    for piece in pieces:
        # "5 marks: 1 for definition …": the leading total is not a rule.
        piece = _TOTAL_PREFIX_RE.sub("", piece).strip()
        if not piece:
            continue
        if len(re.findall(_NUM, piece)) < 2 or _EACH_RE.search(piece):
            out.append(piece)
            continue
        # "diagram 2 marks and explanation 3 marks": two rules joined by "and".
        if re.search(r"\s(?:and|&|और|و)\s", piece):
            out.extend(p.strip() for p in re.split(r"\s(?:and|&|और|و)\s", piece) if p.strip())
            continue
        pairs = list(_PAIR_RE.finditer(piece))
        if len(pairs) >= 2 and "".join(m.group(0) for m in pairs).strip() == piece.strip():
            out.extend(f"{m.group(1).strip()} {m.group(2)}{m.group(3)}" for m in pairs)
        else:
            out.append(piece)
    return out


def _label_kind(label: str) -> str:
    if _KEYWORD_LABEL.search(label):
        return "keyword"
    if _DIAGRAM_LABEL.search(label) and not re.search(r"\bexplain|explanation|description\b", label):
        return "diagram"
    if _WRITING_LABEL.search(label):
        return "writing"
    if _STEP_LABEL.search(label):
        return "step"
    return "point"


def _clean_label(label: str) -> str:
    label = re.sub(rf"\b{_MARK_WORDS}\b", " ", label, flags=re.IGNORECASE)
    label = re.sub(r"^(?:for|to|on|in|the|a|of)\s+|\s+(?:for|to|of)$", "", label.strip(" :-–—=().").strip())
    label = re.sub(r"\s+", " ", label).strip(" :-–—=().")
    return label[:1].upper() + label[1:] if label else ""


@dataclass
class _Rule:
    label: str
    kind: str
    value: float           # marks, or a percentage when pct
    pct: bool = False
    each: bool = False     # "N marks each …": value is per item
    count: Optional[int] = None


def _read_segment(seg: str) -> Optional[_Rule]:
    """One piece of a scheme → a rule, or None when it carries no marks (an instruction)."""
    nums = re.findall(_NUM, seg)
    if not nums or _DEDUCT_RE.search(seg):
        return None
    if _EACH_RE.search(seg):
        m = re.search(rf"({_NUM})\s*(?:{_MARK_WORDS})?\s*(?:each|per|every|apiece|प्रत्येक|لكل)", seg) or \
            re.search(rf"(?:each|per|every|प्रत्येक|لكل)\s+[^\d]*?({_NUM})\s*{_MARK_WORDS}", seg) or \
            re.search(rf"({_NUM})\s*{_MARK_WORDS}", seg)
        if not m:
            return None
        per = float(m.group(1))
        any_n = _ANY_N_RE.search(seg)
        counted = _COUNT_ITEMS_RE.search(seg)
        count = int(next(g for g in any_n.groups() if g)) if any_n else (int(counted.group(1)) if counted else None)
        if count is not None and abs(count - per) < 1e-9 and not any_n and not counted:
            count = None
        kind = "keyword" if _KEYWORD_LABEL.search(seg) else ("diagram" if re.search(r"\blabels?\b|नामांकन", seg) else "point")
        item = counted.group(2) if counted else ("key terms" if kind == "keyword" else "points")
        return _Rule(label=_clean_label(item) or "Points", kind=kind, value=per, each=True, count=count)
    m = re.fullmatch(rf"(?P<label>[^\d%]*?[^\d%\s][^\d%]*?)\s*[:=\-–—(]?\s*(?P<num>{_NUM})\s*(?P<pct>%)?{_MARKS_AFTER}\s*\)?", seg) or \
        re.fullmatch(rf"(?P<num>{_NUM})\s*(?P<pct>%)?{_MARKS_AFTER}\s*(?:for|to|on|in|:|-|–)?\s*(?P<label>[^\d%]*?[^\d%\s][^\d%]*?)", seg)
    if not m:
        return None
    label = _clean_label(m.group("label"))
    if len(re.findall(r"[^\W\d_]", label)) < 2 or _TOTAL_LABEL_RE.match(label):
        return None     # "2 marks" / "Total 5 marks": the part's total, not a criterion
    return _Rule(label=label, kind=_label_kind(label), value=float(m.group("num")), pct=bool(m.group("pct")))


def scheme_unit(scheme: str) -> float:
    """½-mark steps, or ¼ when the scheme uses quarters."""
    for n in re.findall(_NUM, _normalise_scheme(scheme)):
        frac = round(float(n) % 1, 2)
        if frac in (0.25, 0.75):
            return 0.25
    return DEFAULT_UNIT


def read_scheme(scheme: str, total: float, keywords: Sequence[str] = ()) -> Tuple[Optional[List[Criterion]], List[str], bool]:
    """The teacher's scheme → (criteria adding up to `total`, warnings, has_unread_marks).

    criteria is None when the scheme gives no split (only instructions like "accept any
    correct example"), or when it has marks this reader can't place — has_unread_marks
    then tells the caller to ask the model."""
    s = _normalise_scheme(scheme)
    if not s or total <= 0:
        return None, [], False
    rules: List[_Rule] = []
    unread = False
    for seg in _segments(s):
        rule = _read_segment(seg)
        if rule is None:
            bare_total = re.fullmatch(
                rf"(?:(?:total|max(?:imum)?|full\s+marks|out\s+of|कुल|المجموع)\s*[:=\-]?\s*)?{_NUM}\s*%?{_MARKS_AFTER}"
                rf"(?:\s*(?:total|in\s+all|कुल))?", seg)
            if re.search(_NUM, seg) and not _DEDUCT_RE.search(seg) and not bare_total:
                unread = True
            continue
        rules.append(rule)
    if unread or not rules:
        return None, [], unread
    unit = scheme_unit(scheme)
    warnings: List[str] = []
    kws = [k for k in keywords if k and k.strip()]

    # Percentages → marks.
    if any(r.pct for r in rules):
        pct_rules = [r for r in rules if r.pct]
        if len(pct_rules) == len(rules) and abs(sum(r.value for r in rules) - 100) <= 0.5:
            for r in rules:
                r.value, r.pct = total * r.value / 100.0, False
        else:
            for r in pct_rules:
                r.value, r.pct = total * r.value / 100.0, False

    criteria: List[Criterion] = []
    open_each: Optional[_Rule] = None      # "1 mark each point" with no count: takes what is left
    for r in rules:
        if r.each:
            if r.count is None and not (r.kind == "keyword" and kws):
                open_each = r
                continue
            n = r.count if r.count is not None else len(kws)
            budget = r.value * n
            if r.kind == "keyword" and kws:
                if r.count is not None and r.count < len(kws):
                    criteria.append(Criterion("", "keyword", f"Any {r.count} key terms", budget, list(kws), r.count, r.value))
                else:
                    criteria.extend(Criterion("", "keyword", f"Key term: {k}", r.value, [k]) for k in kws[:n])
            else:
                criteria.append(Criterion("", r.kind if r.kind != "keyword" else "point", r.label, budget, [], n, r.value))
            continue
        if r.kind == "keyword" and kws:
            # "Keywords 2 marks": shared by the listed terms.
            shares = split_marks(r.value, len(kws), unit)
            if len(set(shares)) == 1 and shares[0] > 0:
                criteria.extend(Criterion("", "keyword", f"Key term: {k}", v, [k]) for k, v in zip(kws, shares))
            else:
                criteria.append(Criterion("", "keyword", "Key terms", r.value, list(kws), len(kws), round(r.value / len(kws), 4)))
            continue
        criteria.append(Criterion("", "point" if r.kind == "keyword" else r.kind, r.label, round(r.value, 4)))

    used = round(sum(c.marks for c in criteria), 4)
    left = round(total - used, 4)
    if open_each is not None and left > 0:
        n = int(round(left / open_each.value)) if open_each.value > 0 else 0
        if n >= 1 and abs(n * open_each.value - left) < 1e-6:
            criteria.append(Criterion("", open_each.kind if open_each.kind != "keyword" else "point",
                                      open_each.label, round(left, 4), [], n, open_each.value))
            left = 0.0
        else:
            criteria.append(Criterion("", "point", open_each.label, round(left, 4), [], max(n, 1), open_each.value))
            warnings.append(f"\"{open_each.value:g} mark each\" does not divide the remaining {left:g} marks evenly.")
            left = 0.0
    elif open_each is not None and left <= 0:
        warnings.append(f"\"{open_each.value:g} mark each\" has no marks left to share.")

    if not criteria:
        return None, warnings, False
    if left > 0.009:
        only_diagram = all(c.kind == "diagram" for c in criteria)
        if only_diagram:
            # "Diagram 2 marks" on a 5-mark part: the rest is the written answer.
            criteria.append(Criterion("", "overall", "Written answer", round(left, 4)))
        else:
            warnings.append(f"The marking scheme adds up to {used:g} but the part is worth {total:g}; its marks were scaled.")
            _scale(criteria, total)
    elif left < -0.009:
        warnings.append(f"The marking scheme adds up to {used:g} but the part is worth {total:g}; its marks were scaled.")
        _scale(criteria, total)
    if any(c.kind == "step" for c in criteria):
        # "Formula 1, answer 1": next to working steps, the answer is a step too.
        for c in criteria:
            if c.kind == "point" and re.search(r"\banswer|result|उत्तर|الناتج|الجواب", c.label, re.IGNORECASE):
                c.kind = "step"
    return _renumber(criteria), warnings, False


def _scale(criteria: List[Criterion], total: float) -> None:
    used = sum(c.marks for c in criteria)
    if used <= 0:
        return
    factor = total / used
    for c in criteria:
        c.marks = round(c.marks * factor, 4)
        if c.per:
            c.per = round(c.per * factor, 4)
    criteria[-1].marks = round(total - sum(c.marks for c in criteria[:-1]), 4)


def plan_from_model_reply(data: Any, total: float) -> Optional[List[Criterion]]:
    """Criteria the model read from a scheme, when they are usable: known kinds, positive
    marks adding up to the part's marks (or to 100, read as percentages)."""
    items = data.get("criteria") if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        return None
    criteria: List[Criterion] = []
    for item in items[:12]:
        if not isinstance(item, dict):
            continue
        try:
            marks = float(item.get("marks"))
        except (TypeError, ValueError):
            return None
        if not (marks > 0) or math.isinf(marks):
            return None
        kind = str(item.get("kind") or "point").strip().lower()
        kind = kind if kind in KINDS else "point"
        label = _clean_label(str(item.get("label") or "")) or kind.capitalize()
        kw = str(item.get("keyword") or "").strip()
        if kind == "keyword" and not kw:
            kind = "point"
        criteria.append(Criterion("", kind, label, round(marks, 4), [kw] if kw else []))
    if not criteria:
        return None
    used = sum(c.marks for c in criteria)
    if abs(used - total) <= 0.01:
        return _renumber(criteria)
    if abs(used - 100) <= 0.5 and total != 100:
        _scale(criteria, total)
        return _renumber(criteria)
    return None


# ═══════════════════════════════════════════════════════════════════════════════
#  Building the plan
# ═══════════════════════════════════════════════════════════════════════════════

def diagram_criteria(marks: float, question_text: str, unit: float = DEFAULT_UNIT) -> List[Criterion]:
    """Default diagram criteria: drawing + labels (map work: places located and named)."""
    if marks <= 0:
        return []
    if is_map_work(question_text):
        return [Criterion("", "diagram", "Map work: places correctly located and named", marks)]
    if marks < 2 * unit:
        return [Criterion("", "diagram", "Diagram correct and labelled", marks)]
    drawing = round_to_unit(marks / 2, unit)
    labels = round(marks - drawing, 2)
    return [Criterion("", "diagram", "Drawing correct and complete", drawing),
            Criterion("", "diagram", "Labels correct", labels)]


def default_plan(total: float, qtype: str, question_text: str, unit: float = DEFAULT_UNIT,
                 diagram_share_with_writing: float = DIAGRAM_SHARE_WITH_WRITING,
                 diagram_share_in_diagram_question: float = DIAGRAM_SHARE_IN_DIAGRAM_QUESTION) -> MarkingPlan:
    """The plan when the teacher gave no split (see the module docstring)."""
    drawing = needs_drawing(qtype, question_text)
    writing = asks_writing(question_text)
    if drawing and not writing:
        criteria = diagram_criteria(total, question_text, unit)
    elif drawing and writing and total >= 2 * unit:
        share = diagram_share_in_diagram_question if qtype == "diagram" else diagram_share_with_writing
        d = min(max(round_to_unit(total * share, unit), unit), round(total - unit, 2))
        criteria = diagram_criteria(d, question_text, unit) + [Criterion("", "overall", "Written answer", round(total - d, 2))]
    else:
        criteria = [Criterion("", "overall", "Overall answer", total)]
    return MarkingPlan(total=total, criteria=_renumber(criteria), source="default", unit=unit)


def build_plan(total: float, qtype: str, question_text: str, scheme: str = "",
               keywords: Sequence[str] = (), keywords_score: bool = False,
               diagram_share_with_writing: float = DIAGRAM_SHARE_WITH_WRITING,
               diagram_share_in_diagram_question: float = DIAGRAM_SHARE_IN_DIAGRAM_QUESTION) -> MarkingPlan:
    """The part's plan: from its own marking scheme when that gives a split, else the defaults.

    `keywords_score`: the teacher wants marks per keyword even though the scheme doesn't
    say so (not used by the website today; partners may send it)."""
    total = float(total or 0.0)
    unit = scheme_unit(scheme) if scheme else DEFAULT_UNIT
    if scheme and scheme.strip():
        criteria, warnings, unread = read_scheme(scheme, total, keywords)
        if criteria:
            return MarkingPlan(total=total, criteria=criteria, source="teacher", unit=unit,
                               scheme_text=scheme.strip(), warnings=warnings)
        plan = default_plan(total, qtype, question_text, unit, diagram_share_with_writing, diagram_share_in_diagram_question)
        plan.scheme_text = scheme.strip()
        plan.needs_model_read = unread
        plan.warnings.extend(warnings)
        return plan
    plan = default_plan(total, qtype, question_text, unit, diagram_share_with_writing, diagram_share_in_diagram_question)
    if keywords_score and keywords:
        criteria, _, _ = read_scheme("keywords 1 mark each", total, keywords)
        if criteria:
            plan.criteria, plan.source = criteria, "teacher"
    return plan


# ═══════════════════════════════════════════════════════════════════════════════
#  Keywords
# ═══════════════════════════════════════════════════════════════════════════════

def _kw_norm(text: str) -> str:
    text = ps.fold_arabic(unicodedata.normalize("NFKC", text or "")).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _stem(word: str) -> str:
    if not word.isascii() or len(word) <= 4:
        return word
    for suffix in ("ies", "ing", "ed", "es", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def _ar_strip(word: str) -> str:
    return re.sub(r"^(?:وال|بال|كال|فال|لل|ال|و|ب)(?=\S{3,})", "", word)


def keyword_found(keyword: str, answer: str) -> bool:
    """The key term is in the answer: the same words (any case, Arabic spelling variants,
    simple plural / -ed / -ing endings), or a near spelling of a long word ("chlorophyl")."""
    k, a = _kw_norm(keyword), _kw_norm(answer)
    if not k or not a:
        return False
    if re.search(rf"(?<!\w){re.escape(k)}(?!\w)", a):
        return True
    k_words = [_ar_strip(_stem(w)) for w in k.split()]
    a_words = [_ar_strip(_stem(w)) for w in a.split()]
    n = len(k_words)
    if n == 0 or len(a_words) < n:
        return False
    target = " ".join(k_words)
    for i in range(len(a_words) - n + 1):
        window = " ".join(a_words[i:i + n])
        if window == target:
            return True
        if len(target) >= 5 and difflib.SequenceMatcher(None, window, target, autojunk=False).ratio() >= 0.86:
            return True
    return False


def match_keywords(answer: str, keywords: Sequence[str]) -> Dict[str, bool]:
    return {k: keyword_found(k, answer) for k in keywords if k and k.strip()}


def keyword_award(criterion: Criterion, answer: str) -> Tuple[float, List[str], List[str]]:
    """(marks found by exact matching, terms found, terms not found) for a keyword criterion.
    Terms not found may still be there in other words — the model is asked about those."""
    found = [k for k in criterion.keywords if keyword_found(k, answer)]
    missing = [k for k in criterion.keywords if k not in found]
    if criterion.pick and len(criterion.keywords) > 1:
        return round(min(len(found), criterion.pick) * criterion.per, 4), found, missing
    if len(criterion.keywords) > 1:   # "Key terms" sharing the criterion's marks
        return round(criterion.marks * len(found) / len(criterion.keywords), 4), found, missing
    return (criterion.marks if found else 0.0), found, missing
