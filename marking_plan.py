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
import science_text as st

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
# "using the graph values", "read from the table": reading a printed figure is written work.
_READS_FIGURE_LABEL = re.compile(
    r"\b(?:using|uses?|used|from|read(?:s|ing)?|given\s+in|values?\s+(?:in|on|from|of))\s+(?:the\s+)?(?:given\s+)?"
    r"(?:graph|figure|fig|diagram|table|chart|map)\b", re.IGNORECASE)
_STEP_LABEL = re.compile(
    r"formula|\bsubstitut|calculation|working|steps?\b|method|final\s+answer|answer\s+with\s+unit|\bunits?\b|result"
    r"|conversion|derivation|given\b|to\s+find|solution|equation|सूत्र|गणना|उत्तर\s*इकाई|इकाई|القانون|التعويض|الناتج|الوحدة",
    re.IGNORECASE)
_WRITING_LABEL = re.compile(
    r"format|content|expression|organi[sz]ation|grammar|language|presentation|spelling|vocabulary|fluency"
    r"|introduction|\bintro\b|conclusion|\bbody\b|salutation|subject\s+line|address|accuracy|style|coherence"
    r"|प्रारूप|विषय\s*वस्तु|अभिव्यक्ति|भाषा|الشكل\s+العام|المضمون|الأسلوب|اللغة", re.IGNORECASE)
# "explained in terms of …" is not about key terms.
_KEYWORD_LABEL = re.compile(r"key\s*-?\s*words?|key\s+terms?|(?<!\bin\s)\bterms?\b(?!\s+of\b)|keywords?"
                            r"|मुख्य\s*शब्द|كلمات\s+مفتاحية|المصطلحات", re.IGNORECASE)
_EACH_RE = re.compile(r"\b(?:each|per|every|apiece)\b|प्रत्येक|हर\s|لكل|كل\s", re.IGNORECASE)
# A deduction ("deduct ½ for no unit", "−½ if unlabelled", "1 mark to be cut for …"). "less",
# "negative" or "loses" alone are subject matter ("less than 20 mL", "negative deviation",
# "loses electrons"), not deductions.
_DEDUCT_RE = re.compile(
    rf"\b(?:deduct\w*|penal\w*|negative\s+marking)\b"
    rf"|\bminus\s*{_NUM}|(?<![\w.])[-−]\s*{_NUM}\s*(?:{_MARK_WORDS}(?!\w))?\s*(?:for|if|when|on)\b"
    rf"|\b(?:cut|lose|loses|less|reduce)\s+{_NUM}"
    rf"|(?<![\w.]){_NUM}\s*(?:{_MARK_WORDS}(?!\w))?\s*(?:(?:to|will|shall|should|may)\s+be\s+|is\s+|are\s+)?"
    rf"(?:cut|deducted|reduced)\b"
    rf"|(?<![\w.]){_NUM}\s*{_MARK_WORDS}(?!\w)\s*less\b"
    r"|काट|कम\s*कर|خصم|يخصم", re.IGNORECASE)
_ANY_N_RE = re.compile(r"\bany\s+(\d+)\b|कोई\s*(?:भी\s*)?(\d+)|أي\s+(\d+)", re.IGNORECASE)
_COUNT_ITEMS_RE = re.compile(
    r"\b(\d+)\s+(?:correct\s+|valid\s+|relevant\s+)?(points?|keywords?|key\s+terms?|terms?|reasons?|examples?|differences?"
    r"|steps?|features?|uses?|functions?|advantages?|disadvantages?|characteristics?|properties|labels?|parts?)\b",
    re.IGNORECASE)


def _normalise_scheme(text: str) -> str:
    """The scheme with fractions as decimals and number words as digits. Its case is kept:
    the criteria are named from it ("[Zn2+]/[Cu2+] ratio", "NaHCO3 step")."""
    s = unicodedata.normalize("NFKC", text or "").translate(ps.INDIC_DIGITS)
    # NFKC turns "½" into "1⁄2" (a fraction slash), so "1½" is "11⁄2"; a typed "1 1/2" has a space.
    for num, den, val in (("1", "2", ".5"), ("1", "4", ".25"), ("3", "4", ".75")):
        s = re.sub(rf"(\d)(?:\s*{num}\s*⁄\s*{den}|\s+{num}\s*/\s*{den})(?!\w|\.\d)", lambda m, v=val: f"{m.group(1)}{v}", s)
        # "½" → 0.5, but not the "1/2" of "Ea/2.303R" or "1/2.303".
        s = re.sub(rf"(?<![\d.]){num}\s*[⁄/]\s*{den}(?!\w|\.\d)", f"0{val}", s)
    # "1,5" (a decimal comma) → 1.5; "2,4-DNP" and "2,4,6-trinitrophenol" are names.
    s = re.sub(r"(?<![\w.,])(\d{1,2}),(\d{1,2})(?![\w\-–]|,\d)", r"\1.\2", s)
    for word, n in _WORD_NUMBERS.items():
        s = re.sub(rf"(?<![\w]){re.escape(word)}(?![\w])", str(n), s, flags=re.IGNORECASE)
    return re.sub(r"[ \t]+", " ", s).strip()


_MARKS_AFTER = rf"(?:\s*(?:{_MARK_WORDS})(?!\w))?"
# Mark words that can end a criterion's text; a bare "m" there is a metre ("v = 3 m").
_LABEL_MARK_WORDS = r"(?:marks?|mks?|pts?|अंक|अंकों|नंबर|درجة|درجات|درجتان|درجتين|علامة|علامات)"
# A number that can be marks: not a formula's or a value's digit ("Zn2+", "Ea/2.303R", "2°", "10^8").
# "2,4-DNP", "but-2-ene" and "2-methyl" are names.
_LONE_NUM = (rf"(?<![\w.^/])(?<!\d,)(?<![^\W\d_]-)[(\[]?{_NUM}[)\]]?"
             rf"(?:(?=\s*{_MARK_WORDS}(?!\w))|(?![\w.°^/]|,\d|-[^\W\d_]))")
_LONE_NUM_RE = re.compile(_LONE_NUM, re.IGNORECASE)
# "intro 1 body 2 conclusion 1": several "label number" pairs with no separator.
_PAIR_RE = re.compile(rf"\s*([^\d%]*?[^\d%\s][^\d%]*?)\s*[:=\-–—\[(]?\s*({_NUM})\s*(%?){_MARKS_AFTER}\s*[)\]]?\s*", re.IGNORECASE)


_TOTAL_PREFIX_RE = re.compile(
    rf"^(?:(?:total|max(?:imum)?|full\s+marks|out\s+of)\s*[:=\-–]?\s*)?{_NUM}\s*(?:{_MARK_WORDS})(?!\w)\s*[:\-–=]\s*", re.IGNORECASE)
_EXPLICIT_TOTAL_RE = re.compile(r"^(?:total|max(?:imum)?|full\s+marks|out\s+of)\b", re.IGNORECASE)
_TOTAL_LABEL_RE = re.compile(r"^(?:total|max(?:imum)?(?:\s+marks)?|full\s+marks|out\s+of|कुल|المجموع)$", re.IGNORECASE)

_HARD_SEP_RE = re.compile(r"[;\n|؛।॥]+")      # "।": the end of a Hindi sentence
# A comma ("2,4-DNP" is one name) or the end of a sentence ("… answer. ½ mark for unit"; not
# "e.g. water", "Fig. 2" or "0.5").
_SOFT_SEP_RE = re.compile(
    r"(?<!\d),|,(?!\d)|،"
    r"|(?<![^\W\d_]\.[^\W\d_])(?<!\bfig)(?<!\bapprox)(?<!\betc)(?<!\bvs)(?<!\bno)(?<!\beq)(?<=[^\W\d_)\]])"
    r"\.\s+(?=[(\[]?\d|(?-i:[A-Z]))", re.IGNORECASE)
# "½ × 4 = 2", "(1 × 3)": marks per point × the number of points.
_TIMES_RE = re.compile(
    rf"(?<![\w.])[(\[]?(?P<a>{_NUM})\s*(?:{_MARK_WORDS}(?!\w))?\s*[×xX*]\s*(?P<b>{_NUM})[)\]]?"
    rf"(?:\s*=\s*[(\[]?{_NUM}[)\]]?(?:\s*{_MARK_WORDS}(?!\w))?)?(?![\w.])", re.IGNORECASE)
_AWARD_RE = re.compile(r"^(?:award|give|allot|allow|assign)\s+(?=[(\[]?\d)", re.IGNORECASE)
_PLUS_RE = re.compile(r"\s*\+\s*")
_AND_RE = re.compile(r"(\s(?:and|&|और|و)\s)", re.IGNORECASE)
_BARE_MARKS_RE = re.compile(rf"[(\[]?({_NUM})[)\]]?{_MARKS_AFTER}", re.IGNORECASE)
_ENDS_WITH_MARKS_RE = re.compile(rf"{_LONE_NUM}{_MARKS_AFTER}\s*$", re.IGNORECASE)
_STARTS_WITH_MARKS_RE = re.compile(rf"^\s*{_LONE_NUM}", re.IGNORECASE)
# A rule that starts with its marks: "1 mark: calculation", "½ for X", "0.5 azeotrope".
_LEAD_RULE_RE = re.compile(
    rf"[(\[]?(?P<num>{_NUM})[)\]]?(?:\s*(?P<pct>%))?(?:\s*(?P<mw>{_MARK_WORDS})(?!\w))?"
    rf"(?:\s*(?P<sep>(?:for|to|on|in)(?!\w)|[:=\-–—]))?(?:\s+|(?<=[:=\-–—%]))(?P<label>\S.*?)\s*",
    re.IGNORECASE | re.DOTALL)
# A rule that ends with its marks: "Diagram 2 marks", "explanation: 1.5", "formula (1)".
_TRAIL_RULE_RE = re.compile(
    rf"(?P<label>[^\d%]*?[^\d%\s][^\d%]*?)(?:\s+|\s*[:=\-–—(\[]\s*)(?P<num>{_NUM})\s*(?P<pct>%)?{_MARKS_AFTER}\s*[)\]]?",
    re.IGNORECASE)
_SUB_PART_LABEL_RE = re.compile(r"\(\s*([a-hA-H]|[ivxIVX]{1,4})\s*\)|([a-hA-H]|[ivxIVX]{1,4})\s*\)")


def _bracket_levels(s: str) -> List[int]:
    """The bracket depth before each character (all 0 when the brackets don't balance)."""
    depth, levels = 0, []
    for ch in s:
        levels.append(depth)
        if ch in "([{":
            depth += 1
        elif ch in ")]}" and depth:
            depth -= 1
    return levels if depth == 0 else [0] * len(s)


def _split_top(s: str, sep: "re.Pattern[str]") -> List[str]:
    """s cut at the matches of sep outside brackets: "1 for the reason (ambident CN−; ionic KCN)"
    is one piece."""
    return [piece for _, piece in _split_top_keep(s, sep)]


def _split_top_keep(s: str, sep: "re.Pattern[str]") -> List[Tuple[str, str]]:
    """(the separator before it, piece) for each piece of _split_top."""
    levels = _bracket_levels(s)
    out, start, joint = [], 0, ""
    for m in sep.finditer(s):
        if m.start() >= start and levels[m.start()] == 0:
            out.append((joint, s[start:m.start()]))
            start, joint = m.end(), m.group(0)
    out.append((joint, s[start:]))
    return out


def _split_plus(piece: str) -> List[str]:
    """"definition 1 + example 1", "1 mark for phenol + 1 mark for reason": a "+" next to a mark
    number joins two rules. "Zn2+", "Na+ + Cl−" or "glucose + fructose" are what the answer
    says, not two rules. "½ + ½ for two isomers" is one rule worth 1."""
    levels = _bracket_levels(piece)
    cuts = [m for m in _PLUS_RE.finditer(piece) if levels[m.start()] == 0]
    subs, start = [], 0
    for i, m in enumerate(cuts):
        if m.start() < start:
            continue
        left = piece[start:m.start()]
        right = piece[m.end():cuts[i + 1].start() if i + 1 < len(cuts) else len(piece)]
        if _ENDS_WITH_MARKS_RE.search(left) or _STARTS_WITH_MARKS_RE.match(right):
            subs.append(left)
            start = m.end()
    subs.append(piece[start:])
    out: List[str] = []
    carry = 0.0
    for sub in (x.strip() for x in subs):
        if not sub:
            continue
        bare = _BARE_MARKS_RE.fullmatch(sub)
        if bare:
            carry += float(bare.group(1))
            continue
        if carry:
            lead = re.match(rf"\(?({_NUM})\)?(?![\w.])", sub)
            if lead:
                sub = f"{carry + float(lead.group(1)):g}{sub[lead.end():]}"
            else:
                out.append(f"{carry:g}")
            carry = 0.0
        out.append(sub)
    if carry:
        out.append(f"{carry:g}")
    return out


def _rule_pieces(piece: str) -> List[str]:
    """One piece of the scheme → the rule(s) it holds."""
    piece = _AWARD_RE.sub("", piece.strip(" .:-–"))
    m = _TOTAL_PREFIX_RE.match(piece)
    if m:
        rest = piece[m.end():].strip()
        # "5 marks: 1 for definition …": the leading total is not a rule. But "1 mark: calculation"
        # and "1 mark: two equations" give the marks of what follows.
        if _EXPLICIT_TOTAL_RE.match(piece) or not rest or _states_marks(rest):
            piece = rest
    if not piece:
        return []
    if len(_LONE_NUM_RE.findall(piece)) < 2 or _EACH_RE.search(piece) or _times_rule(piece):
        return [piece]
    # "diagram 2 marks and explanation 3 marks": two rules joined by "and" ("… and labelling"
    # with no marks of its own still belongs to the rule before it).
    bits = _AND_RE.split(piece)
    parts = [bits[0]]
    for joint, bit in zip(bits[1::2], bits[2::2]):
        if _LONE_NUM_RE.search(bit):
            parts.append(bit)
        else:
            parts[-1] = f"{parts[-1]}{joint}{bit}"
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) > 1:
        return parts
    pairs = list(_PAIR_RE.finditer(piece))
    if len(pairs) >= 2 and "".join(p.group(0) for p in pairs).strip() == piece.strip():
        return [f"{p.group(1).strip()} {p.group(2)}{p.group(3)}" for p in pairs]
    return [piece]


def _states_marks(text: str) -> bool:
    """The text is a rule that names its marks as marks ("1 for definition", "diagram 2",
    "1 mark each point"), not a count ("2 equations")."""
    if _read_segment(text) is None:
        return False
    lead = _LEAD_RULE_RE.fullmatch(text.strip())
    return lead is None or bool(lead.group("mw") or lead.group("sep") or lead.group("pct"))         or bool(_EACH_RE.search(text)) or bool(_TRAIL_RULE_RE.fullmatch(text.strip()))


def _leads_with_marks(piece: str) -> bool:
    m = _LEAD_RULE_RE.fullmatch(piece.strip())
    return bool(m) and not piece.strip()[:1].isalpha()


def _segments(s: str) -> List[str]:
    out: List[str] = []
    for part in _split_top(s, _HARD_SEP_RE):
        pieces: List[str] = []
        for joint, piece in _split_top_keep(part, _SOFT_SEP_RE):
            piece = piece.strip(" .:-–")
            if not piece:
                continue
            # "1 mark: not always true, rate falls as concentration falls": the comma is inside
            # the rule's text.
            if pieces and not _LONE_NUM_RE.search(piece) and _leads_with_marks(pieces[-1]):
                pieces[-1] = f"{pieces[-1]}{joint.strip()} {piece}"
                continue
            pieces.append(piece)
        for piece in pieces:
            for sub in _split_plus(piece):
                out.extend(_rule_pieces(sub))
    return out


def _label_kind(label: str) -> str:
    if _KEYWORD_LABEL.search(label):
        return "keyword"
    if _DIAGRAM_LABEL.search(label) and not re.search(r"\bexplain|explanation|description\b", label, re.IGNORECASE) \
            and not _READS_FIGURE_LABEL.search(label):
        return "diagram"
    if _WRITING_LABEL.search(label):
        return "writing"
    if _STEP_LABEL.search(label):
        return "step"
    return "point"


def _clean_label(label: str) -> str:
    label = re.sub(rf"^\s*{_LABEL_MARK_WORDS}(?!\w)|(?<!\w){_LABEL_MARK_WORDS}\s*$", " ", label, flags=re.IGNORECASE)
    for _ in range(3):
        label = re.sub(r"^(?:(?i:for|to|on|in|the|of|an)|a)\s+|\s+(?i:for|to|of)$", "", label.strip(" :-–—=.").strip())
        # An unmatched bracket at either end is left over from the split; a matched one is text.
        while label.endswith(")") and label.count(")") > label.count("("):
            label = label[:-1].rstrip(" :-–—=.")
        while label.startswith("(") and label.count("(") > label.count(")"):
            label = label[1:].lstrip(" :-–—=.")
        if label.startswith("(") and label.endswith(")") and _bracket_levels(label[1:-1]) == [0] * len(label[1:-1]) \
                and label.count("(") == 1:
            label = label[1:-1].strip()
    label = re.sub(r"\s+", " ", label).strip(" :-–—=.")
    # "Smallest ratio", but "pH of the solution", "mL" and "v = u + at" keep their case.
    first = label.split(" ", 1)[0]
    if label[:1].islower() and not any(ch.isupper() for ch in first) and len(re.findall(r"[^\W\d_]", first)) >= 2:
        label = label[:1].upper() + label[1:]
    return label


def _marklike_in_text(text: str) -> bool:
    """A number in a rule's text that is itself marks ("… else 1", "… 2 for diagram", "(2 marks)"):
    the piece is not one rule. Counts ("2 equations"), values ("n = 2", "20 mL") and formula
    digits are not."""
    if re.search(rf"\b(?:else|otherwise)\s+{_NUM}", text, re.IGNORECASE):
        return True
    for m in _LONE_NUM_RE.finditer(text):
        before = text[:m.start()].rstrip()
        if before and before[-1] in "=<>≈×*+−-/^~":
            continue
        after = text[m.end():]
        if re.match(rf"\s*(?:{_LABEL_MARK_WORDS}(?!\w)|(?:for|each|per)\b|:)", after, re.IGNORECASE) \
                or not after.strip(" )."):
            return True
    return False


@dataclass
class _Rule:
    label: str
    kind: str
    value: float           # marks, or a percentage when pct
    pct: bool = False
    each: bool = False     # "N marks each …": value is per item
    count: Optional[int] = None


def _counted_item(seg: str) -> str:
    """"½ each electrode reaction", "each correct step carries 1 mark": what is counted."""
    named = re.search(rf"\b(?:each|per|every)\s+(?:correct\s+|valid\s+|relevant\s+)?"
                      rf"(?P<item>[^\d,;:()]*?[^\W\d_][^\d,;:()]*?)\s*(?:\(|(?<![\w.]){_NUM}|$)", seg, re.IGNORECASE)
    item = named.group("item") if named else ""
    item = re.sub(r"\s+(?:carr(?:y|ies)|gets?|fetch(?:es)?|earns?|is|are|will|shall|to\s+be|worth|=)\b.*$", "",
                  item, flags=re.IGNORECASE).strip()
    if not item or re.fullmatch(r"(?:points?|marks?|one|item)", item, re.IGNORECASE):
        return "points"
    return item


def _times_rule(seg: str) -> Optional[_Rule]:
    """"½ × 4 = 2 (any four points)": marks per point × the number of points, when nothing else
    in the piece gives marks."""
    m = _TIMES_RE.search(seg)
    if not m:
        return None
    rest = f"{seg[:m.start()]} {seg[m.end():]}"
    if any(not _ANY_N_RE.search(rest[max(0, n.start() - 6):n.end()]) and not _COUNT_ITEMS_RE.match(rest[n.start():])
           for n in _LONE_NUM_RE.finditer(rest)):
        return None
    a, b = float(m.group("a")), float(m.group("b"))
    per, count = (b, a) if a.is_integer() and not b.is_integer() else (a, b)
    if not count.is_integer() or count < 1 or per <= 0:
        return None
    kind = "keyword" if _KEYWORD_LABEL.search(rest) else ("diagram" if re.search(r"\blabels?\b|नामांकन", rest, re.IGNORECASE) else "point")
    counted = _COUNT_ITEMS_RE.search(rest)
    item = counted.group(2) if counted else ("key terms" if kind == "keyword" else _counted_item(rest))
    return _Rule(label=_clean_label(item) or "Points", kind=kind, value=per, each=True, count=int(count))


def _read_segment(seg: str) -> Optional[_Rule]:
    """One piece of a scheme → a rule, or None when it carries no marks (an instruction)."""
    seg = _AWARD_RE.sub("", seg.strip())
    if not _LONE_NUM_RE.search(seg) or _DEDUCT_RE.search(seg):
        return None
    times = _times_rule(seg)
    if times is not None:
        return times
    if _EACH_RE.search(seg):
        m = re.search(rf"(?<![\w.])({_NUM})\s*(?:{_MARK_WORDS})?\s*(?:for\s+)?(?:each|per|every|apiece|प्रत्येक|لكل)",
                      seg, re.IGNORECASE) or \
            re.search(rf"(?:each|per|every|प्रत्येक|لكل)\s+[^\d]*?(?<![\w.])({_NUM})\s*{_MARK_WORDS}", seg, re.IGNORECASE) or \
            re.search(rf"(?<![\w.])({_NUM})\s*{_MARK_WORDS}(?!\w)", seg, re.IGNORECASE)
        if not m:
            return None
        per = float(m.group(1))
        any_n = _ANY_N_RE.search(seg)
        counted = _COUNT_ITEMS_RE.search(seg)
        count = int(next(g for g in any_n.groups() if g)) if any_n else (int(counted.group(1)) if counted else None)
        if count is not None and abs(count - per) < 1e-9 and not any_n and not counted:
            count = None
        kind = "keyword" if _KEYWORD_LABEL.search(seg) else ("diagram" if re.search(r"\blabels?\b|नामांकन", seg, re.IGNORECASE) else "point")
        if counted:
            item = counted.group(2)
        elif kind == "keyword":
            item = "key terms"
        else:
            item = _counted_item(seg)
        return _Rule(label=_clean_label(item) or "Points", kind=kind, value=per, each=True, count=count)
    m = _TRAIL_RULE_RE.fullmatch(seg)
    lead = None if m else _LEAD_RULE_RE.fullmatch(seg)
    if lead is not None:
        if lead.group("label")[:1] in "%" or _marklike_in_text(lead.group("label")):
            return None
        m = lead
    if not m:
        return None
    raw = m.group("label").strip()
    sub_part = _SUB_PART_LABEL_RE.fullmatch(raw)
    if sub_part:
        # "(a) 1 mark, (b) 2 marks": the marks of each sub-part.
        return _Rule(label=f"Part ({(sub_part.group(1) or sub_part.group(2)).lower()})", kind="point",
                     value=float(m.group("num")), pct=bool(m.group("pct")))
    label = _clean_label(raw)
    letters = re.findall(r"[^\W\d_]", label)
    # "½ for Y", "1 mark: A": one letter is a name when the scheme says so.
    named = lead is not None and len(letters) == 1 and (lead.group("sep") or letters[0].isupper())
    if (len(letters) < 2 and not named) or _TOTAL_LABEL_RE.match(label):
        return None     # "2 marks" / "Total 5 marks": the part's total, not a criterion
    return _Rule(label=label, kind=_label_kind(label), value=float(m.group("num")), pct=bool(m.group("pct")))


def scheme_unit(scheme: str) -> float:
    """½-mark steps, or ¼ when the scheme uses quarters."""
    for n in re.findall(_NUM, _normalise_scheme(scheme)):
        frac = round(float(n) % 1, 2)
        if frac in (0.25, 0.75):
            return 0.25
    return DEFAULT_UNIT


def _has_unread_marks(seg: str) -> bool:
    """A piece with marks the reader could not turn into a rule (the model is asked)."""
    bare_total = re.fullmatch(
        rf"(?:(?:total|max(?:imum)?|full\s+marks|out\s+of|कुल|المجموع)\s*[:=\-]?\s*)?[(\[]?{_NUM}[)\]]?\s*%?{_MARKS_AFTER}"
        rf"(?:\s*(?:total|in\s+all|कुल))?", seg, re.IGNORECASE)
    return bool(_LONE_NUM_RE.search(seg)) and not _DEDUCT_RE.search(seg) and not bare_total


def _read_rules(s: str) -> Tuple[List[_Rule], bool]:
    """A normalised scheme → its rules, and whether some marks in it could not be read."""
    rules: List[_Rule] = []
    unread = False
    for seg in _segments(s):
        rule = _read_segment(seg)
        if rule is None:
            unread = unread or _has_unread_marks(seg)
            continue
        rules.append(rule)
    return rules, unread


_CHOICE_LABEL_RE = re.compile(r"\(\s*([A-Ea-e])\s*\)")
_OR_WORD = r"(?:\bor\b|अथवा|या|أو)"


def _alternatives(s: str) -> Optional[List[str]]:
    """"(A) 1 mark for maltose + 1 for justification; (B) …": the scheme's text for each lettered
    choice, when it is written that way (the first label opens the scheme), else None."""
    levels = _bracket_levels(s)
    starts = []
    for m in _CHOICE_LABEL_RE.finditer(s):
        if levels[m.start()] != 0:
            continue
        written = s[:m.start()].rstrip()
        before = re.sub(rf"{_OR_WORD}\s*$", "", written, flags=re.IGNORECASE).rstrip()
        if before and before == written and before[-1] not in ";\n|.,،؛":
            continue
        starts.append(m)
    letters = [m.group(1).upper() for m in starts]
    if len(starts) < 2 or letters != [chr(65 + i) for i in range(len(starts))] or s[:starts[0].start()].strip():
        return None
    groups = []
    for i, m in enumerate(starts):
        text = s[m.end():starts[i + 1].start() if i + 1 < len(starts) else len(s)]
        groups.append(re.sub(rf"\s*{_OR_WORD}?\s*[;.|,،؛]*\s*$", "", text.strip(), flags=re.IGNORECASE).strip())
    return groups


def _fixed_sum(rules: List[_Rule]) -> Optional[float]:
    total = 0.0
    for r in rules:
        if r.pct or (r.each and r.count is None):
            return None
        total += r.value * (r.count if r.each else 1)
    return total


def _choice_rules(groups: List[str], total: float) -> Optional[List[_Rule]]:
    """The rules of a part whose scheme marks lettered choices (the student answers one).

    None: the letters are not choices (each one's marks don't make up the part's marks, as in
    "(a) 1 mark, (b) 1 mark": then they are sub-parts, read as one scheme). An empty list: they
    are choices but marked differently, so the part is marked as a whole. Otherwise one rule per
    point, naming each choice's version: "(A) Maltose / (B) Ravi's justification"."""
    read = [_read_rules(g) for g in groups]
    if any(unread or not rules for rules, unread in read):
        return None
    sums = [_fixed_sum(rules) for rules, _ in read]
    if any(x is None or abs(x - total) > 0.01 for x in sums):
        return None
    shapes = [[(round(r.value, 4), r.each, r.count) for r in rules] for rules, _ in read]
    if any(sh != shapes[0] for sh in shapes[1:]) or any(r.each for r in read[0][0]):
        return []
    merged = []
    for j, first in enumerate(read[0][0]):
        versions = [rules[j] for rules, _ in read]
        kinds = {r.kind for r in versions}
        merged.append(_Rule(label=" / ".join(f"({chr(65 + i)}) {r.label}" for i, r in enumerate(versions)),
                            kind=kinds.pop() if len(kinds) == 1 else "point", value=first.value))
    return merged


def read_scheme(scheme: str, total: float, keywords: Sequence[str] = ()) -> Tuple[Optional[List[Criterion]], List[str], bool]:
    """The teacher's scheme → (criteria adding up to `total`, warnings, has_unread_marks).

    criteria is None when the scheme gives no split (only instructions like "accept any
    correct example"), or when it has marks this reader can't place — has_unread_marks
    then tells the caller to ask the model."""
    s = _normalise_scheme(scheme)
    if not s or total <= 0:
        return None, [], False
    warnings: List[str] = []
    choices = _alternatives(s)
    chosen = _choice_rules(choices, total) if choices else None
    if chosen is not None and not chosen:
        # "(A) 1 for X + 1 for Y; (B) 2 for Z": the student answers one choice, and the choices
        # are marked differently. The scheme goes to the model as it is.
        return None, ["The marking scheme marks the choices (A) / (B) differently; the part is marked as a whole, "
                      "with the scheme given to the AI."], False
    if chosen:
        rules, unread = chosen, False
    else:
        rules, unread = _read_rules(s)
    if unread or not rules:
        return None, [], unread
    unit = scheme_unit(scheme)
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
    open_each: List[_Rule] = []      # "1 mark each point" with no count: takes what is left
    for r in rules:
        if r.each:
            if r.count is None and not (r.kind == "keyword" and kws):
                open_each.append(r)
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
    if len(open_each) > 1 and left > 0:
        # "½ each electrode reaction, ½ each advantage": the marks left are shared equally.
        share = round(left / len(open_each), 4)
        counts = [share / r.value if r.value > 0 else 0.0 for r in open_each]
        if not all(n >= 1 - 1e-6 and abs(n - round(n)) < 1e-6 for n in counts):
            return None, [], True
        for r, n in zip(open_each, counts):
            criteria.append(Criterion("", r.kind if r.kind != "keyword" else "point", r.label, share, [], int(round(n)), r.value))
        criteria[-1].marks = round(criteria[-1].marks + left - share * len(open_each), 4)
        left = 0.0
    elif open_each and left > 0:
        one = open_each[0]
        n = int(round(left / one.value)) if one.value > 0 else 0
        if n >= 1 and abs(n * one.value - left) < 1e-6:
            criteria.append(Criterion("", one.kind if one.kind != "keyword" else "point",
                                      one.label, round(left, 4), [], n, one.value))
            left = 0.0
        else:
            criteria.append(Criterion("", "point", one.label, round(left, 4), [], max(n, 1), one.value))
            warnings.append(f"\"{one.value:g} mark each\" does not divide the remaining {left:g} marks evenly.")
            left = 0.0
    elif open_each and left <= 0:
        warnings.append(f"\"{open_each[0].value:g} mark each\" has no marks left to share.")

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
    # Formulas in one notation first (science_text): "\text{H}_2\text{O}", "H₂O" and "H2O" are
    # one key term, "0·2" is "0.2", "\lambda" is "λ".
    text = ps.fold_arabic(st.plain_science(text or "")).lower()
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
