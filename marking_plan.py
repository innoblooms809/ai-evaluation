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
    • a question that asks for more than one thing             → a criterion for each (question_plan):
          "What is biodiversity? Write any four steps to conserve it."  (3)   definition 1 + 4 × ½
          "State the difference between X and Y."                       (2)   2 differences × 1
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
from functools import lru_cache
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
    step: float = 0.0       # marks go in these steps (0: one term / point, else the plan's unit)
    names: List[str] = field(default_factory=list)      # the model answer's own list of names for this line
    pairs: bool = False     # the items are differences: each has two sides

    def describe(self) -> str:
        """The criterion as the model reads it."""
        if self.kind == "keyword":
            if self.pick and len(self.keywords) > 1:
                return f"Any {self.pick} of these key terms ({self.per:g} each): {', '.join(self.keywords)}"
            return f"Uses the key term \"{self.keywords[0] if self.keywords else self.label}\" (or the same idea in other words)"
        if self.kind in ("point", "diagram") and self.pick:
            return f"{self.label}: {self.per:g} for each correct one, up to {self.pick}"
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
_FIGURE = r"(?:diagrams?|figures?|maps?|graphs?|pictures?|photos?|photographs?|images?|illustrations?)"
_READ_FIGURE_RE = re.compile(
    rf"\b(?:given|following|above|below|adjoining|shown)\s+(?:{_FIGURE}|symbols?|signs?|logos?|emblems?|icons?)\b"
    rf"|\b{_FIGURE}\s+(?:given|shown|above|below)\b"
    rf"|\b(?:study|observe|look\s+at|refer\s+to|from|in)\s+the\s+(?:given\s+|following\s+)?{_FIGURE}\b"
    r"|\bmarked\s+(?:as\s+)?[A-H]\b|\blabell?ed\s+(?:as\s+)?[A-H]\b",
    re.IGNORECASE,
)
_INDIC_FIGURE_RE = re.compile(r"(?:दिए\s+गए|दिये\s+गये|निम्न(?:लिखित)?|नीचे\s+दिए|खालील|दिलेल्या)\s+(?:चित्र|आरेख|आकृति|आकृती|नक्शे|मानचित्र)"
                              r"|(?:चित्र|आकृति|आकृती)\S*\s+(?:को\s+)?(?:देख|निरीक्षण)|(?:الشكل|الصورة|الرسم)\s+(?:المقابل|التالي|المجاور|الآتي|أدناه|الموضح)")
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


def shows_picture(question_text: str) -> bool:
    """The question is about a printed picture ("Observe the picture …", "Identify the symbols")."""
    return bool(_READ_FIGURE_RE.search(question_text or "") or _INDIC_FIGURE_RE.search(question_text or ""))


# "Complete the following chart", "Complete the table": every blank is asked for.
_COMPLETE_RE = re.compile(
    r"\bcomplete\b[^.?!\n]{0,60}?\b(?:(?:flow\s*-?\s*)?chart|table|tree|web|cycle|series|diagram|figure|network|(?:concept|mind)\s+map)\b"
    r"|\bfill\s+(?:in\s+|up\s+)?(?:the\s+)?(?:\w+\s+)?(?:table|(?:flow\s*-?\s*)?chart)\b"
    r"|(?:तालिका|सारणी|तक्ता|ओघतक्ता|चार्ट|आरेख|आकृती)\s+(?:को\s+)?(?:पूर्ण|पूरा|पूरी|पुरा)|أكمل\s+(?:الجدول|المخطط|الشكل|الخريطة)", re.IGNORECASE)


def asks_to_complete(question_text: str) -> bool:
    """The question is a printed chart or table with blanks to fill in."""
    return bool(_COMPLETE_RE.search(question_text or ""))


# "What will you do? Your friend is under stress.": the model answer has only some of the good ideas.
_OWN_IDEA_RE = re.compile(
    r"^\W*suggest\b|\bwhat\s+(?:will|would|should|can|could)\s+you\s+(?:do|say|suggest|advise)\b|\bhow\s+(?:will|would)\s+you\s+(?:help|convince|react|behave|deal|solve|protect|save)\b"
    r"|\bwhat\s+do\s+you\s+think\b|\b(?:in\s+)?your\s+(?:own\s+)?(?:opinion|views?)\b"
    r"|आप\s+क्या\s+(?:करेंगे|करोगे|करेंगी)|तुम\s+क्या\s+करोगे|आपके\s+विचार|तुम्ही\s+काय\s+कराल|तुमचे\s+मत|ماذا\s+(?:ستفعل|تفعل)|(?:ما\s+)?رأيك", re.IGNORECASE)


def asks_own_idea(question_text: str) -> bool:
    """The question asks what the student would do or thinks: other good ideas than the model answer's are right too."""
    return bool(_OWN_IDEA_RE.search(question_text or ""))


# A language exercise: the exact words are the answer ("Change the voice", "Correct the sentence").
_EXACT_WORDS_RE = re.compile(
    r"\b(?:active|passive)\s+voice\b|\bchange\s+the\s+(?:voice|tense|number|gender)\b|\b(?:in)?direct\s+(?:speech|narration)\b|\breported\s+speech\b"
    r"|\b(?:re-?write|transform|correct|combine|join|punctuate)\s+(?:the\s+|these\s+|this\s+)?(?:following\s+)?(?:pairs?\s+of\s+)?(?:incorrect\s+)?(?:sentences?|errors?|mistakes?|spellings?)\b"
    r"|\bquestion\s+tags?\b|\b(?:correct|proper|right)\s+(?:form|tense|article|preposition)\b|\bdegrees?\s+of\s+comparison\b|^\W*translate\b"
    r"|वाच्य|(?:वाक्य|वाक्यों|वाक्ये)\s*(?:को|का|में)?\s*(?:शुद्ध|बदल|रूपांतर)|शुद्ध\s+(?:कीजिए|करके|करा|रूप)|(?:काल|काळ|वचन|लिंग)\s*(?:बदल|परिवर्तन)|संधि\s*-?\s*विच्छेद|समास\s*-?\s*विग्रह"
    r"|^\W*(?:अनुवाद|भाषांतर)|(?<!\w)(?:أعرب|اعرب|ترجم|صحح|صوب|اضبط)(?!\w)|للمجهول", re.IGNORECASE)


def asks_exact_words(question_text: str) -> bool:
    """One word more or less is the mistake: "Change the voice", "Correct the sentence"."""
    return bool(_EXACT_WORDS_RE.search(question_text or ""))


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
    r"|steps?|features?|uses?|functions?|advantages?|disadvantages?|characteristics?|properties|labels?|parts?"
    r"|blanks?|gaps?|boxes|entries|items?|facts?|names?|causes?|effects?|errors?|corrections?|sentences?)\b",
    re.IGNORECASE)
# "½ for each of the 6 empty boxes": whatever is counted there.
_EACH_OF_N_RE = re.compile(r"\b(?:each|every)\s+(?:one\s+)?of\s+(?:the\s+|these\s+|any\s+)*(\d+)\s+([^\W\d_][^\d,;:.()]*)", re.IGNORECASE)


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
    if len(_LONE_NUM_RE.findall(piece)) < 2 or _times_rule(piece):
        return [piece]
    if _EACH_RE.search(piece):
        # "1 for the outline and 1 per correct label": two rules, each with marks of its own.
        # "1 mark each for name and function" is one.
        bits = _AND_RE.split(piece)
        parts = [bits[0]]
        for joint, bit in zip(bits[1::2], bits[2::2]):
            if _STARTS_WITH_MARKS_RE.match(bit) and _states_marks(bit) and _states_marks(parts[-1]):
                parts.append(bit)
            else:
                parts[-1] = f"{parts[-1]}{joint}{bit}"
        return [p.strip() for p in parts if p.strip()]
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
    if not item or re.fullmatch(r"(?:points?|marks?|one|item|(?:(?:of|the|these|any|all)\s*)+)", item, re.IGNORECASE):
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
        counted = _EACH_OF_N_RE.search(seg) or _COUNT_ITEMS_RE.search(seg)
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
#  What the question asks for, one line of the plan each (the teacher gave no split)
# ═══════════════════════════════════════════════════════════════════════════════

_ASK_VERB = (r"(?:give|write|state|list|name|mention|enlist|enumerate|suggest|cite|identify|define|explain|describe|discuss"
             r"|differentiate|distinguish|compare|contrast|justify|elaborate|classify|outline|summari[sz]e)")
_ASK_WH = r"(?:what|which|who|whom|whose|why|how|when|where)"
_ASK_START_RE = re.compile(rf"^\W*(?:(?:also|then|briefly|hence|now|please)\s+)*(?:{_ASK_VERB}|{_ASK_WH})\b", re.IGNORECASE)
# Hindi / Marathi: the verb ends the clause. Arabic: the clause starts with it.
_ASK_INDIC_RE = re.compile(
    r"क्या|क्यों|कैसे|कौन|किस|किन्हीं|लिखिए|लिखो|लिखें|बताइए|बताओ|बताएँ|दीजिए|समझाइए|समझाओ|वर्णन|परिभाषा|परिभाषित|अंतर|स्पष्ट\s*कीजिए"
    r"|काय|का\s*\?|कसे|कोण|लिहा|सांगा|द्या|फरक|स्पष्ट\s*करा|व्याख्या")
_ASK_ARABIC_RE = re.compile(r"(?:^|\s)و?(?:عرف|عرّف|اذكر|أذكر|اكتب|عدد|عدّد|اشرح|وضح|وضّح|علل|علّل|قارن|ما|ماذا|لماذا|كيف|من|متى|أين)(?=\s)")
_CLAUSE_END_RE = re.compile(r"(?<=[?;।؟؛])\s*|(?<=[^\W\d_)\]]\.)\s+(?=[A-Z(]|[^\x00-\x7f])|\n+")
_CLAUSE_JOINT_RE = re.compile(
    rf",?\s+(?:and|also|then|&)\s+(?=(?:(?:also|then|hence|briefly)\s+)?(?:{_ASK_VERB}|{_ASK_WH})\b)"
    r"|(?<=लिखिए|दीजिए)\s+(?:और|तथा|एवं|व)\s+|(?<=बताइए|कीजिए)\s+(?:और|तथा|एवं|व)\s+|(?<=समझाइए)\s+(?:और|तथा|एवं|व)\s+"
    r"|(?<=लिहा|द्या)\s+(?:आणि|व)\s+|(?<=सांगा)\s+(?:आणि|व)\s+"
    r"|\s+(?=و(?:عرف|عرّف|اذكر|أذكر|اكتب|عدد|عدّد|اشرح|وضح|وضّح|علل|علّل|قارن|ما|لماذا|كيف)\s)", re.IGNORECASE)
_ASK_NUMBER_WORDS = {
    **{w: n for w, n in _WORD_NUMBERS.items() if w.isascii()}, "दो": 2, "दोन": 2, "तीन": 3, "चार": 4, "पाँच": 5, "पांच": 5, "पाच": 5,
    "छह": 6, "सहा": 6, "ثلاثة": 3, "ثلاث": 3, "أربعة": 4, "أربع": 4, "خمسة": 5, "خمس": 5, "ستة": 6, "ست": 6,
}
_ASK_NUMBER = "|".join(sorted(map(re.escape, _ASK_NUMBER_WORDS), key=len, reverse=True))
# "any four steps", "give two reasons", "name its two types", "what are the three states": how many are asked for.
# Not "why do two objects attract": the number has to be what is asked.
_ASK_COUNT_RE = re.compile(
    rf"\bany\s+(?P<a>{_ASK_NUMBER}|\d{{1,2}})\b"
    rf"|\b(?:{_ASK_VERB}|down|(?:what|which)\s+are)\s+(?:(?:the|its|their|his|her|these|at\s+least|atleast|only|names?|of|down|down\s+the|me)\s+)*"
    rf"(?P<b>{_ASK_NUMBER}|\d{{1,2}})\s+(?=[^\W\d_])"
    rf"|(?:कोई\s*(?:भी|सी)?|किन्हीं|कोणतेही|कोणत्याही|कोणतीही|أي)\s*(?P<c>{_ASK_NUMBER}|\d{{1,2}})(?!\w)"
    rf"|(?<!\w)(?P<d>{_ASK_NUMBER}|\d{{1,2}})\s+(?:उदाहरण|कारण|उपाय|लाभ|उपयोग|अंतर|विशेषता|गुण|नाम|फायदे|उपयोग|वैशिष्ट्य"
    r"|أمثلة|أسباب|فوائد|خصائص|استخدامات|فروق|خطوات|أنواع)", re.IGNORECASE)
# "two" as the ending of an Arabic word: "اذكر مرحلتين", "مثالين".
_ARABIC_DUAL_RE = re.compile(r"(?:^|\s)(?:مثالين|سببين|فرقين|استخدامين|نوعين|عاملين|شرطين|عنصرين|مصدرين|قسمين|جزأين|جزئين|هدفين|حلين|دليلين|أثرين|مظهرين|اسمين|عضوين|مرضين|اقتراحين)(?!\w)"
                             r"|(?:اذكر|أذكر|اكتب|عدد|عدّد|هات|أعط|اعط|سم|سمّ|حدد|اقترح)\s+(?!ال)[^\W\d_]{2,}تين(?!\w)")
# "in two sentences", "any two questions", "with two examples" (the explanation counts too).
_COUNTS_NOTHING_RE = re.compile(r"^\s*(?:(?:sub\s*-?\s*)?(?:questions?|parts?|bits?)|marks?|sentences?|lines?|words?|paragraphs?|pages?|m"
                                r"|(?:of|from)\s+(?:the\s+following|these|those))\b", re.IGNORECASE)
_WITH_N_RE = re.compile(rf"\b(?:with|using)\s+(?:the\s+help\s+of\s+)?(?:any\s+|at\s+least\s+)?(?:{_ASK_NUMBER}|\d{{1,2}})\b", re.IGNORECASE)
# "any five features and two limits": a second number is a second list.
_SECOND_COUNT_RE = re.compile(rf"\s+and\s+(?:any\s+)?(?P<n>{_ASK_NUMBER}|\d{{1,2}})\s+(?=[^\W\d_])", re.IGNORECASE)
# "Why did the strike fail? Give any three reasons.": the second sentence only says how many.
_HOW_MANY_RE = re.compile(
    rf"^\W*(?:{_ASK_VERB}\s+)?(?:any\s+|at\s+least\s+|only\s+)*(?:{_ASK_NUMBER}|\d{{1,2}})\s*(?:of\s+(?:them|these)\b\s*)?"
    r"(?:(?:main|important|major|different|such|suitable|valid)\s+)*(?:reasons?|causes?|points?|factors?|ways?|steps?|measures?|methods?)?"
    r"(?:\s+(?:for|in\s+support\s+of|to\s+support)\s+(?:your|the|this|it)\b[\w\s]{0,20})?\W*$"
    rf"|^\W*(?:इसके\s+|याची\s+)?(?:(?:कोई|किन्हीं|कोणतीही|कोणतेही)\s*(?:भी\s*)?)?(?:{_ASK_NUMBER}|\d{{1,2}})\s+(?:मुख्य\s+|प्रमुख\s+)?(?:कारण|कारणे|बिंदु|मुद्दे|उपाय|तरीके|मार्ग)\s*\S*\W*$"
    rf"|^\W*(?:اذكر|أذكر|اكتب|عدد|عدّد)\s+(?:{_ASK_NUMBER}|\d{{1,2}})\s+(?:أسباب|طرق|نقاط|عوامل|خطوات)\W*$", re.IGNORECASE)
# "Explain how a dam is useful. Give any three uses.": the same thing twice. Not "How does a magnet work? Give two uses."
_USES_RE = re.compile(rf"^\W*(?:{_ASK_VERB}\s+)?(?:any\s+|at\s+least\s+)*(?:{_ASK_NUMBER}|\d{{1,2}})\s+(?:of\s+its\s+)?(?:uses|advantages|benefits|points)\W*$", re.IGNORECASE)
_USEFUL_RE = re.compile(r"\b(?:useful(?:ness)?|uses|used|importan(?:t|ce)|benefits?|beneficial|advantages?)\b", re.IGNORECASE)
# … of what the sentence before asks: reasons, ways, effects. Not "Which gas …? Give two reasons."
_ASKS_SEVERAL_RE = re.compile(r"\b(?:why|how|reasons?|causes?|effects?|(?:what|which)\s+are)\b|क्यों|कैसे|कारण|प्रभाव|कसे|का\s*\?|لماذا|كيف|أسباب", re.IGNORECASE)
_DEFINE_RE = re.compile(
    r"^\W*(?:define\b|what\s+(?:is|are)\s+(?:meant\s+by\b|(?:an?\s+)?[\w'’\-]+(?:\s+[\w'’\-]+){0,2}\s*\??\s*$)"
    r"|what\s+do\s+you\s+(?:mean|understand)\s+by\b|(?:give|write|state)\s+the\s+(?:meaning|definition)\b)"
    r"|परिभाषा|परिभाषित|म्हणजे\s*काय|व्याख्या|^\W*(?:عرف|عرّف)(?=\s)", re.IGNORECASE)
_WHAT_IS_THE_RE = re.compile(r"^\W*what\s+(?:is|are)\s+(?:the|your|its|their|this|that|these|those|he|she|it|they|his|her)\b", re.IGNORECASE)
_DIFFERENCE_RE = re.compile(r"\bdifferences?\b|\bdifferentiate\b|\bdistinguish\b|अंतर|फरक|قارن|الفرق|فروق", re.IGNORECASE)
# One piece of writing, or one side of a choice: not several things asked.
_ONE_PIECE_RE = re.compile(
    r"\b(?:letter|essay|paragraph|story|speech|article|notice|application|e-?mail|dialogue|diary|poem|report|debate|composition"
    r"|précis|precis|advertisement|poster|invitation|message|summary)\b"
    r"|पत्र|निबंध|अनुच्छेद|कहानी|कथा|भाषण|सूचना\s*लेखन|مقال|رسالة|قصة|خطبة", re.IGNORECASE)
_CHOICE_IN_TEXT_RE = re.compile(r"\bOR\b|(?i:\beither\b|\bany\s+(?:one|two|three|four|\d)\s+of\s+the\s+following\b|अथवा|किंवा)")
_MARKS_PER_ASK_RE = re.compile(rf"[(\[]\s*({_NUM}(?:\s*\+\s*{_NUM})+)\s*(?:=\s*{_NUM}\s*)?(?:{_MARK_WORDS})?\s*[)\]]", re.IGNORECASE)
# Types whose marks go by other rules (steps of a calculation, one objective answer).
_NOT_SPLIT_TYPES = {"numerical", "code", "mcq", "assertion_reason", "true_false", "fill_in_the_blank", "match"}


@dataclass
class Ask:
    """One thing a question asks for: "Define osmosis", "give any two examples" (count 2)."""
    text: str
    count: int = 1
    definition: bool = False
    difference: bool = False


def question_asks(question_text: str, of_group: bool = False) -> List[Ask]:
    """What a question asks for, in its order: "What is biodiversity? Write any four steps to
    conserve it." → the definition, then 4 steps. Sentences that ask nothing are left out.
    `of_group`: the text stands over several parts, where "(any three)" is a choice of parts."""
    def number(word: str) -> int:
        return int(word) if word.isdigit() else _ASK_NUMBER_WORDS.get(word.lower(), 1)

    text = re.sub(r"[ \t]+", " ", unicodedata.normalize("NFC", question_text or "")).strip()
    asks: List[Ask] = []
    for sentence in _CLAUSE_END_RE.split(text):
        for clause in _CLAUSE_JOINT_RE.split(sentence or ""):
            clause = (clause or "").strip()
            asking = (_ASK_START_RE.match(clause) or clause.endswith(("?", "؟")) or _ASK_INDIC_RE.search(clause)
                      or _ASK_ARABIC_RE.search(clause))
            if not asking or len(re.findall(r"[^\W\d_]", clause)) < 4:
                continue
            count, second = 1, None
            m = _ASK_COUNT_RE.search(clause)
            tail = clause[m.end():] if m else ""
            if m and not _COUNTS_NOTHING_RE.match(tail) and not _WITH_N_RE.search(clause) \
                    and not (of_group and not re.match(r"\s*[^\W\d_]", tail)):
                count = number(next(g for g in m.groups() if g))
                second = _SECOND_COUNT_RE.search(clause, m.end())
            elif _ARABIC_DUAL_RE.search(clause):
                count = 2
            first = clause[:second.start()] if second else clause
            asks.append(Ask(first, max(count, 1), bool(_DEFINE_RE.search(clause)) and not _WHAT_IS_THE_RE.match(clause),
                            bool(_DIFFERENCE_RE.search(clause))))
            if second:
                asks.append(Ask(clause[second.start("n"):], max(number(second.group("n")), 1)))
    joined: List[Ask] = []
    for a in asks:
        before = joined[-1] if joined else None
        if (before and a.count > 1 and before.count == 1 and not before.definition
                and (_HOW_MANY_RE.match(a.text) and _ASKS_SEVERAL_RE.search(before.text)
                     or _USES_RE.match(a.text) and _USEFUL_RE.search(before.text))):
            joined[-1] = Ask(f"{before.text} {a.text}", a.count, False, before.difference or a.difference)
        else:
            joined.append(a)
    asks = joined
    # "Identify me / Who am I? … Who am I?": asked twice, one thing.
    def plain(a: Ask) -> str:
        return re.sub(r"\W+", " ", a.text).strip().lower()
    return [a for i, a in enumerate(asks)
            if not any(plain(a) in plain(b) and (len(plain(b)) > len(plain(a)) or j < i) for j, b in enumerate(asks) if j != i)]


def one_piece_of_writing(question_text: str) -> bool:
    """A letter, an essay, a story …: marked as one piece of writing, not point by point."""
    return bool(_ONE_PIECE_RE.search(question_text or ""))


def _share_asks(asks: List[Ask], total: float, unit: float) -> Optional[List[Tuple[float, float]]]:
    """(marks, marks per item) for each ask, or None when the part's marks can't be shared in
    steps of `unit`. An item of a list gets a round mark (1, ½, 2 …); a definition next to
    something longer gets 1."""
    def steps(v: float) -> bool:
        return v >= unit - 1e-9 and abs(v / unit - round(v / unit)) < 1e-6

    items = sum(a.count for a in asks if a.count > 1)
    plain = [a for a in asks if a.count == 1]
    if not items:
        if len(plain) > 1 and total >= 3 and 0 < sum(a.definition for a in plain) < len(plain):
            d = 1.0 if total < 8 else 2.0
            rest = [a for a in plain if not a.definition]
            left = total - d * (len(plain) - len(rest))
            shares = iter(split_marks(left, len(rest), unit)) if left >= unit * len(rest) - 1e-9 else None
            out = [(d, 0.0) if a.definition else (next(shares), 0.0) for a in plain] if shares else []
        else:
            out = [(v, 0.0) for v in split_marks(total, len(plain), unit)]
        return out if out and all(steps(v) for v, _ in out) else None
    if not plain:
        per = total / items
        return [(round(per * a.count, 2), per) for a in asks] if steps(per) else None
    for per in (1.0, 0.5, 2.0, 1.5, 3.0, 2.5):
        left = total - per * items
        if left < unit * len(plain) - 1e-9 or left > max(2.0 * len(plain), total / 2) + 1e-9:
            continue
        shares = split_marks(left, len(plain), unit)
        if all(steps(v) for v in shares):
            it = iter(shares)
            return [(round(per * a.count, 2), per) if a.count > 1 else (next(it), 0.0) for a in asks]
    return None


def question_plan(total: float, qtype: str, asks_text: str, unit: float = DEFAULT_UNIT,
                  of_group: bool = False, model_answer: str = "") -> Optional[List[Criterion]]:
    """The part's criteria from what its question asks, or None when it asks for one thing only
    (or its marks can't be shared): it is then marked as a whole.

        "What is biodiversity? Write any four steps to conserve it."  (3)   definition 1 + 4 × ½
        "Define GM crops and give any two examples."                  (2)   definition 1 + 2 × ½
        "Write the names of any two vestigial organs."                (1)   2 × ½
        "State the difference between X and Y."                       (2)   2 differences × 1"""
    if qtype in _NOT_SPLIT_TYPES or total < 2 * unit or _ONE_PIECE_RE.search(asks_text or "") \
            or _CHOICE_IN_TEXT_RE.search(asks_text or "") or st.is_calculation(asks_text or ""):
        return None
    asks = question_asks(asks_text, of_group)
    if not asks or len(asks) > 6:
        return None
    if len(asks) == 1 and asks[0].count == 1:
        if asks[0].difference and total >= 2 and float(total).is_integer() and total <= 6:
            asks[0].count = int(total)
        else:
            return None
    shares = None
    written = _MARKS_PER_ASK_RE.search(asks_text)        # "(1 + 2)" after the question
    if written:
        given = [float(x) for x in re.findall(_NUM, written.group(1))]
        if len(given) == len(asks) and abs(sum(given) - total) < 0.01:
            shares = [(v, v / a.count if a.count > 1 else 0.0) for v, a in zip(given, asks)]
    shares = shares or _share_asks(asks, total, unit)
    if not shares:
        return None
    out = []
    for a, (marks, per) in zip(asks, shares):
        label = _MARKS_PER_ASK_RE.sub(" ", a.text)
        label = re.sub(r"\s+", " ", label).strip(" .;:-–।")
        label = label if len(label) <= 160 else label[:157].rstrip() + "…"
        label = label[:1].upper() + label[1:]
        out.append(Criterion("", "point", label, round(marks, 2), [], a.count if a.count > 1 else 0,
                             round(per, 4) if a.count > 1 else 0.0, step=unit, pairs=a.difference and a.count > 1))
    counted = [c for c in out if c.pick]
    if len(counted) == 1 and not counted[0].pairs:
        # "Write any two vestigial organs", model answer "Appendix, tail bone, ear muscles": code
        # finds these names in an answer.
        counted[0].names = listed_names(model_answer)
    return _renumber(out)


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
                 diagram_share_in_diagram_question: float = DIAGRAM_SHARE_IN_DIAGRAM_QUESTION,
                 group_text: str = "", model_answer: str = "") -> MarkingPlan:
    """The plan when the teacher gave no split (see the module docstring). `group_text`: the
    instruction over the part when that says what is asked ("Write one characteristic of each")."""
    drawing = needs_drawing(qtype, question_text)
    writing = asks_writing(question_text)
    if drawing and not writing:
        criteria = diagram_criteria(total, question_text, unit)
    elif drawing and writing and total >= 2 * unit:
        share = diagram_share_in_diagram_question if qtype == "diagram" else diagram_share_with_writing
        d = min(max(round_to_unit(total * share, unit), unit), round(total - unit, 2))
        criteria = diagram_criteria(d, question_text, unit) + [Criterion("", "overall", "Written answer", round(total - d, 2))]
    else:
        criteria = (question_plan(total, qtype, group_text or question_text, unit, bool(group_text), model_answer)
                    or [Criterion("", "overall", "Overall answer", total)])
    return MarkingPlan(total=total, criteria=_renumber(criteria), source="default", unit=unit)


def build_plan(total: float, qtype: str, question_text: str, scheme: str = "",
               keywords: Sequence[str] = (), keywords_score: bool = False,
               diagram_share_with_writing: float = DIAGRAM_SHARE_WITH_WRITING,
               diagram_share_in_diagram_question: float = DIAGRAM_SHARE_IN_DIAGRAM_QUESTION,
               group_text: str = "", model_answer: str = "") -> MarkingPlan:
    """The part's plan: from its own marking scheme when that gives a split, else the defaults.

    `keywords_score`: the teacher wants marks per keyword even though the scheme doesn't
    say so (not used by the website today; partners may send it)."""
    total = float(total or 0.0)
    unit = scheme_unit(scheme) if scheme else DEFAULT_UNIT
    if scheme and scheme.strip():
        criteria, warnings, unread = read_scheme(scheme, total, keywords)
        if criteria:
            if (any(c.kind == "diagram" for c in criteria) and needs_drawing(qtype, question_text)
                    and not asks_writing(question_text)):
                # "Sketch and label": a scheme's "1 for a recognisable outline" is about the drawing.
                for c in criteria:
                    c.kind = "diagram" if c.kind in ("point", "overall") else c.kind
            return MarkingPlan(total=total, criteria=criteria, source="teacher", unit=unit,
                               scheme_text=scheme.strip(), warnings=warnings)
        plan = default_plan(total, qtype, question_text, unit, diagram_share_with_writing, diagram_share_in_diagram_question,
                            group_text, model_answer)
        plan.scheme_text = scheme.strip()
        plan.needs_model_read = unread
        plan.warnings.extend(warnings)
        return plan
    plan = default_plan(total, qtype, question_text, unit, diagram_share_with_writing, diagram_share_in_diagram_question,
                            group_text, model_answer)
    if keywords_score and keywords:
        criteria, _, _ = read_scheme("keywords 1 mark each", total, keywords)
        if criteria:
            plan.criteria, plan.source = criteria, "teacher"
    return plan


# ═══════════════════════════════════════════════════════════════════════════════
#  Keywords
# ═══════════════════════════════════════════════════════════════════════════════

# Words that turn a term round, and school terms that are nearly written the same and mean something
# else (by their beginnings; "/" = the same term, Indic ones without vowel signs).
_NEGATIVE_PREFIXES = ("an", "a", "un", "in", "im", "non", "dis", "anti", "ir", "il", "mal", "de", "अन", "अ", "गर", "لا")
_LOOK_ALIKES = [[tuple(term.split("/")) for term in group.split()] for group in (
    "reflect refract diffract", "convect conduct", "absor adsor", "isotop isoton isobar isomer isotherm", "neuron neutron", "proton photon",
    "electron electrod electroly", "amplitud altitud attitud latitud longitud", "hexagon heptagon", "stalact stalagm", "mitos/mitot meios/meiot",
    "chloropl chromopl leucopl", "chromatin chromatid chromosom", "nucleu nucleol", "nucleot nucleos", "adenin adenos", "thymin thiamin",
    "ureter urethr", "arteriol artery/arter", "glycog glucag", "pollin pollut", "preposit proposit", "simil smil", "genotyp phenotyp", "afferent efferent",
    "immigra emigra", "inspirat expirat", "inhal exhal", "import importan export", "inflat deflat", "acceler deceler", "anabol catabol", "anod cathod", "anion cation",
    "induct conduct", "autotroph heterotroph", "prokaryot eukaryot", "monocot dicot", "haploid diploid", "concav convex", "digest ingest egest",
    "fission fusion", "molal molar", "momentum moment", "inertia inert", "friction fraction reaction refraction", "radiu radium",
    "meteorit meteoroid meteor", "equator equation", "insulin inulin", "secretion section", "organ organic organis", "carbon carbonat", "general generat",
    "plant planet", "heat heart", "power powder", "light lightn", "weather whether", "party parity", "plain plane",
    "metal mental", "moral mortal", "solute solution solvent",
    "परवरत अपवरत ववरत", "समयगम वषमयगम", "परकरय यकरय")]
# "hypotonic" / "hypertonic": the same word behind another beginning.
_OTHER_BEGINNINGS = [group.split() for group in ("hypo hyper", "exo endo ecto meso", "inter intra", "micro macro", "homo hetero", "mono di tri poly")]
# "nitrate" / "nitrite", "ethane" / "ethene", "amylase" / "amylose", "ferrous" / "ferric".
_CHEMICAL_RE = re.compile(r"(\w*(?:meth|eth|prop|but|pent|hex|alk|benz|nitr|sul(?:ph|f)|phosph|chlor|brom|iod|fluor|carbon|ferr|cupr|mercur"
                          r"|amyl|lact|malt|sucr|cellul|prote|lip))(anol|anal|an|en|yn|ol|al|at|it|id|in|ic|ou|as|os|yl)e?s?$")
_FIRST_SOUNDS = ((re.compile(r"^(?:cn|pn|ps|pt|mn|gn|kn|wr)"), lambda m: m.group(0)[1]), (re.compile(r"^(?:ph|f)"), "p"), (re.compile(r"^c(?=[eiy])"), "s"),
                 (re.compile(r"^[cq]"), "k"), (re.compile(r"^x"), "z"), (re.compile(r"^g(?=[eiy])"), "j"))


def _first_sound(word: str) -> str:
    for pattern, sound in _FIRST_SOUNDS:
        word = pattern.sub(sound, word)
    return word[:1]


def other_term(a: str, b: str) -> bool:
    """Two words of which one is no spelling mistake of the other, however alike they look: two terms
    that are easily confused, or two that begin with another letter and sound ("water" / "matter")."""
    return a != b and (confusable(a, b) or a.isascii() and b.isascii() and a[:1] != b[:1] and _first_sound(a) != _first_sound(b))


@lru_cache(maxsize=100000)
def confusable(a: str, b: str) -> bool:
    """Two school terms that look alike and mean something else, often the opposite: "aerobic" /
    "anaerobic", "mitosis" / "meiosis", "nitrate" / "nitrite", "genotype" / "phenotype"."""
    longer, shorter = (a, b) if len(a) >= len(b) else (b, a)
    if a == b or not shorter:
        return False
    if longer[:2] != shorter[:2]:
        for prefix in _NEGATIVE_PREFIXES:
            if longer.startswith(prefix) and difflib.SequenceMatcher(None, longer[len(prefix):], shorter, autojunk=False).ratio() >= 0.9:
                return True
    for group in _LOOK_ALIKES:
        mine, other = ([i for i, term in enumerate(group) if w.startswith(term)] for w in (a, b))
        if mine and other and mine != other:
            return True
    for group in _OTHER_BEGINNINGS:
        rest = [[w[len(p):] for p in group if w.startswith(p)] for w in (a, b)]
        if rest[0] and rest[1] and rest[0][0] and rest[1][0] and not (a.startswith(tuple(p for p in group if b.startswith(p)))) \
                and difflib.SequenceMatcher(None, rest[0][0], rest[1][0], autojunk=False).ratio() >= 0.8:
            return True
    ca, cb = _CHEMICAL_RE.fullmatch(a), _CHEMICAL_RE.fullmatch(b)
    return bool(ca and cb and ca.group(1) == cb.group(1) and ca.group(2) != cb.group(2))


def _kw_norm(text: str) -> str:
    # Formulas in one notation first (science_text): "\text{H}_2\text{O}", "H₂O" and "H2O" are
    # one key term, "0·2" is "0.2", "\lambda" is "λ". Indic words without their vowel signs, which
    # the OCR often gets wrong.
    text = ps.fold_arabic(st.plain_science(text or "")).lower()
    text = "".join(c for c in text if not "ऀ" <= c <= "ൿ" or not unicodedata.category(c).startswith("M"))
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _stem(word: str) -> str:
    if not word.isascii() or len(word) <= 4:
        return word
    for suffix in ("ies", "ing", "ed", "es", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def without_article(word: str) -> str:
    """An Arabic word without what is written onto its front ("الهواء" → "هواء")."""
    return re.sub(r"^(?:وال|بال|كال|فال|لل|ال|و|ب)(?=\S{3,})", "", word)


def keyword_found(keyword: str, answer: str) -> bool:
    """The key term is in the answer: the same words (any case, Arabic spelling variants,
    simple plural / -ed / -ing endings), or a near spelling of a long word ("chlorophyl") that is no
    other term ("anaerobic" for "aerobic")."""
    k, a = _kw_norm(keyword), _kw_norm(answer)
    if not k or not a:
        return False
    if re.search(rf"(?<!\w){re.escape(k)}(?!\w)", a):
        return True
    k_words = [without_article(_stem(w)) for w in k.split()]
    a_words = [without_article(_stem(w)) for w in a.split()]
    n = len(k_words)
    if n == 0 or len(a_words) < n:
        return False
    target = " ".join(k_words)
    for i in range(len(a_words) - n + 1):
        window = " ".join(a_words[i:i + n])
        if window == target:
            return True
        if (len(target) >= 5 and difflib.SequenceMatcher(None, window, target, autojunk=False).ratio() >= 0.86
                and not any(other_term(w, k) for w, k in zip(a_words[i:i + n], k_words))):
            return True
    return False


# A list entry's label: "ii)", "2.", "(b)", or a bullet at the start of a line.
_LIST_LABEL_RE = re.compile(r"(?:^|(?<=[\s:.;|,]))\(?(?:([ivx]{1,5})|(\d{1,2}))[.)]\s*(?=\S)|(?:^|(?<=[\s:;|]))\(?([a-h])\)\s*(?=\S)"
                            r"|(?:^|(?<=\n))[^\S\n]*(?:([a-h])\.|([•▪●*\-–]))\s+(?=\S)", re.IGNORECASE)
_ROMAN = ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii")
# One "i)" alone is a list of one entry, when it is no reference ("from equation (i)").
_REFERS_RE = re.compile(r"\b(?:equations?|eqn?s?|from|in|of|by|using|formula|steps?|reaction|law|fig(?:ure)?|case|part|section|table|and|with|see)\.?\s*$", re.IGNORECASE)
# What introduces a list: "Examples: BT cotton, golden rice", "e.g.", "Uses:", "उदाहरण:", "أمثلة:".
_LIST_LEAD = r"(?:\be\.?\s*g\b\.?|\b(?:uses?|examples?|ex|eg)\b\s*[:.\-–]?|\bfor\s+example\b|(?:उदाहरण|उदा\.?|उपयोग|उपाय)\s*[:.\-–]?|(?:أمثلة|مثل|مثال)\s*:?)"
# Words of a sentence: "Acids are sour, e.g. vinegar" is no list of names.
SENTENCE_WORD_RE = re.compile(r"\b(?:is|are|was|were|has|have|had|can|will|may|must|it|they|which|that|because|when|if|does|such\s+as|e\.?\s*g)\b|(?<!\S)(?:है|हैं|था|थे|आहे|आहेत)(?!\S)", re.IGNORECASE)
_LIST_LEAD_END_RE = re.compile(rf"{_LIST_LEAD}\s*[:.\-–]?\s*$", re.IGNORECASE)
_INLINE_LIST_RE = re.compile(rf"(?:^|(?<=[\s.;(,।])){_LIST_LEAD}\s*[:\-–,]?\s*(?P<names>[^.;।\n]+)[.;।)\s]*$", re.IGNORECASE)
# The last sentence is a heading with its list: "Types: physical weathering, chemical weathering."
_HEADED_LIST_RE = re.compile(r"(?:^|(?<=[.;।؟!?\n\"”]))\s*[^\s:.;,،।؟!?]+(?:\s+[^\s:.;,،।؟!?]+){0,2}\s*:\s*(?P<names>[^.;।:\n]+)[.;।)\s]*$")
_LISTED_MAX = 4           # the most words of an item of a list of names: "herbicide tolerant cotton plant"


def key_list(key: str) -> Tuple[str, List[str]]:
    """A model answer → (the text before its list, the items of the list): "… is called X. e.g.
    i) BT cotton ii) golden rice" → ("… is called X", ["BT cotton", "golden rice"]); "Rhizobium,
    Azotobacter, Nostoc" → ("", the three names). No list: (the text, [])."""
    text = re.sub(r"\[(?:diagram|image|figure)[^\]]*\]", " ", key or "", flags=re.IGNORECASE)
    marks = _list_labels(text)
    if marks:
        ends = [m.start() for m in marks[1:]] + [len(text)]
        items = [text[m.end():end].strip(" \t\n.;,|") for m, end in zip(marks, ends)]
        head = _LIST_LEAD_END_RE.sub("", text[:marks[0].start()].strip(" \n.;,:"))
        return head.strip(" \n.;,:\"“”"), [i for i in items if i]
    headed = _HEADED_LIST_RE.search(text.strip())
    names = _names_in(headed.group("names")) if headed else []
    if names:
        return text.strip()[:headed.start()].strip(" \n.;,:\"“”("), names
    names = _names_in(text)
    if names:
        return "", names
    inline = _INLINE_LIST_RE.search(text.strip())
    names = _names_in(inline.group("names")) if inline else []
    if names:
        return text.strip()[:inline.start()].strip(" \n.;,:\"“”("), names
    return text.strip(), []


def _list_labels(text: str) -> List["re.Match[str]"]:
    """The labels of a text's list: i) ii) …, 1. 2. …, (a) (b) …, or bullets; of the outer list when
    an entry has one of its own. [] when there is no list."""
    runs: Dict[str, List["re.Match[str]"]] = {}
    for m in _LIST_LABEL_RE.finditer(text):
        roman, digits, letter = m.group(1), m.group(2), m.group(3) or m.group(4)
        kind = "roman" if roman else "digit" if digits else "letter" if letter else "bullet"
        run = runs.setdefault(kind, [])
        number = ((_ROMAN.index(roman.lower()) + 1 if roman.lower() in _ROMAN else 0) if roman else int(digits) if digits
                  else ord(letter.lower()) - ord("a") + 1 if letter else len(run) + 1)
        if number == len(run) + 1:
            run.append(m)
    lists = [run for run in runs.values() if len(run) >= 2]
    if lists:
        return min(lists, key=lambda run: run[0].start())
    one = runs.get("roman") or []
    return one if one and text[:one[0].start()].strip() and not _REFERS_RE.search(text[:one[0].start()]) else []


def _names_in(text: str) -> List[str]:
    """"Rhizobium, Azotobacter and Nostoc" → the three names; [] when the text is no list of names."""
    names = [n.strip(" .\t\n") for n in re.split(r"[,;،\n]|\s+(?:and|&|और|तथा|व|आणि|و)\s+|\s+و(?=ال)", text)]
    names = [n for n in names if sum(ch.isalpha() for ch in n) >= 2]
    return names if len(names) >= 2 and all(len(n.split()) <= _LISTED_MAX and not SENTENCE_WORD_RE.search(n) for n in names) else []


def listed_names(key: str) -> List[str]:
    """The names a model answer lists ("Appendix, tail bone (coccyx), ear muscles"), when its list
    is one of names. Code can find a name in an answer; a sentence is for the model to judge."""
    _, items = key_list(key)
    if len(items) < 2 or any(len(re.sub(r"\([^)]*\)", " ", i).split()) > _LISTED_MAX for i in items):
        return []
    return items


def name_found(name: str, answer: str) -> bool:
    """A listed name is in the answer: the name, or the other name in its brackets ("tail bone (coccyx)")."""
    forms = [re.sub(r"\([^)]*\)", " ", name)] + re.findall(r"\(([^)]{3,})\)", name) + [f for f in re.split(r"\s*/\s*", name) if f != name]
    return any(keyword_found(f, answer) for f in forms if re.search(r"[^\W\d_]{3}", f))


def match_keywords(answer: str, keywords: Sequence[str]) -> Dict[str, bool]:
    return {k: keyword_found(k, answer) for k in keywords if k and k.strip()}


def names_award(criterion: Criterion, answer: str) -> Tuple[float, List[str], List[str]]:
    """(marks for the model answer's names found in the answer, names found, []) for a line that
    asks for a number of them. Other right examples are for the model to judge."""
    found = [n for n in criterion.names if name_found(n, answer)]
    return round(min(min(len(found), criterion.pick) * criterion.per, criterion.marks), 4), found, []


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
