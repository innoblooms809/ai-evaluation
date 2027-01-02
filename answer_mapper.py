"""answer_mapper.py — which question each line of an answer sheet answers, decided for the whole sheet at once.

The label reader (paper_structure.segment_answers) walks down the sheet and trusts each label it
meets. That is right while the labels are right. One label the OCR misread ("2" as "(a)", "4" as "9"),
one way of writing it does not know ("A]", "Q. No. 2") or one lost page sends everything after it to
the wrong question, and nothing later can correct it. Science 10 A, December 2026: more than half of
the marks lost on five sheets were lost there.

Here the labels are first written one way (student_labels), and the label reader's walk is only the
starting point. Every line is also scored against every part:

  meaning   the words the line shares with a question, its options and its model answer, each weighted
            by how few questions use it; near-spellings count ("Paripatus", "TadaPur")
  order     answers mostly follow the paper: the next part is likely, a jump back is not
  labels    "Q.3", "2) a)", "ii →" support every part they could name, not only one; how the student
            writes the number of a question ("Q.3" or "3.") is learnt from the sheet

and the best path through the whole sheet is chosen (Viterbi). Following the label reader is free;
leaving it costs DEPART once, so it is left only where the evidence is clearly against it. A clean
sheet is read exactly as before, and a wrong label is outvoted by the words under it.

THE MODEL ANSWER NEVER OVERRULES A LABEL. A wrong answer must not be pulled to the question whose model
answer it resembles. So its words count only for the parts the student's label could name, or where no
label was read: "2)" may be 2 (B)(2) or 3 (2), and "Sketch and label" has no word of its own to look
for. Against a label only the question paper's own words count (_allowed). Nothing here gives marks,
and MAPPER_USE_ANSWER_KEY=false leaves the model answers out altogether.

Nothing the student wrote is dropped: a line that belongs to no part is returned without one. A
placement that another part could claim almost as well, or that only the model answers decide, is
marked unsure, for the teacher to check.

Pure Python: no model, no network. Used by pipeline6.structured_answer_blocks (ANSWER_MAPPER).
"""

from __future__ import annotations

import difflib
import html
import math
import re
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import paper_structure as ps
import student_labels as sl

# ── What a piece of evidence is worth ─────────────────────────────────────────
# One unit is about one word that only one question uses.
LABEL_Q = 4.0              # "Q.3" and the part is in question 3 (and the same against every other question)
LABEL_EXACT = 2.0          # "2)" for part 2, "(b)" for part (b)
LABEL_CASE = 1.5           # "a)" for part (A)
LABEL_LOOSE = 0.6          # "ii)" for part 2: another numbering than the paper's
LABEL_BARE_MAIN = 1.4      # "3." may be question 3
LABEL_BARE_WORDED = 0.3    # … hardly, when this student writes "Q.3" for a question
LABEL_BARE_ONLY = 3.0      # … surely, when this student never does and it goes on with no list
LABEL_LOOKALIKE = 0.5      # "6)" for part (b): signs the OCR takes for each other
OWN_NAME = 1.5             # the line opens with the part's own name ("Hydra", "Stem cells")
LABEL_INLINE = 0.7         # a label in the middle of a line counts this share
NOT_FIRST = 0.35           # "Q.3" alone means its first part, less and less the later ones

SWITCH_LABEL = 0.8         # going to a part the label can name
SWITCH_OTHER_LABEL = 2.2   # … to a part it cannot name
SWITCH_NO_LABEL = 3.0      # … without any label
SWITCH_NEW_PAGE = 2.2      # … without a label, on the first line of a page
SWITCH_AFTER_LOST = 0.8    # … after a page the OCR lost: the last answer need not go on

OTHERS_LABEL = 0.6         # going on with a part under a line labelled as another part of its group
STEP_BACK = 1.6            # to an earlier part of the same question
SKIP_PART = 0.12           # for every part passed over (at most SKIP_MAX)
SKIP_MAX = 0.8
NEXT_QUESTION = 0.5        # to the next question; NEXT_FURTHER more for each one passed over
NEXT_FURTHER = 0.7
BACK_QUESTION = 2.6        # to an earlier question
AGAIN = 2.0                # to a part that is clearly answered somewhere else on the sheet
CLEARLY = 3.0              # … whose lines there say this much for it
NAMED_QUESTION = 0.25      # share of those three that stays when "Q.n" is written

TITLE = 1.2                # the line opens with the word that names the part ("Hydra", "Stem cells")
DRAWING = 1.5              # a drawing, for a part that asks for one
CHOICE = 0.8               # "(b)", "False": a choice, for a part that asks for one
OPTION = 2.5               # "(b) Hydrogen" where option (b) is Hydrogen
LONG_FOR_CHOICE = 2.5      # a paragraph cannot be the answer to a multiple-choice part
UNSURE_BELOW = 1.5         # another part is this close for one of its lines: the teacher is asked to check
DEPART = 3.0               # leaving the label reader's walk: about two words only one question uses
DEPART_NOWHERE = 1.0       # … for a line it put nowhere, or under a heading no part takes its answer from
GOES_ON = 2.0              # a label that goes on with the count running at its place: "c)" for part (c) after the "b)"
                           # that began part (b), "iii)" in the answer that has the "i)" and "ii)" of its list
FOLLOW_UP = 0.4            # "Name examples": the words of the part before count this much for it

_ONE_CHOICE = {"mcq", "assertion_reason", "true_false"}        # answered with one choice: no list of points
_START = -1                # before the first answer: cover, instructions, printed fields
_NEVER = -1e6


# ═══════════════════════════════════════════════════════════════════════════════
#  Labels
# ═══════════════════════════════════════════════════════════════════════════════

class Label(NamedTuple):
    # "q" a question number with its word, "num", "letter", "roman", "circled" (①: mostly the
    # student's own points), "q?" a question number the OCR could not read
    kind: str
    value: int
    upper: bool = False
    end: int = 0           # where the label ends in the line


_CLOSE = r"\s?[.)\]:]{1,3}"
# Between a label and the answer: the arrow, dash or rule printed or drawn in the booklet.
_LATEX_ARROW = r"\$\s*\\(?:long)?(?:right|Right)arrow\s*\??\s*\$"
_LATEX_GUIDE_RE = re.compile(_LATEX_ARROW.replace(r"\s*\??\s*", r"\s*\?\s*"))
_RULE = r"(?:(?:\\?_){3,}|_\s?\?)"
_GUIDE = rf"(?:\s*(?:[-–—]*→|[-–—]+>?|{_RULE}|{_LATEX_ARROW})\s*\??)"
_GUIDE_RE = re.compile(rf"{_GUIDE}+\s*")
# After a letter alone a dash is a label's only with room after it: not in "q-arm", nor in "P - arm" (_PART_LETTER).
_AFTER_LETTER = rf"(?:\s*(?:[-–—]*→|[-–—]+(?:>|(?=\s|\?|$))|{_RULE}|{_LATEX_ARROW})\s*\??)"
_PART_LETTER = "[A-La-l]"
_LEAD_RE = re.compile(r"[\s\-–—•*·∴]*(?:→\s*\??\s*)*")
_Q_RE = re.compile(rf"(?:{sl.QUESTION_WORD}|{sl.ANSWER_WORD})\s*{ps.Q_LEAD_SEP}\s*"
                   rf"(?P<word>{sl.NUMBER_WORD}\s*[.:)\-]{{0,2}}\s*)?(?P<n>\d{{1,3}})(?!\d)", re.I)
_ONLY_WORD_RE = re.compile(rf"(?:{sl.QUESTION_WORD}|{sl.ANSWER_WORD})\W*", re.I)
_WORDED_RE = re.compile(rf"\W*(?:{sl.QUESTION_WORD}|{sl.ANSWER_WORD})", re.I)
_Q_LOST_RE = re.compile(rf"(?:q|प्र)\s*[.)]?\s*(?=[-–—]*→|[-–—]+>?\s*(?:\?|$)|{_RULE}|{_LATEX_ARROW}|$)", re.I)
_NUM_RE = re.compile(rf"[(\[]?\s?(\d{{1,2}}){_CLOSE}(?![\d])")
_NUM_BARE_RE = re.compile(rf"\(?(\d{{1,2}})\)?(?=\s*$|{_GUIDE}|\s+[(\[]?[a-h][.)\]]\s)")
_CIRCLED_RE = re.compile(r"([①-⑳])")
_ROMAN_RE = re.compile(rf"[(\[]?\s?([ivxIVX]{{1,5}}){_CLOSE}(?!\w)")
_ROMAN_BARE_RE = re.compile(rf"(i{{1,3}}|iv|vi{{0,3}}|ix|x)(?=\s+[^\s=+*/^<>→–—-]|\s*$|{_GUIDE})")
_ROMAN_PLAIN_RE = re.compile(r"(i{1,3}|iv|vi{0,3}|ix|x)(?=\s+[^\s=+*/^<>→–—-]|\s*$)")
_LETTER_RE = re.compile(rf"[(\[]?\s?([A-Za-z]){_CLOSE}(?!\w)|[(\[]?\s?([A-Za-z])[)\]](?=\S)")
_LIST_NEXT = r"\s+[(\[]?(?:[ivx]{1,4}|\d{1,2})[.)\]]\s"        # "b i) Wisdom teeth"
_LETTER_BARE_RE = re.compile(rf"([A-Za-z])(?=\s*$)|({_PART_LETTER})(?={_AFTER_LETTER})|([b-hB-H])(?=\s+[A-Z])|([a-hA-H])(?={_LIST_NEXT})")
_LETTER_PLAIN_RE = re.compile(rf"([A-Za-z])(?=\s*$)|([b-hB-H])(?=\s+[A-Z])|([a-hA-H])(?={_LIST_NEXT})")
_LETTER_HI = {c: i + 1 for i, c in enumerate("कखगघङच")}
_LETTER_HI_RE = re.compile(r"[(\[]?\s?([कखगघङच])\s?[)\]]")
# A label in the middle of a line. "." alone closes too many sentences ("… is 2. The"), so it needs
# the end of a sentence before it or another label after it.
_INLINE_RE = re.compile(
    r"(?<=\s)(?="
    r"[(\[]?(?:[ivx]{1,4}|[A-Za-z]|\d{1,2})\s?\.?[)\]]\.?(?:\s|$)"
    r"|(?:[ivx]{1,4}|[A-Za-z]|\d{1,2})\.\s+[(\[]?(?:[ivx]{1,4}|[A-Za-z]|\d{1,2})[.)\]]"
    r"|[①-⑳]"
    rf"|(?:[ivx]{{1,4}}|[A-Za-z]|\d{{1,2}})\s*(?:[-–—]*→|{_RULE})"
    rf"|{ps._Q_LEAD_WORD}\s?[.)]{{1,2}}\s?\d{{1,2}}\b"
    r")|(?<=[.?!;:]\s)(?=(?:[ivx]{1,4}|[a-hA-H]|\d{1,2})\.\s)", re.I)


def _roman(text: str) -> int:
    return ps.ROMAN_INDEX.get(text.lower(), -1) + 1


def read_labels(line: str, form: bool = True) -> Tuple[List[Label], int]:
    """The labels a line starts with, outermost first, and where the answer after them begins:
    "Q.) 3.) 1.) a) Degenerated" → question 3, 1, a. Nothing is decided about what they mean.
    `form`: a ruled booklet, where a letter before the printed arrow is a label ("A → ?"); on plain
    paper it is a reagent or a variable."""
    parsed = ps._arabic_line_for_parsing(line)
    line = parsed if len(parsed) == len(line) else line
    out: List[Label] = []
    pos = _LEAD_RE.match(line).end()
    body = pos
    while pos < len(line) and len(out) < 4:
        rest = line[pos:]
        found: Optional[Label] = None
        if not out:
            m = _Q_RE.match(rest)
            if m and not ps.number_is_a_value(rest[:m.start("n")].strip(" .:-)]"), rest[m.end():], line):
                # After the "Q. No." printed on a booklet comes whatever label the student wrote there.
                found = Label("num" if form and m["word"] else "q", int(m["n"]), end=pos + m.end())
                close = re.match(r"\s?[.)\]:]{1,3}(?!\d)", line[found.end:])
                attached = re.match(r"([A-Za-z])(?=[\s.)\]:]|$)", line[found.end:])
                if close:
                    found = found._replace(end=found.end + close.end())
                elif attached:                                             # "Q. 2A"
                    out.append(found)
                    c = attached[1]
                    found = Label("letter", ord(c.lower()) - 96, c.isupper(), found.end + attached.end())
                    close = re.match(r"\s?[.)\]:]{1,3}", line[found.end:])
                    found = found._replace(end=found.end + (close.end() if close else 0))
            elif _Q_LOST_RE.match(rest):
                found = Label("q?", 0, end=pos + _Q_LOST_RE.match(rest).end())
        if found is None:
            for kind, rx in (("num", _NUM_RE), ("roman", _ROMAN_RE), ("letter", _LETTER_RE), ("circled", _CIRCLED_RE),
                             ("letter", _LETTER_HI_RE), ("num", _NUM_BARE_RE),
                             ("roman", _ROMAN_BARE_RE if form else _ROMAN_PLAIN_RE),
                             ("letter", _LETTER_BARE_RE if form else _LETTER_PLAIN_RE)):
                m = rx.match(rest)
                if not m:
                    continue
                raw = next(g for g in m.groups() if g)
                if kind == "roman":
                    value = _roman(raw)
                    if not value or (raw.isupper() and rx is not _ROMAN_RE):
                        continue
                elif kind in ("num", "circled"):
                    value = int(unicodedata.normalize("NFKC", raw))
                else:
                    value = _LETTER_HI.get(raw) or ord(raw.lower()) - 96
                found = Label(kind, value, raw.isupper(), pos + m.end())
                break
        if found is None:
            break
        out.append(found)
        pos = found.end
        guide = _GUIDE_RE.match(line[pos:])
        pos += guide.end() if guide else len(line[pos:]) - len(line[pos:].lstrip())
        body = pos
    # "2. ii) …", "3. ③ …": the OCR's own list counter in front of the student's point. "1. 1)" and
    # "1. i)" may also be question 1, part 1.
    if (len(out) >= 2 and out[0].kind == "num" and out[0].value == out[1].value
            and (out[1].kind == "circled" or (out[1].kind in ("roman", "num") and out[0].value > 1))):
        out = out[1:]
    return out, body


# ═══════════════════════════════════════════════════════════════════════════════
#  The paper: what each part looks like
# ═══════════════════════════════════════════════════════════════════════════════

def _stem(word: str) -> str:
    """English endings off, so "fuels" / "fuel" and "obtained" / "obtain" are one word."""
    if not word.isascii() or len(word) < 5 or word.isdigit():
        return word
    for end, keep in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("ly", ""), ("es", "e"), ("s", "")):
        if word.endswith(end) and not word.endswith("ss") and len(word) - len(end) >= 4:
            return (word[:-len(end)] + keep).rstrip("e")
    return word.rstrip("e")


_HYPHENED_RE = re.compile(r"\b([^\W\d_]{2,})-([^\W\d_]{2,})\b")


def _terms(text: str) -> List[str]:
    """The words that say something, with "eco-friendly" also as "ecofriendly"."""
    joined = " ".join(m[1] + m[2] for m in _HYPHENED_RE.finditer(text or ""))
    return [_stem(t) for t in ps.content_tokens(text) + (ps.content_tokens(joined) if joined else [])]


@dataclass
class _Part:
    node: ps.PaperNode
    path: List[Tuple[str, int]]            # (numbering, position) from the question down to the part
    words: Dict[str, float] = field(default_factory=dict)      # of the question and its model answer
    asked: Dict[str, float] = field(default_factory=dict)      # of the question alone
    titles: set = field(default_factory=set)
    rank: int = 0                          # position in the paper


class _Paper:
    def __init__(self, roots: Sequence[ps.PaperNode], use_key: bool):
        self.parts: List[_Part] = []
        for leaf in ps.leaves(roots):
            chain = leaf.ancestors() + [leaf]
            path = [("main", chain[0].ordinal)]
            path += [(up.numbering, down.ordinal) for up, down in zip(chain, chain[1:])]
            self.parts.append(_Part(leaf, path, rank=len(self.parts)))
        self.numbers = {r.ordinal for r in roots}

        asked = [set(_terms(ps._node_ref_text(p.node))) for p in self.parts]
        above = [set(_terms(" ".join(a.text for a in p.node.ancestors()))) for p in self.parts]
        keys = [set(_terms(_key_text(p.node))) if use_key else set() for p in self.parts]
        uses: Dict[str, int] = {}
        for q, k in zip(asked, keys):
            for w in q | k:
                uses[w] = uses.get(w, 0) + 1
        in_questions: Dict[str, int] = {}
        for q in asked:
            for w in q:
                in_questions[w] = in_questions.get(w, 0) + 1
        n = len(self.parts)
        most = math.log((n + 1) / 1.5) if n > 1 else 1.0
        for part, q, k, up in zip(self.parts, asked, keys, above):
            for w in q | k:
                rare = max(0.05, math.log((n + 1) / (uses[w] + 0.5)) / most)
                # Said by the question AND its answer: the topic. Only in the answer: often a common word.
                part.words[w] = rare * (1.15 if w in q and w in k else 1.0 if w in q else 0.8)
                if w in q:
                    part.asked[w] = rare
            for w in up - q:
                part.asked[w] = 0.1
                part.words.setdefault(w, 0.1)
            part.titles = {w for w in q if in_questions[w] == 1 and len(w) >= 4}
        for part, before, q in zip(self.parts[1:], self.parts, asked[1:]):
            if len(q) <= 3 and before.node.parent is part.node.parent is not None:
                for w in asked[before.rank]:
                    for own, others in ((part.words, before.words), (part.asked, before.asked)):
                        own[w] = max(own.get(w, 0.0), FOLLOW_UP * others[w])
        self.vocabulary = sorted(uses)
        self._by_size: Dict[int, List[str]] = {}
        for w in self.vocabulary:
            self._by_size.setdefault(len(w), []).append(w)
        self._known: Dict[str, Tuple[str, float]] = {}
        self._vocab = set(self.vocabulary)

    def known(self, word: str) -> Tuple[str, float]:
        """The paper's word for one of the student's, with how sure: itself, or the nearest spelling
        (the OCR's or the student's: "platelhelmenthis" for "platyhelminthes")."""
        hit = self._known.get(word)
        if hit is None:
            hit = (word, 1.0) if word in self._vocab else ("", 0.0)
            if not hit[0] and len(word) >= 5 and not word.isdigit():
                floor = 0.74 if len(word) >= 8 else 0.8
                best = floor
                for size in range(len(word) - 2, len(word) + 3):
                    for other in self._by_size.get(size, ()):
                        if other.isdigit():
                            continue
                        m = difflib.SequenceMatcher(None, word, other, autojunk=False)
                        if m.real_quick_ratio() >= best and m.quick_ratio() >= best and m.ratio() >= best:
                            best = m.ratio()
                            hit = (other, 0.75 * best)
            self._known[word] = hit
        return hit


def _key_text(node: ps.PaperNode) -> str:
    key = node.answer
    return " ".join([ps.model_answer_text(node), key.marking_scheme, " ".join(key.keywords)])


# ═══════════════════════════════════════════════════════════════════════════════
#  The sheet: its lines, cut at every label
# ═══════════════════════════════════════════════════════════════════════════════

class _Name(NamedTuple):
    """How far the labels of a unit name a part."""
    support: float = 0.0
    used: int = 0                          # how many of them do
    instead: str = ""                      # the paper's numbering, when the last of these is of another: "ii)" for part 2
    misread: bool = False                  # only if the OCR took it for a sign that looks like it
    against: bool = False                  # the label after these names another part: "Q.1 a)" for 1 (b)


@dataclass
class _Unit:
    line: int
    page: int
    text: str
    labels: List[Label]
    body: int                              # where the text after the labels starts
    at: int = 0                            # where the text starts in its line
    inline: bool = False
    new_page: bool = False
    after_lost: bool = False               # the page before this line had no text
    drawing: bool = False
    guided: bool = False                   # its label stands before the arrow printed for a new answer
    numbered: bool = False                 # it starts with the number of a question, no doubt
    bare: bool = False                     # with a number alone, where this student writes "Q.3" for a question
    under: int = 0                         # its "Q.1", written a second time, may be part 1 of this question
    point: bool = False                    # its number is that of a point in a table with two columns
    step: Optional[Tuple[int, int]] = None # from the part of the number before it to its own, in a count that runs on
    fits: List[float] = field(default_factory=list)
    opens: List[bool] = field(default_factory=list)                # the line starts with the part's own name
    names: List[_Name] = field(default_factory=list)               # … of every part


_DRAWING_RE = re.compile(r"\[\[DRAWING:\d+:\d+\]\]|!\[|^```|^graph\b|-->", re.I)
# Printed on the booklet, never the student's: the box titles and the warning above every page …
_TITLE = r"(?:[QSTP]\s?\.\s?No\.|(?:प्र|पृ)\s?\.\s?क्र\s?\.)"
_WARNING = r"Do not write your name or seat no\.?\s*below this line|या पानावर बैठक क्रमांक किंवा नाव लिहू नये"
_FORM_RE = re.compile(rf"{_WARNING}|(?<![\w.]){_TITLE}(?!\w)(?!\s*[:)\-]?\s*{sl.IS_NUMBER})", re.I)
# … the same titles misread, at the top of a page only: "2. No." is also an answer …
_TITLES_RE = re.compile(r"\A\s*1\s?\.\s?No\.\s+2\s?\.\s?No\.(?:\s+P\.\s*G(?!\w))?", re.I)
# … and the instructions of the cover: at least two of these on one page.
_COVER_RE = re.compile(r"\bbar\s?code|\binvigilator|\bsupervisor'?s? sign|बारकोड|गैरमार्ग|पर्यवेक्षक", re.I)
# A title that stands alone or before the printed arrow: a booklet, not a student's "Q. No. 3".
_BOOKLET_RE = re.compile(rf"{_WARNING}|(?:^|>)[^\w\n]*(?:Q\s?\.\s?No\.|प्र\s?\.\s?क्र\s?\.)\s*(?:$|<|{_TITLE}|[-–—]*→)", re.I | re.M)


# The box at the top of a booklet, filled in by the student and the teacher. Each name is printed in a cell
# or at the start of a line; what a student writes has no roll number, no signature and no marks obtained.
_BOX_RE = re.compile(
    r"\W*(?:(?P<name>(?:student|candidate|school|college)'?s?\s+name|name(?:\s+of\s+(?:the\s+)?(?:student|candidate|school|college))?)"
    r"|(?P<number>(?:roll|seat|cent(?:er|re)|reg(?:istration|\.)?|enrol?l?ment)\s*(?:no|number))"
    r"|(?P<group>standard|std|class|batch|division|div|section|medium)|(?P<date>date)|(?P<subject>subject)"
    r"|(?P<questions>question\s+(?:numbers?|nos?))|(?P<marks>obtained\s+marks|marks\s+obtained|(?:total|max(?:imum|\.)?)\s+marks)"
    r"|(?P<total>total)|(?P<figures>\(?in\s+(?:figures?|words))"
    r"|(?P<sign>(?:(?:student|candidate|supervisor|invigilator|examiner|moderator|teacher|parent)'?s?\s+)?sign(?:ature)?"
    r"|(?:supervisor|invigilator|examiner|moderator)'?s?))(?![^\W\d_])(?P<after>.*)", re.I | re.S)
_BOX_SURE = {"number", "questions", "marks", "figures", "sign"}
_BOX_GAP = 14              # the marks of eight or ten questions stand between two of its names
_CELL_RE = re.compile(r"<[^>]*>|\|")
_MARK_RE = re.compile(r"[\d½¼¾.,/+\-–\s]*")
_PAGE_START_RE = re.compile(r"\s*(?:-{2,}\s*page\s*\d+\s*-{2,}|\[\[PAGE:\d+\]\]|<!--\s*page\b.*-->)\s*", re.I)
_QUESTION_START_RE = re.compile(rf"\W*(?:{sl.QUESTION_WORD}|{sl.ANSWER_WORD})\s*{ps.Q_LEAD_SEP}\s*\d", re.I)
# "→", "_____ ?": printed or drawn where an answer begins, with nothing after it.
_ONLY_GUIDE_RE = re.compile(rf"(?:[-–—]*\s*[→⟶⇒]|[-–—]+\s*>|[-–—]+|(?:\\?_)+)?\s*\?+|{_LATEX_ARROW}")
_ONLY_ARROW_RE = re.compile(r"[-–—]*\s*[→⟶⇒]|[-–—]+\s*>|(?:\\?_){2,}")
_ANY_RE = re.compile(r"\W*(?:(?:attempt|solve|answer|write|do)\s+)?any\s+(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)"
                     r"(?:\s+of\s+(?:the\s+following|these|them))?\W*$", re.I)
_ANY_END_RE = re.compile(r"\bany\s+\w+(?:\s+of\s+[\w\s]+)?\W*$", re.I)
# "<td data-bbox=…": the OCR stopped in the middle of a tag.
_CUT_TAG_RE = re.compile(r"\s*(?:&lt;|<)/?(?:t[drh]|table|t(?:head|body)|div|p|br|li|ol|ul|img|math|su[bp]|span)\b(?:(?!&gt;)[^<>])*$", re.I)


def _cells(line: str) -> List[str]:
    return [c for c in (" ".join(html.unescape(c).split()).strip("*# ") for c in _CELL_RE.split(line)) if c]


def _box_name(cell: str) -> str:
    """Which name of the box is printed here ("" when it is none)."""
    m = _BOX_RE.match(cell) if len(cell) <= 90 else None
    if not m or not (m.lastgroup == "after" and re.match(r"\s*(?:$|[:.\-–=/()]|\d|[ऀ-ॿ])", m["after"]) or "'" in cell[:12]):
        return ""
    return next(name for name, found in m.groupdict().items() if found and name != "after")


def _without_box(page: List[str]) -> List[str]:
    """One page without the box printed at its top: its "1 2 3 … 8" are no answers, and "Obtained Marks" are
    no words of the student's. Three names of the box are needed, one that only a box has."""
    cells = [_cells(line) for line in page]
    filled = [i for i, c in enumerate(cells) if c]
    names, last = set(), -1
    for k, i in enumerate(filled):
        found = {name for name in map(_box_name, cells[i]) if name}
        if found and k - last <= (_BOX_GAP if last >= 0 else 16):
            names, last = names | found, k
    if len(names) < 3 or not names & _BOX_SURE:
        return page
    # The marks written in it, and the row of titles below it ("Q. No." and the school's initials).
    title = next((k for k in range(last + 1, min(last + _BOX_GAP, len(filled))) if _FORM_RE.fullmatch(cells[filled[k]][0])), None)
    if title is not None and all(_MARK_RE.fullmatch(c) for k in range(last + 1, title) for c in cells[filled[k]]):
        last = title
        below = [c for k in range(last, min(last + 6, len(filled))) for c in cells[filled[k]]]
        while last + 1 < len(filled) and all(below.count(c) > 1 and c.isalpha() and c.isupper() and 2 < len(c) < 12
                                             for c in cells[filled[last + 1]]):
            last += 1
    out = ["" if i <= filled[last] else line for i, line in enumerate(page)]
    # A cover that says how to use the bar code has no answers on it.
    text = "\n".join(page)
    if len({re.sub(r"\s", "", m[0].lower()) for m in _COVER_RE.finditer(text)}) >= 2 \
            and not any(_QUESTION_START_RE.match(c) for i in filled[last + 1:] for c in cells[i]):
        return [""] * len(page)
    return out


def _without_boxes(text: str) -> str:
    """The text without the box printed at the top of its pages, while the tables still have rows. The printed
    "→ ?" is written as the label reader knows it."""
    text = _LATEX_GUIDE_RE.sub("→ ?", re.sub(r"</tr>\s*(?=<tr\b)", "</tr>\n", text, flags=re.I))
    lines, out = text.split("\n"), []
    starts = [0] + [i for i, line in enumerate(lines) if i and _PAGE_START_RE.fullmatch(line)]
    first = True
    for start, end in zip(starts, starts[1:] + [len(lines)]):
        marker = 1 if _PAGE_START_RE.fullmatch(lines[start]) else 0
        page = lines[start + marker:end]
        if first and end < len(lines) and any(line.strip() for line in page):
            # The cover first, by all its words: without its box too few of them are left.
            first, read = False, ps.clean_ocr_markdown("\n".join(page)).split("\n")
            answers = ps.without_cover(read)
            page = answers if len(answers) < len(read) else page
        out += lines[start:start + marker]
        out += _without_box(page)
    return "\n".join(out)


def _is_booklet(text: str, lines: Sequence[str]) -> bool:
    return bool(_BOOKLET_RE.search(text)) or any(ps._BOOKLET_GUIDE.fullmatch(line.strip()) for line in lines)


def _without_print(lines: Sequence[str], form: bool) -> List[str]:
    """The lines without what is printed on the booklet: its titles and warnings, the instructions of the cover,
    and an arrow or a rule with no answer after it."""
    def blank(m: re.Match) -> str:
        return "\n" * m[0].count("\n")

    def written(line: str) -> str:
        if _ONLY_GUIDE_RE.fullmatch(line) or form and _ONLY_ARROW_RE.fullmatch(line):
            return ""
        labels, body = read_labels(line, form) if _ANY_END_RE.search(line) else ([], 0)
        return line[:body].rstrip() if _ANY_RE.match(line[body:]) else line       # "Q.2 A) (any 3)"

    out: List[str] = []
    starts = [0] + [i for i, line in enumerate(lines) if i and ps.PAGE_MARKER_RE.match(line.strip())]
    for start, end in zip(starts, starts[1:] + [len(lines)]):
        marker = 1 if ps.PAGE_MARKER_RE.match(lines[start].strip()) else 0
        page = "\n".join(_CUT_TAG_RE.sub("", line) for line in lines[start + marker:end])
        if form:
            page = _TITLES_RE.sub(blank, _FORM_RE.sub(blank, page))
        body = page.split("\n") if end > start + marker else []
        if len({re.sub(r"\s", "", m[0].lower()) for m in _COVER_RE.finditer(page)}) >= 2:
            body = ["" if _COVER_RE.search(line) else line for line in body]
        out += list(lines[start:start + marker]) + [written(line.strip()) for line in body]
    return out


def _units(lines: Sequence[str], form: bool) -> List[_Unit]:
    out: List[_Unit] = []
    page, new_page, page_has_text, lost = 1, True, False, False
    for i, raw in enumerate(lines):
        line = raw.strip()
        m = ps.PAGE_MARKER_RE.match(line)
        if m:
            lost = lost or (not page_has_text and bool(out))
            page, new_page, page_has_text = int(m[1]), True, False
            continue
        if not line or (len(line) < 60 and ps._SECTION_RE.match(line)):
            continue
        cuts = [0]
        if not _DRAWING_RE.search(line):
            for c in _INLINE_RE.finditer(line):
                # Not between two labels: "2) (A) Animal" and "Ans 2. (A)" stay one piece.
                labels, body = read_labels(line[cuts[-1]:c.start()], form)
                before = line[cuts[-1] + body:c.start()].strip(" .-–—→?_")
                if before and not _ONLY_WORD_RE.fullmatch(before):
                    cuts.append(c.start())
        for k, start in enumerate(cuts):
            piece = line[start:cuts[k + 1] if k + 1 < len(cuts) else len(line)]
            text = piece.strip()
            if not text:
                continue
            start += len(piece) - len(piece.lstrip())
            drawing = bool(_DRAWING_RE.search(text))
            labels, body = read_labels(text, form)
            if drawing and "-->" in text:
                labels, body = [], 0       # "A --> B[…]": a chart's own letters
            out.append(_Unit(i, page, text, labels, body, start, k > 0, new_page, lost and not page_has_text, drawing,
                             form and bool(labels) and bool(_GUIDE_RE.match(text[labels[-1].end:]))))
            new_page, page_has_text, lost = False, True, False
    return out


_LOOKALIKES = {("num", 6): ("b",), ("letter", 2): ("6",), ("num", 9): ("4", "a", "g"), ("num", 4): ("9", "a"), ("letter", 7): ("9",),
               ("num", 1): ("7", "i"), ("num", 7): ("1",), ("roman", 1): ("1",), ("letter", 12): ("1", "i"), ("num", 11): ("ii",),
               ("num", 3): ("8",), ("num", 8): ("3", "b"), ("num", 5): ("8", "e"), ("letter", 5): ("c",), ("letter", 3): ("e",),
               ("letter", 1): ("2", "4", "d"), ("letter", 4): ("a",), ("num", 2): ("a",)}


def _lookalike(label: Label, style: str, position: int) -> bool:
    """The label may be a misread one: "6)" for (b), "9" for 4, "a)" for (d)."""
    if style == "main" and label.kind not in ("q", "num"):
        return False
    for sign in _LOOKALIKES.get((label.kind if label.kind != "q" else "num", label.value), ()):
        kind = "num" if sign.isdigit() else "roman" if sign in ("i", "ii") else "letter"
        value = int(sign) if kind == "num" else _roman(sign) if kind == "roman" else ord(sign) - 96
        fits = kind == ("num" if style in ("main", "numeric") else "roman" if style == "roman" else "letter")
        if fits and value == position:
            return True
    return False


def _support(labels: Sequence[Label], part: _Part, bare_main: float = LABEL_BARE_MAIN) -> _Name:
    """How far the labels can name this part. They may start at any level:
    "2)" names part 2 of any question; where the student is decides which (the order).
    `bare_main`: what a number without "Q." says for a question on this sheet."""
    if not labels or labels[0].kind == "q?":
        return _Name()
    best = _Name()
    starts = [0] if labels[0].kind == "q" else range(len(part.path))
    for start in starts:
        got, n, instead = 0.0, 0, ""
        for label, (style, position) in zip(labels, part.path[start:]):
            if label.value != position:
                break
            instead = "" if style == "main" or label.kind == {"numeric": "num", "roman": "roman"}.get(style, "letter") else style
            if style == "main":
                if label.kind == "q":
                    got += LABEL_Q
                elif label.kind == "num":
                    got += bare_main
                else:
                    break
            elif style == "numeric":
                got += LABEL_EXACT if label.kind == "num" else LABEL_LOOSE
            elif style == "roman":
                got += LABEL_EXACT if label.kind == "roman" else LABEL_LOOSE
            else:                                        # (a) or (A)
                same = label.kind == "letter" and label.upper == (style == "upper")
                got += LABEL_EXACT if same else LABEL_CASE if label.kind == "letter" else LABEL_LOOSE
            n += 1
        if not n:
            continue
        for _style, position in part.path[start + n:]:   # "Q.3" for 3 (1)(a): more likely than for 3 (5)
            got -= NOT_FIRST * min(position - 1, 4)
        against = n < len(labels) and start + n < len(part.path)
        got -= 1.0 if against else 0.0
        if got > best.support:
            best = _Name(got, n, instead, against=against)
    if not best.support and labels[0].kind != "circled" and (len(labels) == 1 or labels[0].kind != "q"):
        for k in range(len(part.path) - 1, -1, -1):      # "6)" for (B): (B) itself, or its first part
            if _lookalike(labels[0], *part.path[k]):
                return _Name(LABEL_LOOKALIKE, 1, misread=True)
            if part.path[k][1] != 1:
                break
    return best


def _opens(unit: _Unit, part: _Part, paper: _Paper, terms: Sequence[str]) -> bool:
    """The line starts with a word of the question no other question has: "Hydra", "Stem cells :-"."""
    first = unit.text[unit.body:].split(maxsplit=1)
    return bool(terms and first and paper.known(terms[0])[0] in part.titles and _terms(first[0])[:1] == [terms[0]])


def _same_option(node: ps.PaperNode, letter: int, body: str) -> bool:
    """The text after "(b)" is the text of option (b)."""
    if not 0 < letter <= len(node.options):
        return False
    own, said = (re.sub(r"[\W_]+", "", t.lower()) for t in (str(node.options[letter - 1]), body))
    return bool(own) and (own == said or len(own) >= 5 and difflib.SequenceMatcher(None, own, said).ratio() >= 0.8)


def _fit(unit: _Unit, part: _Part, paper: _Paper, terms: Sequence[str], with_key: bool) -> float:
    """What the words of the line say for this part."""
    words = part.words if with_key else part.asked
    total = 0.0
    seen = set()
    for word in terms:
        known, sure = paper.known(word)
        if known and known not in seen:
            seen.add(known)
            total += words.get(known, 0.0) * sure
    score = 3.0 * math.log1p(total / 1.5)
    if any(paper.known(w)[0] in part.titles for w in terms[:2]):
        score += TITLE
    node, body = part.node, unit.text[unit.body:].strip()
    if unit.drawing:
        score += DRAWING if node.has_diagram else 0.0
    if node.type in ps.OBJECTIVE_TYPES:
        size = len(body.split())
        if node.type == "true_false":
            score += CHOICE if size <= 4 and ps.read_true_false(body) is not None else 0.0
        elif node.type in ("mcq", "assertion_reason") and size <= 8:
            said = unit.text
            letters = [lb for lb in unit.labels if lb.kind == "letter" and lb.value <= max(4, len(node.options))]
            score += CHOICE if letters or ps.read_option_choice(node, said) is not None else 0.0
            score += OPTION if any(_same_option(node, lb.value, body) for lb in letters) else 0.0
        if node.type != "match" and size > 14:
            score -= min(LONG_FOR_CHOICE, 0.15 * (size - 14) + 0.5)
    return score


# ═══════════════════════════════════════════════════════════════════════════════
#  The label reader's walk, line by line
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class _Read:
    """What the label reader made of one unit."""
    segments: List[int]                    # its segments with text in this unit (none: it left the line out)
    parts: List[int]                       # the parts its place covers (none: it placed the line nowhere)
    leave: List[int]                       # … at the end of the unit, when it cut the unit in two
    whole: bool = False                    # the place is a question answered in one piece, not one part
    starts: bool = False                   # a new segment starts here
    explicit: bool = False                 # … at a label it read


def _own_lists(walk: Sequence[ps.AnswerSegment], units: Sequence[_Unit], after: Sequence[int],
               index: Dict[str, ps.PaperNode], paper: _Paper) -> List[ps.AnswerSegment]:
    """The label reader's segments, with two lists it cuts out of an answer put back:

    "(i) … (ii) … (iii) …" under a question with an OR: it takes (i) and (ii) for the two sides.
    "2) 1) … 2) … 3) …" and then "3)": the first "3)" is the third point of answer 2, because the one
    after it is part 3 and says more for it."""
    parts = {p.node.id: p for p in paper.parts}
    first: Dict[int, int] = {}
    for t, u in enumerate(units):
        first.setdefault(u.line, t)

    def begun_in(t: int, seg: ps.AnswerSegment) -> bool:
        """The list that the label of unit t goes on with began inside this answer."""
        t = after[t]
        while t >= 0 and after[t] >= 0:
            t = after[t]
        if t < 0:
            return False
        u = units[t]
        return u.labels[-1].value == 1 and (u.line > seg.start_line or u.line == seg.start_line and len(u.labels) > 1)

    def comes_later(t: int, part: _Part) -> bool:
        for u in units[t + 1:]:
            if u.numbered or not u.labels:
                if u.numbered:
                    return False
                continue
            if u.labels[-1].value == 1:
                return False               # another list
            if not u.inline and u.names[part.rank].support >= LABEL_CASE:
                said = [_fit(x, part, paper, _terms(x.text[x.body:]), True) for x in (units[t], u)]
                return said[1] > said[0]
        return False

    out: List[ps.AnswerSegment] = []
    for seg in walk:
        before, t = out[-1] if out else None, first.get(seg.start_line, -1)
        if before is not None and before.text.strip() and before.node_id in parts and t >= 0 and not units[t].numbered:
            part = parts.get(seg.node_id or "")
            side = part is not None and part.path == parts[before.node_id].path and after[t] >= 0 \
                and before.start_line <= units[after[t]].line
            if side or part is not None and before.node_id != seg.node_id and begun_in(t, before) and comes_later(t, part):
                own = [u for u in units if before.start_line <= u.line <= seg.end_line]
                head = before.text.split("\n", 1)[0] if own[0].line == before.start_line else None
                same_line = [u for u in own if u.line == before.start_line]
                out[-1] = replace(before, text=_joined(own[len(same_line) - 1:], head), end_line=seg.end_line)
                continue
        out.append(seg)
    return out


def _follow(units: List[_Unit], lines: Sequence[str], segments: Sequence[ps.AnswerSegment],
            index: Dict[str, ps.PaperNode], paper: _Paper) -> List[_Read]:
    # The two sides of an OR have the same labels; which one was answered is settled afterwards
    # (paper_structure.resolve_or_choices), so the place of one is the place of both.
    twins = {p.node.id: [o.rank for o in paper.parts if o.path == p.path] for p in paper.parts}
    covers: List[List[int]] = []
    labelled = {seg.node_id for seg in segments if seg.node_id and seg.text.strip() and seg.how == "label"}
    for seg in segments:
        node = index.get(seg.node_id or "")
        if node is None:
            covers.append([])
        elif node.is_leaf:
            covers.append(twins[node.id])
        elif any(n.attempt_any and n.attempt_any < len(n.children) or n.is_leaf and n.id in labelled for n in ps.walk_side(node)):
            # "Attempt any": writing under the heading belongs to one part, not to all. And where one part
            # has its own label, the rest do not share it (pipeline6.whole_answer_parts).
            covers.append([])
        else:                              # written under the question's number: its written parts share it
            covers.append(sorted({s for n in ps.walk_side(node) if n.is_leaf and n.type not in ps.OBJECTIVE_TYPES
                                  for s in twins[n.id]}))
    wholes = [index.get(seg.node_id or "") is not None and not index[seg.node_id].is_leaf for seg in segments]

    starting: Dict[int, List[int]] = {}
    ends = [seg.end_line for seg in segments]
    for k, seg in enumerate(segments):
        begin = seg.start_line
        first = seg.text.split("\n", 1)[0].strip()
        if k and first and first not in lines[begin] and lines[begin].strip() \
                and lines[begin].strip() == segments[k - 1].text.rsplit("\n", 1)[-1].strip():
            # A segment it cut in two later: that line ends the one before.
            begin = next((i for i in range(begin + 1, min(seg.end_line + 1, len(lines))) if first in lines[i]), begin)
            ends[k - 1] = max(ends[k - 1], begin - 1)
        starting.setdefault(begin, []).append(k)
    out: List[_Read] = []
    going = -1                             # the segment the last unit ended in
    for i, u in enumerate(units):
        here: List[int] = []
        new = starting.get(u.line, [])
        if new:
            line, at = lines[u.line].strip(), 0
            last = i + 1 == len(units) or units[i + 1].line != u.line
            end = len(line) if last else units[i + 1].at
            for k in new:
                first = segments[k].text.split("\n", 1)[0]
                found = line.find(first, at) if first else -1
                at = found if found >= 0 else at
                if (at >= u.at or not u.inline) and at < max(end, 1):
                    here.append(k)
            if last and not here and going not in new:
                here = new[-1:]
        begun = bool(here) and here[0] != going
        if not here and going >= 0 and u.line <= ends[going]:
            here = [going]
        out.append(_Read(here, sorted({s for k in here for s in covers[k]}), covers[here[-1]] if here else [],
                         len(here) > 1 or any(wholes[k] for k in here), begun, begun and segments[here[0]].explicit))
        going = here[-1] if here else -1
    return out


def _alone(u: _Unit) -> bool:
    """Labels with nothing after them, or no word ("B) 9/6"): a heading on a line of its own, or a part left blank."""
    return bool(u.labels) and not re.search(r"[^\W\d_]", u.text[u.body:])


def _with_headings(units: Sequence[_Unit], read: Sequence[_Read]) -> List[_Read]:
    """The label reader's places with "Q.3" and "1." on lines of their own at the place of the "a) …" they
    belong to: it reads those lines and places nothing there."""
    out = list(read)
    for t in range(len(units) - 2, -1, -1):
        here, below = out[t], out[t + 1]
        if _alone(units[t]) and not here.parts and below.parts and (below.starts and below.explicit) \
                and any(units[t].names[s].support > 0 for s in below.parts):
            out[t] = replace(here, parts=below.parts, leave=below.parts, whole=below.whole, starts=True, explicit=True)
    return out


def _allowed(units: Sequence[_Unit], read: Sequence[_Read], after: Sequence[int], parts: Sequence[_Part]) -> List[Optional[set]]:
    """For every unit the parts its label could name: only for these may the model answers help to choose.
    None: any part, no label says where the unit belongs. A label holds until the next one.

    What is no name of a part here: "1)" under "Q.1" for question 1 again; "i)" for part 1, when the student
    writes "1)" for the parts of that question; "a)" right under a heading, or "d)" after "c)", for a misread
    label. And "a)", "b)" under "8." may be points of answer 8, when its own numbering is another."""
    signs = {"num": ("main", "numeric"), "letter": ("alpha", "upper"), "roman": ("roman",)}
    read = _with_headings(units, read)
    # The numberings of the paper that the student uses, for every question.
    question = [p.path[0][1] for p in parts]
    as_printed = {(question[s], style) for u, r in zip(units, read) if r.starts and r.explicit for s in r.parts
                  if u.names[s].used and not u.names[s].instead for style in signs.get(u.labels[u.names[s].used - 1].kind, ())}
    running: Dict[str, Tuple[int, bool]] = {}              # kind of label → its last value, and whether a list began after it
    for label, r in ((lb, r) for u, r in zip(units, read) for lb in u.labels if lb.kind in signs):
        value, has_list = running.get(label.kind, (0, False))
        if has_list and label.value == value + 1:          # "A) i) … ii) … B) …": letters for the parts, "ii)" is a point
            as_printed |= {(question[s], style) for s in r.parts for style in signs[label.kind]}
        if label.value == 1:
            running = {kind: (last, True) for kind, (last, _) in running.items()}
        running[label.kind] = label.value, False

    def other(s: int, u: _Unit) -> bool:
        """The label of u is of another numbering than the student uses for part s: "ii)" where part 1 was "1)"."""
        return (question[s], u.names[s].instead) in as_printed

    def refines(t: int, both: set) -> bool:
        """"A)" on the line under "Q.1": the two name the same parts (`both`), and neither is a misread label."""
        return t > 0 and _alone(units[t - 1]) and any(
            units[t - 1].names[s].used and not units[t - 1].names[s].misread and not units[t].names[s].misread for s in both)

    def named(t: int) -> set:
        u = units[t]
        in_count = len(u.labels) == 1 and (after[t] >= 0 or u.labels[0].value == 1 and t > 0 and _alone(units[t - 1])
                                           and units[t - 1].labels[-1].kind != u.labels[0].kind)
        out = {s for s, name in enumerate(u.names) if name.support > 0 and not name.against
               and not other(s, u) and not (name.misread and in_count)}
        if u.labels and u.labels[0].kind == "num" and any(question[s] == u.labels[0].value for s in read[t].parts):
            as_part = {s for s in out if _support(u.labels, parts[s], 0.0).support > 0}
            out = as_part if as_part & set(read[t].parts) else out
        return out

    out: List[Optional[set]] = []
    now: Optional[set] = None
    points: Dict[int, set] = {}            # unit → the answers its label can be a point of
    counts: Dict[str, Tuple[int, set]] = {}                # kind of label → its last value, and the parts that one named
    for t, (u, r) in enumerate(zip(units, read)):
        own = named(t)
        could, over = set(own), set()
        for k, label in enumerate(u.labels):
            mine = {s for s in own if u.names[s].used == k + 1}
            value, before = counts.get(label.kind, (0, set()))
            if label.value == value + 1:   # "B)" after "A)": (A) is over
                over |= before - mine
            counts[label.kind] = label.value, mine
        if len(u.labels) == 1 and u.labels[0].kind in signs:
            begun = now or () if u.labels[0].value == 1 else points.get(after[t], ())
            points[t] = {s for s in begun if parts[s].path[-1][0] not in signs[u.labels[0].kind]}
            could |= points[t]
        if r.starts and r.explicit and not any(other(s, u) for s in r.parts):
            now = could if could & set(r.parts) else could | set(r.parts)
        elif u.after_lost or (u.labels and u.labels[0].kind == "q?"):
            now = could or None            # the label was on the lost page, or cannot be read
        elif now is not None and refines(t, now & own):
            now = now & could
        elif could:                        # a point of this answer, or a label that the reader did not take
            now = None if now is None else now - over | could
        elif u.labels and after[t] < 0 and not any(name.support for name in u.names):
            now = None                     # "9)" in a paper without a 9: misread
        out.append(now)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  The best path through the sheet
# ═══════════════════════════════════════════════════════════════════════════════

def _order_costs(parts: Sequence[_Part]) -> List[List[Tuple[float, float]]]:
    """[from][to] → (cost inside the question, cost of changing question)."""
    first: Dict[int, int] = {}
    for p in parts:
        first.setdefault(p.path[0][1], p.rank)
    out: List[List[Tuple[float, float]]] = []
    for a in parts:
        row = []
        for b in parts:
            qa, qb = a.path[0][1], b.path[0][1]
            if qa == qb:
                ahead = b.rank - a.rank
                row.append((STEP_BACK if ahead < 0 else min(SKIP_MAX, SKIP_PART * (ahead - 1)), 0.0))
            elif qb > qa:
                row.append((min(SKIP_MAX, SKIP_PART * (b.rank - first[qb])),
                            NEXT_QUESTION + NEXT_FURTHER * min(qb - qa - 1, 4)))
            else:
                row.append((0.0, BACK_QUESTION))
        out.append(row)
    return out


_STYLES = {"num": 1, "letter": 2, "roman": 3, "circled": 4}


def _habit(units: Sequence[_Unit], paper: _Paper, written: Sequence[str]) -> str:
    """How this student writes the number of a question: "worded" ("Q.3", "Ans 3"), "bare" ("3."), or ""
    when the sheet does not say. `written`: the student's own lines ("3.a" is read as "Q.3 (a)")."""
    worded = {u.labels[0].value for u in units if u.labels and not u.inline and u.labels[0].kind == "q"
              and (u.line >= len(written) or _WORDED_RE.match(written[u.line]))} & paper.numbers
    if len(worded) >= 2:
        return "worded"
    parts = {p.path[1][1] for p in paper.parts if len(p.path) > 1 and p.path[1][0] == "numeric"}
    bare = {u.labels[0].value for u in units if u.labels and not u.inline and u.labels[0].kind == "num"} & paper.numbers - parts
    return "bare" if not worded and len(bare) >= 3 else ""


def _points(units: Sequence[_Unit]) -> None:
    """"1) … 1) … 2) … 2) …": the points of a table with two columns. No two parts have one number."""
    pairs = [t for t, (a, b) in enumerate(zip(units, units[1:])) if len(a.labels) == len(b.labels) == 1
             and a.labels[0][:2] == b.labels[0][:2] and a.labels[0].kind in ("num", "roman", "letter")
             and a.text[a.body:] and b.text[b.body:]]
    for s, t in zip(pairs, pairs[1:]):
        a, b = units[s].labels[0], units[t].labels[0]
        if a.kind == b.kind and t - s <= 5 and (b.value == a.value + 1 or units[s].point and a.value <= b.value <= a.value + 2):
            for u in units[s:s + 2] + units[t:t + 2]:
                u.point = True


def _lists(units: Sequence[_Unit]) -> Tuple[List[int], List[int]]:
    """For every unit: the style of its last label (0: none), and the unit whose label it follows on
    from in that style ("ii)" after "i)"), or -1."""
    style, after = [], []
    last: Dict[str, Tuple[int, int]] = {}
    for t, u in enumerate(units):
        own = [lb for lb in u.labels if lb.kind in _STYLES]
        style.append(_STYLES[own[-1].kind] if own else 0)
        value, at = last.get(own[-1].kind, (0, -1)) if own else (0, -1)
        after.append(at if own and at >= 0 and (own[-1].value == value + 1 or u.point and own[-1].value == value) else -1)
        for lb in own:
            last[lb.kind] = (lb.value, t)
    return style, after


def _homes(units: Sequence[_Unit], path: Sequence[int], read: Sequence[_Read], size: int) -> Dict[int, Tuple[int, int]]:
    """Where each part is clearly answered: its best run of lines, when their words say enough for it."""
    best: Dict[int, Tuple[float, int, int]] = {}
    i = 0
    while i < len(units):
        def place(t: int) -> List[int]:
            return [path[t]] if 0 <= path[t] < size else read[t].parts if path[t] == size and not read[t].whole else []
        j = i
        while j + 1 < len(units) and place(j + 1) == place(i):
            j += 1
        for s in place(i):
            said = sum(units[t].fits[s] for t in range(i, j + 1))
            if said >= CLEARLY and said > best.get(s, (0.0, 0, 0))[0]:
                best[s] = (said, i, j)
        i = j + 1
    return {s: (a, b) for s, (_, a, b) in best.items()}


def _next_part(units: Sequence[_Unit], path: Sequence[int], read: Sequence[_Read], after: Sequence[int],
               homes: Dict[int, Tuple[int, int]], paper: _Paper) -> bool:
    """"a)", "b)", then "a)" again: (a) is answered, so that label is the next part's, misread. The same
    for a label before the printed arrow that this group does not have ("② →" after "b) →"). Notes the
    next part as one the label could name; True when there was such a label."""
    parts, found = paper.parts, False
    for t in range(1, len(units)):
        u = units[t]
        before = path[t - 1] if path[t - 1] != len(parts) else read[t - 1].leave[-1] if read[t - 1].leave else _START
        if not u.labels or u.inline or before == _START or read[t - 1].whole and path[t - 1] == len(parts):
            continue
        if _alone(units[t - 1]) and units[t - 1].labels[0].kind == "q":
            continue                       # "Q.1" and "a)" on the next line: nothing is answered yet
        here = parts[before]
        after_it = next((p for p in parts if p.path[:-1] == here.path[:-1] and p.path[-1][1] == here.path[-1][1] + 1), None)
        if after_it is None or len(here.path) < 2 or after_it.rank in homes or u.names[after_it.rank].support >= LABEL_LOOKALIKE:
            continue
        named = [p.rank for p in parts if p.path[:-1] == here.path[:-1] and u.names[p.rank].support >= LABEL_CASE]
        answered = [s for s in named if s == before or (s in homes and homes[s][1] < t)]
        if (named and len(answered) == len(named) and after[t] < 0) or (u.guided and not named and u.labels[0].kind != "q"):
            u.names[after_it.rank] = _Name(LABEL_LOOKALIKE, 1)
            found = True
    return found


def _run_on(units: Sequence[_Unit], path: Sequence[int], read: Sequence[_Read], after: Sequence[int], paper: _Paper) -> bool:
    """One count that goes on over the parts: "6)", "7)" after "A) 1) … 5)" are B and C, and "1. … 2. … 3."
    under "B." can be B, C and D. Notes the part such a number can stand for, and the step to it; True when
    there is one. Roman numerals only from one choice question to the next ("ii) (b) Metaphase", "iii) (a) …",
    every one read one too high): elsewhere "i) … ii) …" are mostly the points of one answer."""
    parts, found = paper.parts, False
    for kind in ("num", "roman"):
        first: Dict[int, Tuple[int, int]] = {}                      # unit → (value, place) of the count's first number
        last, before = 0, -1                                        # the number before this one, and its unit
        for t, u in enumerate(units):
            # Its last number, also with an option after it: "3) c".
            k = next((k for k in range(len(u.labels) - 1, -1, -1) if u.labels[k].kind == kind), -1)
            if k < 0:
                continue
            value, goes_on = u.labels[k].value, before if k == 0 or after[t] >= 0 else -1
            goes_on = goes_on if goes_on >= 0 and value == last + 1 else -1
            last, before = value, t
            if u.labels[0].kind == "q" and goes_on < 0:
                continue
            if goes_on not in first:
                own = t                                             # "1)" alone: its answer is on the next line
                while own + 1 < len(units) and not units[own].text[units[own].body:] and not units[own + 1].labels:
                    own += 1
                here = [path[own]] if path[own] != len(parts) else read[own].leave
                if len(here) == 1 and here[0] >= 0 and (kind == "num" or parts[here[0]].node.type in ps.OBJECTIVE_TYPES):
                    first[t] = value, here[0]
                continue
            began, place = first[t] = first[goes_on]
            s = place + value - began
            if s < len(parts) and parts[s].path[0] == parts[place].path[0]:
                if kind == "roman" and (parts[s].path[:-1] != parts[place].path[:-1] or parts[s].node.type not in ps.OBJECTIVE_TYPES):
                    continue
                u.step = s - 1, s
                if u.names[s].support < LABEL_LOOKALIKE:
                    u.names[s] = _Name(LABEL_LOOKALIKE, k + 1)
                    found = True
    return found


def _rows(units: Sequence[_Unit], parts: Sequence[_Part]) -> List[set]:
    """For every unit the steps (from, to) its label makes by following the label before it: "c)" after "b)" is
    the step from any part under (b) to the first one under (c). Not for "b) Crocodile" where Crocodile is the
    name of (c): that student numbers the answers in an order of their own."""
    last: Dict[str, int] = {}
    out: List[set] = []
    for u in units:
        steps = {u.step} if u.step else set()
        for j, label in enumerate(u.labels):
            if last.get(label.kind) == label.value - 1:
                for b in parts:
                    if u.names[b.rank].used != j + 1 or label.kind == "q" or any(
                            u.opens[o.rank] for o in parts if o is not b and o.path[:-1] == b.path[:-1]):
                        continue
                    # "2)" may be question 2, but not where the student writes "Q.2" for it.
                    top = 0 if label.kind == "num" and not u.bare else 1
                    level = next((k for k in range(len(b.path) - 1, top - 1, -1) if b.path[k][1] == label.value
                                  and all(n == 1 for _, n in b.path[k + 1:])), None)
                    if level is not None:
                        steps |= {(a.rank, b.rank) for a in parts if a.path[:level] == b.path[:level]
                                  and len(a.path) > level and a.path[level][1] == label.value - 1}
            last[label.kind] = label.value
        out.append(steps)
    return out


def _decode(units: List[_Unit], paper: _Paper, read: Sequence[_Read], blocked: set, style: List[int], after: List[int],
            homes: Optional[Dict[int, Tuple[int, int]]] = None) -> Tuple[List[int], List[float]]:
    """The place of every unit on the best path: a part's rank, _START (before the first answer) or
    len(parts), "where the label reader put it". With it, for every unit, how much worse the best path
    is that puts the unit anywhere else.

    A place is kept together with the style of the list running inside the answer (0: none), so that the "2)"
    of a list of points is not taken for part 2: a label counts GOES_ON where it goes on with that list, and
    where it goes from the part that the label before it began to the next one."""
    parts, read = paper.parts, _with_headings(units, read)
    size = len(parts)
    states, READER, KINDS = range(size), size, range(len(_STYLES) + 1)
    order = _order_costs(parts)
    group = [p.path[:-1] for p in parts]

    def evidence(u: _Unit, s: int) -> float:
        """For unit u in part s, however it got there."""
        if u.line in blocked:
            return _NEVER                  # "Q7ii" that is two parts of this paper: the teacher decides
        score = u.fits[s]
        if u.labels and u.labels[0].kind == "q" and u.labels[0].value in paper.numbers:
            named = parts[s].path[0][1] in (u.labels[0].value, u.under)
            score -= 0.0 if named else LABEL_Q * (LABEL_INLINE if u.inline else 1.0)
        return score

    def staying(t: int, s: int) -> float:
        """Going on with part s: free, unless the line is labelled as one of its sisters. Under a heading on
        lines of its own ("Q.3", "1.", "a) …") every further label that names the part says so again, and its
        own name does ("B)", "Interferon …")."""
        u = units[t]
        if t and not u.inline and _alone(units[t - 1]) and units[t - 1].names[s].support > LABEL_LOOKALIKE:
            if u.names[s].support > 0 or u.opens[s]:
                return max(u.names[s].support, OWN_NAME if u.opens[s] else 0.0)
        if not u.labels or u.inline or u.names[s].support >= LABEL_CASE:
            return 0.0
        sister = any(u.names[o].support >= LABEL_EXACT and u.names[o].used == len(u.labels) and group[o] == group[s] for o in states)
        return -OTHERS_LABEL if sister else 0.0

    def entering(u: _Unit, s: int) -> float:
        """A new answer (part s) starting at u, without the order."""
        got = u.names[s].support * (LABEL_INLINE if u.inline else 1.0)
        if got > 0:
            return got - SWITCH_LABEL
        return max(unnamed(u), OWN_NAME - SWITCH_LABEL if u.opens[s] and not u.inline else _NEVER)

    def unnamed(u: _Unit) -> float:
        """… when no label of u says so."""
        if u.after_lost:
            return -SWITCH_AFTER_LOST
        if u.labels:
            return -(SWITCH_LABEL if u.labels[0].kind == "q?" else SWITCH_OTHER_LABEL)
        return -(SWITCH_NEW_PAGE if u.new_page else SWITCH_NO_LABEL)

    enters = [[entering(u, s) for s in states] for u in units]
    for s, (first, last) in (homes or {}).items():
        for t in range(len(units)):
            if not first <= t <= last:
                enters[t][s] -= AGAIN
    stays = [[staying(t, s) for s in states] for t in range(len(units))]
    heres = [[evidence(u, s) for s in states] for u in units]
    # The list that runs after an answer starts here: "2) i) Tide" is part 2 and the first point.
    opened = [[_STYLES.get(u.labels[-1].kind, 0) if u.labels and u.names[s].used < len(u.labels) else 0 for s in states]
              for u in units]
    def own(t: int, s: int, kind: int = 0) -> bool:
        """The last label of unit t (its last one of this kind: "3)" in "3) c") is that of part s itself, not of a
        point in its answer."""
        labels, name = units[t].labels, units[t].names[s]
        k = next((k for k in range(len(labels) - 1, -1, -1) if _STYLES.get(labels[k].kind) == kind), len(labels) - 1) \
            if kind else len(labels) - 1
        return name.support >= LABEL_CASE and k < name.used

    def passed_over(u: _Unit, r: _Read) -> bool:
        """The label reader took the line for an answer to the whole question, though its label names one part in
        full: in "Q.1 1) Iron" it takes the "1)" for the question's number written twice."""
        return r.whole and r.starts and any(
            u.names[s].used == len(u.labels) == len(parts[s].path) > 1 and not u.names[s].instead and not u.names[s].misread
            for s in r.parts)

    joins, in_list, maybe = [], [], []
    first = list(range(len(units)))        # where the count of the last label of each unit began
    for t, (u, r) in enumerate(zip(units, read)):
        heres[t].append(max((u.fits[s] for s in r.parts), default=0.0))
        # Going to the label reader's place at unit t, without the order.
        if not r.parts:
            joins.append(0.0)
        elif r.starts:                     # its own reading of the label counts where the mapper knows none
            named = max(u.names[s].support for s in r.parts) - (LABEL_EXACT if passed_over(u, r) else 0.0)
            if r.explicit and not (u.bare and named <= LABEL_BARE_WORDED):     # not "4)" as question 4 after "Q.3"
                named = max(named, LABEL_CASE)
            joins.append(-SWITCH_OTHER_LABEL if u.point else named * (LABEL_INLINE if u.inline else 1.0) - SWITCH_LABEL)
        else:
            joins.append(max(enters[t][s] for s in r.parts))
        # The label goes on with a list that the label reader's answer has inside: "ii)" after "b) i)", but not
        # "c)", nor "4)" after "3)" began that answer.
        # maybe: "①" began that answer, and may be its first point or the student's sign for the part.
        first[t] = f = first[after[t]] if after[t] >= 0 else t
        same = f < t and bool(read[f].segments) and read[f].segments[-1:] == read[t - 1].segments[-1:]
        in_list.append(same and (not read[f].starts or any(opened[f][s] == style[t] for s in read[f].leave)))
        maybe.append(same and not any(own(f, s, style[t]) for s in read[f].leave))

    def move(u: _Unit, froms: Sequence[int], tos: Sequence[int], numbered: bool = False) -> float:
        """The order: the nearest pair of the parts one place and the next cover. A question number
        read on the line makes a jump likely ("10.)", "3.)", "9.)": answered out of order)."""
        if not froms or not tos:
            return 0.0
        share = NAMED_QUESTION if numbered or u.numbered else 1.0
        return -min(order[a][b][0] + order[a][b][1] * share for a in froms for b in tos)

    rows = _rows(units, parts)
    listed = [s if a >= 0 else 0 for s, a in zip(style, after)]       # the kind of list its label can go on with

    def goes_on(t: int, a: int, kind: int) -> Tuple[float, int]:
        """Unit t still in part a, with a list of `kind` running: (score, the list running after it)."""
        if not style[t]:
            return stays[t][a], kind
        if parts[a].node.type in _ONE_CHOICE:
            return stays[t][a], 0          # "(b)", then "(c)": the options of two parts, not a list in one answer
        if listed[t] and (kind == listed[t] or not kind and first[t] == after[t] and 0 < units[after[t]].names[a].support < LABEL_CASE):
            return GOES_ON, style[t]
        # A label that goes on with a count from before this answer begins no list in it.
        return stays[t][a], 0 if own(t, a) else kind if listed[t] else style[t]

    def in_row(t: int, froms: Sequence[int], tos: Sequence[int]) -> float:
        return GOES_ON if rows[t] and any((a, b) in rows[t] for a in froms for b in tos) else 0.0

    def follows(t: int) -> float:
        """From the label reader's place at unit t-1 to its place at unit t."""
        before, now, u = read[t - 1], read[t], units[t]
        stay = GOES_ON if in_list[t] or maybe[t] else max(stays[t][s] for s in now.parts) if now.parts and not now.whole else 0.0
        if not now.starts:
            return stay
        go = joins[t] + move(u, before.leave, now.parts, now.explicit) + (0.0 if in_list[t] else in_row(t, before.leave, now.parts))
        return max(go, stay) if not now.whole and now.parts == before.leave else go

    def back_to_reader(t: int, a: int, running: bool) -> float:
        """From part a to the label reader's place. `running`: the label goes on with the list in this answer."""
        now = read[t]
        if a in now.parts and not now.whole:
            stay = GOES_ON if running else stays[t][a]
            return max(stay, joins[t] + (0.0 if running else in_row(t, (a,), now.parts))) if now.starts else stay
        if not now.parts and not (now.starts and now.explicit):
            return unnamed(units[t])       # the student's line is not dropped to save a jump
        go = joins[t] + move(units[t], (a,), now.parts, now.starts and now.explicit)
        return go + (in_row(t, (a,), now.parts) if now.starts and not running else 0.0)

    departs = [0.0 if passed_over(u, r) else DEPART if r.parts else DEPART_NOWHERE for u, r in zip(units, read)]
    # The parts the label reader was in just before each unit.
    going_on = [set()] + [set() if r.whole else set(r.leave) for r in read[:-1]]

    # Forward: the best score of a path that ends with unit t in each place. `start`: no answer yet.
    none = -1e9
    fwd: List[List[List[float]]] = []      # [unit][place][list running]
    back: List[List[List[Tuple[int, int]]]] = []
    start, left = 0.0, False               # left: the label reader has placed something by now
    for t, u in enumerate(units):
        row = [[none] * len(KINDS) for _ in range(size + 1)]
        ptr = [[(_START, 0)] * len(KINDS) for _ in range(size + 1)]

        def reach(place: int, kind: int, score: float, frm: Tuple[int, int]) -> None:
            if score > row[place][kind]:
                row[place][kind], ptr[place][kind] = score, frm

        reach(READER, 0, start + joins[t] - (0.6 if left else 0.0), (_START, 0))
        for b in states:
            reach(b, opened[t][b], start + enters[t][b] - (0.0 if left else departs[t]), (_START, 0))
        if t:
            prev = fwd[-1]
            for a in states:
                for kind in KINDS:
                    if prev[a][kind] > none:
                        gain, now_kind = goes_on(t, a, kind)
                        reach(a, now_kind, prev[a][kind] + gain, (a, kind))
            # The best way out of every place, and the best one with no list running that the label goes on with.
            out = [max((score, kind) for kind, score in enumerate(prev[a])) for a in states]
            free = [max((score, kind) for kind, score in enumerate(prev[a]) if not kind or kind != listed[t]) for a in states]
            top = sorted(states, key=lambda a: out[a][0], reverse=True)[:14]
            reader = prev[READER][0]
            for a in top:
                reach(READER, 0, free[a][0] + back_to_reader(t, a, False), (a, free[a][1]))
                if listed[t]:
                    reach(READER, 0, prev[a][listed[t]] + back_to_reader(t, a, True), (a, listed[t]))
            reach(READER, 0, reader + follows(t), (READER, 0))
            for b in states:
                for a in top:
                    if a != b:
                        go = enters[t][b] + move(u, (a,), (b,))
                        reach(b, opened[t][b], out[a][0] + go, (a, out[a][1]))
                        if (a, b) in rows[t]:
                            reach(b, opened[t][b], free[a][0] + go + GOES_ON, (a, free[a][1]))
                go = enters[t][b] + move(u, read[t - 1].leave, (b,)) + (0.0 if in_list[t] else in_row(t, read[t - 1].leave, (b,)))
                if b in going_on[t]:       # the same answer goes on: nothing is entered
                    go = max(go if read[t].starts else _NEVER, GOES_ON if in_list[t] or maybe[t] else stays[t][b])
                reach(b, opened[t][b], reader + go - departs[t], (READER, 0))
        for place in range(size + 1):
            for kind in KINDS:
                row[place][kind] += heres[t][place]
        fwd.append(row)
        back.append(ptr)
        # Text before the first answer costs a little, so a labelled first line is not left out.
        start -= 0.6 if u.labels else 0.05
        if read[t].parts and not left:
            start, left = start - DEPART, True

    total, last = max((fwd[-1][place][kind], (place, kind)) for place in range(size + 1) for kind in KINDS)
    if start > total:
        return [_START] * len(units), [0.0] * len(units)
    path = [last]
    for t in range(len(units) - 1, 0, -1):
        place, kind = path[-1]
        path.append(back[t][place][kind] if place != _START else (_START, 0))
    path.reverse()

    # Backward, for the margin: the best score of the rest of the sheet after unit t in each place.
    rest = [[0.0] * len(KINDS) for _ in range(size + 1)]
    rests = [rest]
    for t in range(len(units) - 1, 0, -1):
        u = units[t]
        value = [enters[t][b] + heres[t][b] + rest[b][opened[t][b]] for b in states]
        top = sorted(states, key=value.__getitem__, reverse=True)[:14]
        top += [b for b in {b for _, b in rows[t]} if b not in top]
        reader = heres[t][READER] + rest[READER][0]
        now = [[none] * len(KINDS) for _ in range(size + 1)]
        for a in states:
            leave = max((value[b] + move(u, (a,), (b,)) for b in top if b != a), default=none)
            in_rows = max((value[b] + move(u, (a,), (b,)) + GOES_ON for x, b in rows[t] if x == a != b), default=none)
            home = [back_to_reader(t, a, running) + reader for running in (False, bool(listed[t]))]
            for kind in KINDS:
                gain, then = goes_on(t, a, kind)
                running = bool(kind) and kind == listed[t]
                now[a][kind] = max(gain + heres[t][a] + rest[a][then], leave, home[running], none if running else in_rows)
        leaving = max((value[b] + move(u, read[t - 1].leave, (b,)) + (0.0 if in_list[t] else in_row(t, read[t - 1].leave, (b,)))
                       for b in top if read[t].starts or b not in going_on[t]), default=none)
        for b in going_on[t]:
            leaving = max(leaving, (GOES_ON if in_list[t] or maybe[t] else stays[t][b]) + heres[t][b] + rest[b][opened[t][b]])
        now[READER] = [max(follows(t) + reader, leaving - departs[t])] * len(KINDS)
        rest = now
        rests.append(rest)
    rests.reverse()
    margins = []
    for t, (place, _kind) in enumerate(path):
        if place == _START:
            margins.append(0.0)
            continue
        same = {place} | (set(read[t].parts) if place == READER else set())
        if place in read[t].parts and not read[t].whole:
            same.add(READER)
        other = max((fwd[t][b][kind] + rests[t][b][kind] for b in range(size + 1) if b not in same for kind in KINDS),
                    default=total - 9.0)
        margins.append(max(0.0, total - other))
    return [place for place, _ in path], margins


# ═══════════════════════════════════════════════════════════════════════════════
#  Result
# ═══════════════════════════════════════════════════════════════════════════════

_LONE_RE = re.compile(r"[A-Za-z]|\d{1,3}")


@dataclass
class _Sheet:
    """Everything decided about one answer sheet."""
    written: List[str]                     # its lines, without print
    lines: List[str]                       # … with the labels written one way (student_labels)
    walk: List[ps.AnswerSegment]           # the label reader's segments
    units: List[_Unit]
    paper: _Paper
    read: List[_Read] = field(default_factory=list)
    path: List[int] = field(default_factory=list)                  # the place of every unit
    margins: List[float] = field(default_factory=list)


def map_answers(roots: Sequence[ps.PaperNode], text: str, use_key: bool = True,
                label_conflicts: Optional[Dict[str, str]] = None,
                weights: Optional[Dict[str, float]] = None) -> List[ps.AnswerSegment]:
    """The answer segments of a sheet, in its order (the same as paper_structure.segment_answers).

    Where the label reader is followed, its own segments are returned as they are. A segment placed
    against its label carries the part the label names in `moved_from` (or its question number in
    `renumbered_from`). One that could almost as well be elsewhere, or would be without the model
    answers, has `recovered_heading` set, which asks the teacher to check it."""
    sheet = _decide(roots, text or "", use_key, label_conflicts if label_conflicts is not None else {}, weights)
    if use_key and sheet.path:
        # What only the model answers decide is never sure: the teacher is asked to check it.
        without = _places(_decide(roots, text or "", False, {}, weights))
        for t, place in enumerate(_places(sheet)):
            if place != without[t] and _terms(sheet.units[t].text[sheet.units[t].body:]):
                sheet.margins[t] = 0.0
    segments = _segments(sheet) if sheet.path else sheet.walk
    return _as_written(segments, sheet.written, sheet.lines)


def _decide(roots: Sequence[ps.PaperNode], text: str, use_key: bool, conflicts: Dict[str, str],
            weights: Optional[Dict[str, float]]) -> _Sheet:
    form = _is_booklet(text, ps.clean_answer_sheet(text).split("\n"))
    lines = ps.clean_answer_sheet(_without_boxes(text)).split("\n")
    written = ps.clean_answer_sheet("\n".join(_without_print(lines, form))).split("\n")
    text = "\n".join(sl.plain_labels(roots, written, booklet=form))
    walk = ps.segment_answers(roots, text, weights=weights, label_conflicts=conflicts)
    lines = ps.clean_answer_sheet(text).split("\n")
    blocked = ps._expand_compact_labels(roots, lines, {})
    units, paper = _units(lines, form), _Paper(roots, use_key)
    sheet = _Sheet(written, lines, walk, units, paper)
    if not units or not paper.parts:
        return sheet

    _name_parts(units, paper, written if len(written) == len(lines) else [])
    style, after = _lists(units)
    index = ps.node_index(roots)
    sheet.walk = _own_lists(walk, units, after, index, paper)
    sheet.read = read = _follow(units, lines, sheet.walk, index, paper)
    terms = [_terms(u.text[u.body:]) for u in units]

    def weigh() -> None:
        for u, words, allowed in zip(units, terms, _allowed(units, read, after, paper.parts)):
            u.opens = [_opens(u, p, paper, words) for p in paper.parts]
            u.fits = [_fit(u, p, paper, words, allowed is None or p.rank in allowed) for p in paper.parts]

    weigh()
    path, _ = _decode(units, paper, read, blocked, style, after)
    # Read again, knowing where each part is clearly answered: it is answered in one place.
    homes = _homes(units, path, read, len(paper.parts))
    named = _next_part(units, path, read, after, homes, paper)
    if _run_on(units, path, read, after, paper) or named:
        weigh()
    sheet.path, sheet.margins = _decode(units, paper, read, blocked, style, after, homes)
    return sheet


def _places(sheet: _Sheet) -> List[List[int]]:
    """The parts that every unit was put in."""
    reader = len(sheet.paper.parts)
    return [r.parts if place == reader else [place] if place != _START else [] for place, r in zip(sheet.path, sheet.read)]


def _name_parts(units: Sequence[_Unit], paper: _Paper, written: Sequence[str]) -> None:
    """Which parts the labels of every unit can name, by the way this student writes them."""
    for u in units:
        if (len(u.labels) == 1 and u.labels[0].kind != "q?" and _LONE_RE.fullmatch(u.text)
                and not any(_support(u.labels, p).support for p in paper.parts)):
            u.labels, u.body = [], 0       # "K", "42" on a line of its own, no part of this paper: an answer
    _points(units)
    habit = _habit(units, paper, written)
    for u, goes_on in zip(units, _lists(units)[1]):
        first = u.labels[0] if u.labels else None
        u.numbered = first is not None and first.kind == "q"
        bare_main = LABEL_BARE_MAIN
        if first is not None and first.kind == "num":
            if habit == "worded":
                bare_main, u.bare = LABEL_BARE_WORDED, True
            elif habit == "bare" and goes_on < 0 and first.value > 1 and not u.inline:
                bare_main, u.numbered = LABEL_BARE_ONLY, True
        u.names = [_support([] if u.point else u.labels, p, bare_main) for p in paper.parts]
    _written_again(units, paper)


def _written_again(units: Sequence[_Unit], paper: _Paper) -> None:
    """"Q.1" … "Q.3 (any five)" "Q.1": question 1 again, or the first part of question 3."""
    seen: List[int] = []
    for u in units:
        if not u.labels or u.labels[0].kind != "q" or u.labels[0].value not in paper.numbers:
            continue
        n, latest = u.labels[0].value, max(seen, default=0)
        if n in seen and n < latest and any(p.path[0] == ("main", latest) and p.path[1:2] == [("numeric", n)] for p in paper.parts):
            u.under = latest
            both = [Label("q", latest), u.labels[0]._replace(kind="num"), *u.labels[1:]]
            u.names = [max(own, name._replace(used=name.used - 1)) if name.used > 1 else own
                       for own, name in zip(u.names, (_support(both, p) for p in paper.parts))]
        seen.append(n)


def _as_written(segments: List[ps.AnswerSegment], written: Sequence[str], lines: Sequence[str]) -> List[ps.AnswerSegment]:
    """The answers in the student's own writing: a line whose label was rewritten only to be read
    ("d]" as "d)") and is still in the answer goes back to what the sheet says."""
    if len(written) == len(lines):
        for seg in segments:
            own = {lines[i].strip(): written[i].strip() for i in range(seg.start_line, min(seg.end_line + 1, len(lines)))
                   if lines[i] != written[i]}
            if own:
                seg.text = "\n".join(own.get(line.strip(), line) for line in seg.text.split("\n"))
    return segments


def _segments(sheet: _Sheet) -> List[ps.AnswerSegment]:
    units, path, margins, paper, walk, read = sheet.units, sheet.path, sheet.margins, sheet.paper, sheet.walk, sheet.read
    READER = len(paper.parts)

    def lost_after(t: int) -> bool:
        """The page after unit t could not be read."""
        return t + 1 < len(units) and units[t + 1].after_lost

    home: Dict[int, List[int]] = {}        # the units of each of the label reader's segments
    for t, r in enumerate(read):
        for k in r.segments:
            home.setdefault(k, []).append(t)
    kept = {k for k, at in home.items() if all(path[t] == READER for t in at)
            and all(_holds(walk[k].text, units[t]) for t in at)}         # no line of the student's is lost
    out: List[Tuple[int, int, ps.AnswerSegment]] = []
    done, left_out = set(), []
    i = 0
    while i < len(units):
        if path[i] == READER:
            if not read[i].segments:
                left_out.append(i)
            for k in read[i].segments:
                if k in done:
                    continue
                if k in kept:
                    seg = walk[k]
                    if seg.text.strip():
                        seg.recovered_heading = seg.recovered_heading or min(margins[t] for t in home[k]) < UNSURE_BELOW
                    elif lost_after(home[k][-1]):
                        seg.explicit = False           # not left blank: its answer may be on the lost page
                    out.append((units[i].line, i, seg))
                else:                      # its other lines went to another part, or it lacks one
                    seg = _part_of(walk[k], [units[t] for t in home[k] if path[t] == READER], units[home[k][0]],
                                   read[home[k][0]].parts)
                    out.append((units[i].line, i, seg))
                done.add(k)
            i += 1
            continue
        j = i
        while j + 1 < len(units) and path[j + 1] == path[i]:
            j += 1
        if path[i] != _START:
            # A line with only labels right before another answer is that answer's heading. "d]" alone
            # under "1)" is the option chosen, in a part that asks for one.
            end, choice = j, paper.parts[path[i]].node.type in ps.OBJECTIVE_TYPES
            while end > i and j + 1 < len(units) and units[end].labels and not units[end].text[units[end].body:] \
                    and not units[end].names[path[i]].used and (not choice or any(u.text[u.body:] for u in units[i:end])):
                end -= 1
            alone = end == i and j + 1 < len(units) and units[i].labels and not units[i].text[units[i].body:]
            if not (alone and not choice and not units[i].names[path[i]].used):
                out.append((units[i].line, i, _placed(units[i:end + 1], paper.parts[path[i]], min(margins[i:end + 1]), paper,
                                                      lost_after(j))))
        else:
            chunk = units[i:j + 1]
            out.append((chunk[0].line, i, ps.AnswerSegment(None, _joined(chunk), chunk[0].line, chunk[-1].line,
                                                           chunk[0].page, explicit=False)))
        i = j + 1
    # The label reader leaves out a first copy of an answer written again further down. Anything else it
    # left out is the student's, without a part.
    said = "\n".join(seg.text for _, _, seg in out if seg is not None)
    out += [(units[t].line, t, ps.AnswerSegment(None, units[t].text, units[t].line, units[t].line, units[t].page, explicit=False))
            for t in left_out if not _holds(said, units[t])]
    return [seg for _, _, seg in sorted(out, key=lambda x: x[:2]) if seg is not None]


_WORD_RE = re.compile(r"[^\W_]{3,}")


def _holds(text: str, unit: _Unit) -> bool:
    """The text has the unit's words (its labels may have been cut off)."""
    words = _WORD_RE.findall(unit.text[unit.body:].lower())
    return not words or sum(w in text.lower() for w in words) >= 0.6 * len(words)


def _joined(units: Sequence[_Unit], first: Optional[str] = None) -> str:
    texts, line = [units[0].text if first is None else first], units[0].line
    for u in units[1:]:
        if u.line == line:
            texts[-1] = f"{texts[-1]} {u.text}".strip()
        else:
            texts.append(u.text)
            line = u.line
    return "\n".join(t.strip() for t in texts if t.strip())


def _part_of(seg: ps.AnswerSegment, units: List[_Unit], first: _Unit, parts: Sequence[int]) -> ps.AnswerSegment:
    """The label reader's segment with only the lines that stayed in it."""
    body = None
    if units[0] is first and first.line == seg.start_line and seg.explicit:
        head = seg.text.split("\n", 1)[0].strip()
        used = max((first.names[s].used for s in parts), default=0)
        if head and first.text.endswith(head):
            body = head                    # cut where the label reader cut it
        else:
            body = _after(first, used) if used else first.text[first.body:]
    return replace(seg, text=_joined(units, body), start_line=units[0].line, end_line=units[-1].line, page=units[0].page)


def _placed(units: List[_Unit], part: _Part, margin: float, paper: _Paper, lost_next: bool) -> Optional[ps.AnswerSegment]:
    """The answer to `part` made of these lines."""
    while len(units) > 1 and units[0].labels and not units[0].text[units[0].body:]:
        head, units = units[0], units[1:]  # its heading, on lines of its own ("Q.1A", "1)")
        if not units[0].labels or not units[0].names[part.rank].used:
            units[0] = _with_labels_of(head, units[0])
    first = units[0]
    used = first.names[part.rank].used
    named = _named_elsewhere(first, part, first.names[part.rank].support, paper)
    body = first.text
    if used and first.labels[used - 1].end <= len(first.text):
        body = _after(first, used)         # the part's own label goes, "(B)" or "i)" after it stays
    elif named is not None and first.names[named.rank].used:
        body = _after(first, first.names[named.rank].used)
    how, moved, renumbered = "label", None, None
    if not used or named is not None:
        how = "content"
        if named is not None:
            if named.path[0] == part.path[0]:
                moved = named.node.id
            elif first.labels[0].kind == "q":
                renumbered = f"Q.{first.labels[0].value}"
    text = _joined(units, body)
    if not text:
        # A label with nothing after it: left blank, when it names the part itself and the page after
        # it was read. "Q.2" alone says nothing about 2 (a).
        whole = used and first.labels[used - 1].value == part.path[-1][1] and len(first.labels) >= 1
        if lost_next or not whole or (len(part.path) > 1 and first.labels[used - 1].kind == "q"):
            return None
    return ps.AnswerSegment(part.node.id, text, first.line, units[-1].line, first.page, explicit=bool(first.labels),
                            moved_from=moved, how=how, renumbered_from=renumbered,
                            recovered_heading=bool(text) and margin < UNSURE_BELOW and not (moved or renumbered),
                            sure=margin >= UNSURE_BELOW)


def _with_labels_of(head: _Unit, unit: _Unit) -> _Unit:
    """A line under a heading of its own: the heading's labels say what it answers, none are cut from it."""
    return replace(unit, names=head.names, labels=[lb._replace(end=0) for lb in head.labels])


def _after(unit: _Unit, used: int) -> str:
    body = unit.text[unit.labels[used - 1].end:]
    guide = _GUIDE_RE.match(body)
    return body[guide.end():] if guide else body


def _named_elsewhere(unit: _Unit, part: _Part, support: float, paper: _Paper) -> Optional[_Part]:
    """The part the written label names, when it is clearly not `part`: of the same question first."""
    others = [p for p in paper.parts if p is not part and unit.names[p.rank].support >= max(LABEL_CASE, support + 0.5)]
    if not others:
        return None
    return min(others, key=lambda p: (p.path[0] != part.path[0], -unit.names[p.rank].support, abs(p.rank - part.rank)))
