"""
answer_points.py — a written answer piece by piece, and the marks its right pieces earn.

A small model asked for a mark guesses, and guesses low: almost every 3-mark answer got 2,
almost every 2-mark answer 1. Asked about one statement at a time ("is this right?") it is far
more reliable. So the marker (pipeline6._model_text_marks) works in three steps:

    1. code cuts the student's answer into numbered pieces (answer_pieces);
    2. the model says of each piece which marking line it answers and how likely it is right
       (check_pieces). Each piece is judged on its own: in one reply for all of them, one "wrong"
       makes the next ones "wrong" too. Only a doubtful piece is seen in the light of the others;
    3. code works out the marks: how many right points each marking line got (line_marks).

The model can only judge a piece, so it cannot give marks for something the student never
wrote (it used to copy points out of the model answer). Code also compares every piece with the
model answer's own points (agreement): a piece that says what the model answer says is right
even when the model is unsure, and one that says the opposite ("without oxygen" for "with
oxygen") never counts as the same.

Pure Python (no model, no torch), unit-tested on its own (tests/test_answer_points.py).
"""

from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import marking_plan as mp
import paper_structure as ps
import science_text as st

MAX_PIECES = 14           # a longer answer: its last pieces go together
NAME_WORDS = 3            # "ear muscles", "wisdom teeth": a name in a list of names
_STEP = "\x01"            # marks a line that is a step of a chart (inside answer_pieces)

# A list label, an arrow or a bullet before a statement: "ii)", "(a)", "3.", "→", "①".
_LABEL_RE = re.compile(r"^\s*(?:[→⇒➔➢►▪•●○*>\-–—]+\s*)*(?!(?:e\.\s?g|i\.\s?e)\b)(?:\(?(?:[ivxIVX]{1,5}|\d{1,2}|[a-hA-H])\s*[.)\]]{1,2}(?=\s|[^\W\d_]|$)|[①-⑳])?\s*")
_NOTHING_RE = re.compile(r"^[\W_]*$|^\W*(?:Q\.?\s*No|Ans(?:wer)?|उत्तर|प्र\.?\s*क्र|hence|so|therefore|thus|because|and|also|then|etc|now|ex|e\.?g|examples?|for\s+example|इसलिए|म्हणून|لذلك)\W*$",
                         re.IGNORECASE)
# A list label alone on its line: "iii" (the text went on elsewhere), "2" (it stands on the next line).
_BARE_LABEL_RE = re.compile(r"^\W*(?:i{1,3}j?|iv|v|vi{1,3}j?|ix|x|II|III|IV|VI{1,3}|IX)\W*$")
_BARE_NUMBER_RE = re.compile(r"^\W*([1-9]|[a-h])\W*$")
# The vowel signs of the Indic scripts: part of a word, but no letters for a pattern ("होते.").
_SIGNS = "".join(f"{chr(b)}-{chr(b + 3)}{chr(b + 0x3a)}-{chr(b + 0x3c)}{chr(b + 0x3e)}-{chr(b + 0x4f)}{chr(b + 0x51)}-{chr(b + 0x57)}{chr(b + 0x62)}{chr(b + 0x63)}"
                 for b in range(0x0900, 0x0D80, 0x80))
# The end of a sentence; the next list label in a line ("… cells. ii) used in …"), or a circled number.
_SENTENCE_RE = re.compile(rf"(?:(?<=[^\W\d_][.?!;])|(?<=[{_SIGNS}][.?!;])|(?<=[)\]\"'”’][.?!;]))\s+(?=[^\W_]|[(\[\"“①-⑳])|(?<=[।॥؟])\s*(?=\S)|(?<=[^\W_])\s*(?=[②-⑳])"
                          r"|\s+(?=\(?(?:ii|iii|iv|v|vi|vii|viii|ix|[2-9])(?:\)|\.(?!\d))\s*\S)|\s+(?=[•▪●]\s*\S)"
                          r"|\s+(?=\(?1[.)]\s*[^\W\d_].*?\s\(?2[.)]\s*\S)|\s+(?=\(?i[.)]\s*[^\W\d_].*?\s\(?ii[.)]\s*\S)")
_ABBREVIATION_RE = re.compile(r"(?:\b(?:e\.?g|i\.?e|eg|ex|etc|vs|no|fig|approx|dr|mr|mrs|st|sp)|\b[A-Z])\.$", re.IGNORECASE)
# One sentence that answers two things: "… is a mammal and it has hair", "class - reptile  feature - dry
# skin", "…, for example BT cotton". Cut there when the question asks for more than one thing.
_CLAUSE_RE = re.compile(r",?\s+(?:and|but)\s+(?=(?:it|they|he|she|its|their|these|this|also|is|are|has|have|was|were|can)\b)"
                        r"|[,;(]?\s*(?=\b(?:for\s+example|e\.\s?g\.|such\s+as|(?:examples?|ex)\s*[:=.\-–])\s*\S)"
                        r"|\s*,\s*(?=(?:which|it|they|class|phylum)\b)"
                        r"|\s+(?=(?:और|तथा|एवं|व|आणि)\s+(?:यह|ये|वह|वे|इसका|इसके|हे|ते|त्याचे)\s)", re.IGNORECASE)
# A name and what is said of it: "Mammalia : They have mammary glands", "Planaria -> Platyhelminthes -> flat
# body", "Scorpion from phylum Arthropoda". Cut there when one thing of each is asked for (a class, a feature).
_NAME_THEN_RE = re.compile(r"\s*(?:-+>|=+>|→|⇒)\s*|(?<=[^\W\d_])\s*(?::-?|–|\s-)\s*(?=(?:they|it|he|she|its|their|these|this|the|has|have|is|are)\s)"
                           r"|\s+(?=(?:from|of|in|belongs?\s+to)\s+(?:the\s+)?(?:class|phylum|kingdom|family|genus|group)\b)", re.IGNORECASE)
# What stands before an answer as its heading: no name, and no answer by itself.
_HEADINGS = ("definition meaning reason example use function feature character characteristic property class phylum kingdom type name answer"
             " explanation significance importance advantage disadvantage step point note because")
_HEADING_RE = re.compile(rf"(?:{'|'.join(_HEADINGS.split())})s?\s*[:=\-–]", re.IGNORECASE)        # "phylum : Arthropoda" on a line of its own
_NAMED_VALUE_RE = re.compile(rf"\s+(?=(?:[^\W\d_]|[{_SIGNS}]){{4,}}\s*(?:[:=]|[-–]\s)\s*\S)")
_NAME_SEP_RE = re.compile(r"\s*[,;،/]\s*|\s+(?:and|&|or|और|तथा|एवं|व|आणि|و)\s+|\s+و(?=ال)")
# A heading with its entries: "Causes: clearing land for farming, cutting trees for wood and paper, forest fires".
_ENTRIES_RE = re.compile(r"^(?P<head>[^:,،;]{2,60}):\s*(?P<entries>[^:]+)$")
ENTRY_WORDS = 8
_RUNS_ON_RE = re.compile(r"\b(?:because|since|so|which|that|it|they|this|these|then)\b|(?<!\S)(?:क्योंकि|इसलिए|कारण|لأن)(?!\S)", re.IGNORECASE)      # … a sentence with commas


_EXAMPLE_RE = re.compile(r"^(?:for\s+example|e\.?\s?g|examples?|ex|such\s+as)\b\s*[.:=,\-–]*\s*", re.IGNORECASE)
_SUBJECT_END_RE = re.compile(r"\s+(?:are|is|were|like|namely|include[sd]?)\s+(?:the\s+|as\s+)?|\s*[:=]\s*|\s+(?:हैं|है|आहेत)(?=\W*$)", re.IGNORECASE)


def _body(piece: str) -> str:
    return _LABEL_RE.sub("", piece, count=1).strip()


# "respect our flag", "keep the rivers", "save water": something to do, no name.
_TO_DO_RE = re.compile(r"^(?:keep|use|save|plant|protect|respect|stop|avoid|make|take|give|grow|reduce|reuse|recycle|wash|drink|eat|help|follow|obey|pay|cut|put|apply|add|clean"
                       r"|build|control|ban|throw|switch|turn|do|don[’']?t|never|always)\b(?=\s)"
                       r"|(?<!\bof)(?<!\bin)(?<!\bon)(?<!\bby)(?<!\bto)(?<!\bfor)(?<!\bwith)(?<!\bfrom)(?<=\w)\s+(?:the|an?|our|your|their|his|her|its|my)\s", re.IGNORECASE)


def _name_list(text: str, in_sentence: bool = True, question: str = "") -> List[str]:
    """"Appendix, wisdom teeth and tail bone" → the three names. With `in_sentence` also "Appendix and ear
    pinnae are vestigial organs", "Two examples are BT cotton and golden rice" → the names, one with the
    rest of the sentence when that says more than the question. [] when it is not a list of names."""
    def names_in(s: str) -> List[str]:
        names = [n.strip(" .:-–") for n in _NAME_SEP_RE.split(s) if n]
        names = [n for n in names if sum(ch.isalpha() for ch in n) >= 2]
        to_do = sum(bool(_TO_DO_RE.search(n)) for n in names)            # "keep the rivers and forests clean" is one thing
        return names if len(names) >= 2 and all(len(n.split()) <= NAME_WORDS for n in names) and to_do in (0, len(names)) else []

    body = _EXAMPLE_RE.sub("", _body(text), count=1)
    names = names_in(body)
    if names and (in_sentence or not mp.SENTENCE_WORD_RE.search(body)):
        return names
    m = _SUBJECT_END_RE.search(body) if in_sentence else None
    if not m:
        return []
    names, rest = names_in(body[:m.start()]), body[m.start():]
    if names:
        return names if repeats_question(rest, question) else names[:-1] + [names[-1] + rest]
    names, head = names_in(body[m.end():]), body[:m.end()]
    return names if not names or repeats_question(head, question) else [head + names[0]] + names[1:]


def _clauses(sentence: str, one_each: bool = False, question: str = "") -> List[str]:
    """The statements of one sentence, for a question that asks for more than one thing. `one_each`: one
    of each thing, so a name and what is said of it are two answers, not one entry of a list."""
    out = []
    for part in _CLAUSE_RE.split(sentence):
        # "class - reptile  feature - dry skin"; one value alone ("Stem cells: …") is not cut.
        named = [m.start() for m in _NAMED_VALUE_RE.finditer(" " + part)]
        cuts = [0] + ([c - 1 for c in named if c > 1] if len(named) > 1 else []) + [len(part)]
        for bit in (part[a:b].strip(" ,;") for a, b in zip(cuts, cuts[1:])):
            start = 0
            formula = re.search(r"[+\d]", bit)           # "Zn + H2SO4 → ZnSO4 + H2" stays whole
            for m in _NAME_THEN_RE.finditer(bit) if one_each and not formula else ():
                # "characteristic - they are warm blooded": a heading, or a word of the question, stays with its answer.
                if _beyond(_tokens(_body(bit[start:m.start()])), _asked(f"{question} {_HEADINGS}")):
                    out.append(bit[start:m.start()].strip(" ,;"))
                    start = m.end()
            out.append(bit[start:])
    return [p for p in out if not _NOTHING_RE.match(_body(p))] or [sentence]


# A box of a flow chart as the OCR writes it (mermaid): P1["Air, water"], A(Sun), B{Yes?}; an arrow.
_BOX_RE = re.compile(r"([\w.\-]+)\s*[\[({>]+\s*(?:\"([^\"]*)\"|([^\[\](){}\"]*))\s*[\])}]+")
_ARROW_RE = re.compile(r"\s*(?:--[^->\n]*)?--+>\s*(?:\|[^|\n]*\|\s*)?")
_CHART_RE = re.compile(r"```(?:\w+\n)?(.*?)```|((?:^[^\n]*--+>[^\n]*(?:\n|\Z))+)", re.DOTALL | re.MULTILINE)


def chart_steps(text: str) -> List[str]:
    """The steps of the flow charts in an answer, a statement for each arrow: "Producer → Plants"."""
    steps: List[str] = []
    for m in _CHART_RE.finditer(text or ""):
        chart = re.sub(r'"[^"]*"', lambda q: q.group(0).replace("\n", " "), m.group(1) or m.group(2) or "")
        names = {b.group(1): re.sub(r"\s+", " ", b.group(2) if b.group(2) is not None else b.group(3)).strip()
                 for b in _BOX_RE.finditer(chart)}
        for line in chart.split("\n"):
            boxes = [re.match(r"\s*([\w.\-]+)", part) for part in _ARROW_RE.split(line)]
            steps.extend(f"{names.get(a.group(1)) or a.group(1)} → {names.get(b.group(1)) or b.group(1)}"
                         for a, b in zip(boxes, boxes[1:]) if a and b)
    return list(dict.fromkeys(steps))


def answer_pieces(text: str, names_asked: bool = False, several_asked: bool = False, most: int = MAX_PIECES,
                  question: str = "", one_each: bool = False) -> List[str]:
    """The student's answer in separate statements, in its order: its lines, list entries and
    sentences. A line that goes on in the next one stays whole; a table row is one piece, a flow chart
    one for each arrow, a list of names one for each name. `names_asked`: the question wants names, so
    "Appendix and wisdom teeth are useless" is two pieces. `several_asked`: it asks for more than one
    thing, so "a mammal and it has hair" is two; `one_each`: one of each, so "Mammalia: it has hair" is."""
    lines: List[str] = []
    whole: Set[int] = set()                 # the lines that are not cut: steps of a chart
    open_line = False
    label = ""                              # a label that stood alone on the line before

    def chart(m: "re.Match[str]") -> str:
        steps = chart_steps(m.group(0))
        return "\n" + "\n".join(f"{_STEP}{s}" for s in steps) + "\n" if steps else m.group(0)

    for raw in _CHART_RE.sub(chart, text or "").split("\n"):
        s = raw.strip()
        if s.startswith(_STEP):
            whole.add(len(lines))
            lines.append(s[1:])
            open_line = False
            continue
        if s.startswith("```") or re.match(r"(?:graph|flowchart)\s+(?:TD|TB|LR|RL|BT)\b", s):
            open_line = False
            continue
        if _NOTHING_RE.match(_body(s)) or _BARE_LABEL_RE.match(s):
            open_line = open_line and not s
            continue
        if _BARE_NUMBER_RE.match(s) and not label:
            label, open_line = s, False
            continue
        if label:
            s, label = f"{_BARE_NUMBER_RE.match(label).group(1)}) {s}", ""
        # Handwriting wraps: no full stop, and the next line starts small.
        labelled = _body(s) != s
        names = names_asked and lines and max(len(s.split()), len(_body(lines[-1]).split())) <= NAME_WORDS      # one on each line
        if open_line and lines and not labelled and not names and not _HEADING_RE.match(s) and s[:1].islower() and "|" not in s + lines[-1]:
            lines[-1] = f"{lines[-1]} {s}"
        else:
            lines.append(s)
        open_line = not re.search(r"[.?!;:।|]\s*$", s)
    if label:                               # no line after it: it is no label
        lines.append(label)
    pieces: List[str] = []
    for n, line in enumerate(lines):
        if n in whole or "|" in line:
            pieces.append(line)
            continue
        start, bits = 0, []
        for m in _SENTENCE_RE.finditer(line):
            if _ABBREVIATION_RE.search(line[:m.start()]):
                continue
            bits.append(line[start:m.start()])
            start = m.end()
        bits.append(line[start:])
        for bit in (b.strip() for b in bits):
            if _NOTHING_RE.match(_body(bit)):
                continue
            for part in _clauses(bit, one_each, question) if several_asked else [bit]:
                pieces.extend(_name_list(part, names_asked, question) or [part])
    most += len(whole)
    if len(pieces) > most:
        pieces = pieces[:most - 1] + [" ".join(pieces[most - 1:])]
    return pieces


# ── What the model answer says, and whether a piece says the same ──

# Words that turn a statement round. Two statements agree only when both have one, or neither.
_NEGATION_RE = re.compile(
    r"\b(?:no|not|without|never|neither|nor|none|cannot|absence|absent|lack|lacks|lacking|shortage|scarcity|deficien\w*|deplet\w*|incomplet\w*|partial\w*"
    r"|unable|except|non)\b|n[’']t\b"
    r"|नहीं|नही|बिना|रहित|अनुपस्थिति|नाही|शिवाय|विना|(?<!\w)(?:لا|ليس|ليست|بدون|غير|عدم|لم|لن)(?!\w)", re.IGNORECASE)
# … and a rule that forbids something: "Stop hunting", "Ban on hunting", "Do not hunt". Not "platelets stop the bleeding".
_FORBIDS_RE = re.compile(r"(?:stop(?:ping)?|avoid(?:ing)?|ban(?:ning)?|prohibit\w*|prevent(?:ing)?)\b", re.IGNORECASE)
# Two sides of a pair: a statement with a word of the one turns round a statement with a word of the other.
# "*" = the word in all its forms ("increases", "increased").
_OPPOSITES = [tuple(frozenset(side.split()) for side in pair.split(" / ")) for pair in """
    more most high higher highest greater greatest maximum increase* अधिक ज्यादा / less least low lower lowest lesser fewer minimum decrease* कम
    large larger largest big bigger biggest / small smaller smallest tiny
    hot hotter warm warmer / cold colder cool cooler
    heat* / cool* cold
    before / after
    inside internal inner / outside external outer
    upper top / lower bottom
    above / below
    up upward upwards / down downward downwards
    first start beginning / last end
    male / female
    positive / negative
    useful functional / useless nonfunctional
    created create / destroyed destroy
    good better best / bad poor worse worst
    rich richer / poor poorer
    fast faster quick quickly / slow slower slowly
    strong stronger hard harder / weak weaker soft softer
    heavy heavier / light lighter
    long longer / short shorter
    thick thicker / thin thinner
    wide wider broad broader / narrow narrower
    deep deeper / shallow shallower
    smooth smoother / rough rougher
    wet moist damp humid / dry drier
    shiny bright / dull dark
    clean pure / dirty polluted impure
    full / empty
    completely complete fully / incompletely incomplete partially
    rise* rose risen / fall* fell
    expand* / contract*
    attract* / repel*
    gain* / lose* loss lost
    absorb* / release* emit*
    melt* / freeze* froze frozen
    push* / pull*
    import* / export*
    buy* bought / sell* sold
    success successful succeed* / fail* failure
    same / different
    free / fixed
    north northern / south southern
    east eastern / west western
    urban / rural
    ancient / modern
    natural / artificial
    summer / winter
    birth / death
    acid acids acidic / base bases alkali alkalis alkaline
    anode / cathode
    artery arteries / vein veins
    concave / convex
    producer producers / consumer consumers
    herbivore herbivores / carnivore carnivores
""".strip().split("\n")]
# "a large amount of energy" is more of it, not something large.
_AMOUNT_RE = re.compile(r"\b(?:(large|larger|big|great|greater|huge)|small|smaller|little)\s+(?:amounts?|quantity|quantities|numbers?)\b", re.IGNORECASE)
_PLAIN_WORDS = set("""make makes made making do does did done get gets got use uses used using take takes taken give gives given call calls called
 known say says said such some many much very more other another only same like when while then hence therefore thus because so it is was be been being our
 your my we you he she should must may might would could each every all both been not no without never nor none cannot etc eg ie occur occurs happen happens
 thing things type types help helps belong belongs cause causes caused causing betn betwn btw bcoz bcz bcos coz""".split())


_IRREGULAR = dict(pair.split("/") for pair in (
    "leaves/leaf lives/life teeth/tooth feet/foot mice/mouse children/child women/woman men/man fungi/fungus phyla/phylum algae/alga nuclei/nucleus ova/ovum gases/gas"
    " larvae/larva length/long strength/strong depth/deep oxidation/oxidise oxidize/oxidise oxidized/oxidise oxidised/oxidise").split())


def _stem(word: str) -> str:
    """A word without its ending, for the comparison of spellings."""
    word = _IRREGULAR.get(word, word)
    if not word.isascii() or len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 5 and word not in ("species", "series"):
        word = word[:-3] + "y"
    elif word.endswith(("sses", "xes", "ches", "shes", "zes", "ruses")):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for suffix in ("ization", "isation", "ation", "asion", "aton", "ingly", "ing", "ied", "edly", "ed", "ly", "al", "e"):
        if word.endswith(suffix) and len(word) - len(suffix) >= (5 if suffix == "al" else 4):
            return word[:-len(suffix)]
    return word


# The endings of one word in its forms, after at least so many same letters: "leg" / "legs", "move" / "moving",
# "digest" / "digestion", "reduce" / "reduction", "absorb" / "absorption", "expand" / "expansion".
_FORMS = [(least, frozenset(endings.split("|"))) for least, endings in (
    (3, "|s|es"), (3, "e|es|ed|ing|er|ers"), (4, "|s|es|ed|ing|er|ers|th|ment|ments"), (4, "ate|ates|ated|ating|ation|ations|ator|ators"),
    (5, "|e|s|es|ed|ing|ion|ions|ive|ation|ations|atory|ory|able|ance|ant|ants|ence|ent|ity|ous|ly|y|ness|ition|isation|ization|ic|al|ally"),
    (5, "|e|es|ed|ing|tion|tions|ption|ptions"), (4, "b|bs|bed|bing|ption"), (3, "de|des|ded|ding|d|ds|sion|sions"), (4, "t|ts|ted|ting|sion|ssion"),
    (4, "y|ies|ied|ying|ication|ications"), (5, "e|es|ed|esis|etic|is"))]


def _one_root(a: str, b: str) -> bool:
    """Two forms of one word."""
    same = len(os.path.commonprefix([a, b]))
    short, long = sorted((a, b), key=len)
    if same == len(short) >= 3 and long[same:same + 1] == short[-1] and long[same + 1:] in ("ing", "ed", "er", "ers"):
        return True                         # "dig" / "digging"
    return any(a[:n] == b[:n] and a[n:] in endings and b[n:] in endings
               for least, endings in _FORMS for n in range(max(least, same - 2), same + 1))


@lru_cache(maxsize=100000)
def _poles(word: str) -> FrozenSet[Tuple[int, int]]:
    """On which side of which pair of opposites a word is."""
    return frozenset((n, side) for n, pair in enumerate(_OPPOSITES) for side in (0, 1)
                     if any(word == w.rstrip("*") or w.endswith("*") and _one_root(word, w[:-1]) for w in pair[side]))


def _opposite(a: Iterable[str], b: Iterable[str]) -> bool:
    """One text has only the one side of a pair, the other text only the other side."""
    pa, pb = ({p for w in words for p in _poles(w)} for words in (a, b))
    return any((n, 1 - side) in pb and (n, 1 - side) not in pa and (n, side) not in pb for n, side in pa)


def _tokens(text: str) -> List[str]:
    """The words of a text that say something, each once (not "gland" and "glands")."""
    words: Dict[str, str] = {}
    for w in ps.content_tokens(st.plain_science(text or "")):
        if w not in _PLAIN_WORDS:
            w = mp.without_article(w)
            words.setdefault(_stem(w), w)
    return list(words.values())


_SOUNDS = [(re.compile(p), s) for p, s in (("ph", "f"), ("x", "ks"), ("c(?=[eiy])", "s"), ("[cq]", "k"), ("z", "s"), ("y", "i"), ("j", "g"), (r"(.)\1+", r"\1"))]


@lru_cache(maxsize=100000)
def _sound(word: str) -> str:
    """A word as it sounds: "appendix" and "appendecs", "mammary" and "mamriy" are nearly the same."""
    for pattern, sound in _SOUNDS:
        word = pattern.sub(sound, word)
    return word


@lru_cache(maxsize=200000)
def _same_word(a: str, b: str) -> bool:
    """The same word, another form of it ("digest" / "digestion") or its near spelling ("chlorophyl",
    "ruminanents") — never another term that looks like it ("aerobic" / "anaerobic", "mitosis" / "meiosis")."""
    if a == b or _poles(a) & _poles(b):             # "bad" / "poor"
        return True
    if a.isdigit() or b.isdigit() or mp.other_term(a, b):
        return False
    if _one_root(a, b):
        return True
    a, b = _stem(a), _stem(b)
    if a == b:
        return True
    if min(len(a), len(b)) < 4 or mp.other_term(a, b):
        return False
    if a.startswith(b) or b.startswith(a):
        longer, shorter = max(len(a), len(b)), min(len(a), len(b))
        return shorter >= 5 and shorter >= 0.7 * longer      # mammal / mammalia, not organ / organism
    sa, sb = _sound(a), _sound(b)
    near = max(difflib.SequenceMatcher(None, x, y, autojunk=False).ratio() for x, y in ((a, b), (sa, sb)))
    if near >= (0.8 if min(len(a), len(b)) >= 6 else 0.86):
        return True
    # Only the vowels are others ("memmery", "mamelia"): the consonants of a longer word tell it.
    ca, cb = (re.sub(r"(?<=.)[aeiou]", "", s) for s in (sa, sb))
    return ca == cb and len(ca) >= 3 and min(len(a), len(b)) >= 6 and abs(len(sa) - len(sb)) <= 2


def _words(text: str) -> Set[str]:
    text = _AMOUNT_RE.sub(lambda m: "more" if m.group(1) else "less", text or "")
    return set(re.findall(rf"(?:[^\W\d_]|[{_SIGNS}])+", text.lower()))


_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")


_THAN_RE = re.compile(r"^(.*?)\bthan\b(.*)$", re.IGNORECASE | re.DOTALL)


def _other_way_round(a: str, b: str) -> bool:
    """Two comparisons with their sides changed: "sound is faster than light" / "light is faster than sound",
    also when one of them does not name the other side: "light is faster"."""
    ma, mb = _THAN_RE.match(a), _THAN_RE.match(b)

    def share(x: Sequence[str], y: Sequence[str]) -> bool:
        return any(_same_word(w, v) for w in x for v in y)
    if ma and mb:
        (one, two), (three, four) = ((_tokens(side) for side in m.groups()) for m in (ma, mb))
        return share(one, four) and share(two, three) and not share(two, four)
    if not ma and not mb:
        return False
    one, two = (_tokens(side) for side in (ma or mb).groups())
    other = _tokens(b if ma else a)
    at = next((i for i, w in enumerate(one) if _poles(w) or w.endswith("er")), 0)        # "the rebels | had better guns"
    return at > 0 and share(one[at:at + 1], other) and share(two, other) and not share(one[:at], other)


def _negated(text: str) -> bool:
    return bool(_NEGATION_RE.search(text) or _FORBIDS_RE.match(_body(text)))


def _contradicts(a: str, b: str) -> bool:
    """One of the two is turned round: "without oxygen" / "with oxygen", "more energy" / "less energy",
    "38 molecules" / "2 molecules", "sound is faster than light" / "light is faster than sound"."""
    if _negated(a) != _negated(b):
        return True
    na, nb = set(_NUMBER_RE.findall(_body(a))), set(_NUMBER_RE.findall(_body(b)))
    if na and nb and not na & nb:
        return True
    return _opposite(_words(a), _words(b)) != _other_way_round(a, b)     # "sound is slower than light" says what "light is faster than sound" says


def turned_round(a: str, b: str) -> bool:
    """Two texts that are word for word the same but for a word that changes what they say: "not" more or
    less, "less" for "more", "anaerobic" for "aerobic"."""
    wa, wb = (re.findall(rf"(?:\w|[{_SIGNS}])+", ps.fold_arabic(t).lower()) for t in (a, b))
    for same, i1, i2, j1, j2 in difflib.SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes():
        x, y = wa[i1:i2], wb[j1:j2]
        if same == "equal":
            continue
        if bool(_NEGATION_RE.search(" ".join(x))) != bool(_NEGATION_RE.search(" ".join(y))):
            return True
        if _opposite(x, y):
            return True
        for u, v in zip(x, y):
            u, v = (w if w.isascii() else ps._skeleton(w) for w in (u, v))
            if min(len(u), len(v)) >= 4 and mp.confusable(u, v):
                return True
    return False


# A question whose own words can be the answer: "Is a whale a fish or a mammal?", "Find the odd one
# out", "Do plants respire at night?". For any other one, its own words again say nothing.
_OFFERS_ANSWER_RE = re.compile(
    r"\b(?:or|either|whether|odd|choose|select|true|correct|agree|which\s+(?:one|of|is|are|among))\b"
    r"|(?:^|[.?!;:]\s*)(?:is|are|was|were|do|does|did|can|could|will|would|has|have|should)\s"
    r"|(?<!\S)(?:या|अथवा|किंवा|أم|هل)(?!\S)|(?:^|[।.?]\s*)क्या\s", re.IGNORECASE)


def _asked(question: str) -> List[str]:
    """The words of the question, "eco-friendly" also in one word."""
    joined = re.findall(r"[^\W\d_]{2,}(?:-[^\W\d_]{2,})+", question or "")
    return _tokens(question) + _tokens(" ".join(w.replace("-", "") for w in joined))


def _in_one(words: Sequence[str], others: Sequence[str]) -> List[str]:
    """Two words that the other text writes as one: "jelly fish" → "jellyfish"."""
    whole, out = {_stem(o) for o in others}, []
    for w in words:
        if out and _stem(out[-1] + w) in whole:
            out[-1] += w
        else:
            out.append(w)
    return out


def _beyond(words: Sequence[str], asked: Sequence[str]) -> List[str]:
    """The words the question does not have."""
    return [w for w in _in_one(words, asked) if not any(_same_word(w, q) for q in _in_one(asked, words))]


def repeats_question(piece: str, question: str) -> bool:
    """A piece that only says the question again ("Hence, our body gets irritated by jellyfish",
    "Uses of stem cells:"). Never for a question whose own words can be the answer."""
    words = _tokens(_body(piece))
    return bool(words) and not _OFFERS_ANSWER_RE.search(question or "") and not _beyond(words, _asked(question))


def _entries(point: str) -> List[str]:
    """"Causes: clearing land, cutting trees for wood, forest fires" → each of them; any other text as it is."""
    m = _ENTRIES_RE.match(_body(point))
    entries = [re.sub(r"^(?:and|or|और|तथा|व|आणि|و)\s+", "", e.strip(" .")) for e in re.split(r"\s*[,،;]\s*", m.group("entries"))] if m else []
    listed = len(entries) >= 3 and all(e and len(e.split()) <= ENTRY_WORDS and not _RUNS_ON_RE.search(e) for e in entries)
    return entries if listed else [point]


def key_points(model_answer: str, question: str = "") -> List[str]:
    """The separate points of a model answer: the entries of its lists, the cells of its table, else
    its sentences; with the text before the list. Its closing line that says the question again
    ("So, peripatus is a connecting link …") is no point, unless the model answer has nothing else."""
    text = re.sub(r"\[(?:diagram|image|figure)[^\]]*\]", " ", model_answer or "", flags=re.IGNORECASE)
    cells = [c for c in re.split(r"\s*\|\s*", text) if c.strip()]
    points: List[str] = []
    for cell in cells if len(cells) > 2 else [text]:
        head, items = mp.key_list(cell)
        for part in [head] + items if items else [cell]:
            points.extend(p for piece in answer_pieces(part, most=40) for p in _entries(piece))
    points = [p for p in (_body(p).strip(" .;,:\"“”") for p in points) if p and _tokens(p)]
    return [p for p in points if not repeats_question(p, question)] or points if question else points


_BREAKS_OFF_RE = re.compile(r"\b(?:or|and|the|an?|is|are|was|were|of|to|by|in|with|for|from|either|because|that|which|when)\W*$", re.IGNORECASE)


# Where a long statement goes on with another one: "… does not pollute and wind is there all the time".
_PART_RE = re.compile(r"\s*[,;:]\s+|\s+(?:and|but|hence|so|thus|therefore|because|since|as|which|when|while|whereas)\s+|\s+(?:और|तथा|इसलिए|क्योंकि|आणि)\s+", re.IGNORECASE)
PART_COUNTS = 0.9          # a part of a statement that says a point, against the whole statement saying it


def agreement(piece: str, points: Sequence[str], question: str = "") -> Tuple[float, int]:
    """How far a piece says what one point of the model answer says, 0–1, and which point (−1: none).

    The share of the piece's own words (those the question does not have) that are in the point,
    weighed down when the piece has much less than the point. A piece that has the whole point says
    it, whatever else it adds. A point that says the opposite does not count at all, and a line that
    breaks off ("bioremediation means either absorption or") says none. A table row is compared with the
    rows of the model answer, cell by cell."""
    if _BREAKS_OFF_RE.search(piece):
        return 0.0, -1
    if "|" in piece:
        cells = [cell for cell in re.split(r"\s*\|\s*", _body(piece)) if _tokens(cell)]
        best, which = 0.0, -1
        for row in [cells, cells[1:]] if len(cells) > 2 else [cells]:       # the first column may say what is compared
            for i in range(0, len(points) - len(row) + 1, len(row)) if row else ():
                fit = sum(agreement(cell, [point], question)[0] for cell, point in zip(row, points[i:])) / len(row)
                if fit > best + 1e-9:
                    best, which = fit, i
        return round(best, 3), which
    asked = _asked(question)
    best, which = _agrees(piece, points, asked)
    parts = [part for part in _PART_RE.split(_body(piece)) if len(_beyond(_tokens(part), asked)) >= 2]
    if parts and parts != [_body(piece)] and best < PART_COUNTS and not says_opposite(piece, points):
        for part in parts:
            fit, i = _agrees(part, points, asked)
            if PART_COUNTS * fit > best + 1e-9:
                best, which = PART_COUNTS * fit, i
    return round(best, 3), which


def _agrees(piece: str, points: Sequence[str], asked: Sequence[str]) -> Tuple[float, int]:
    """agreement of one statement, without the question's words `asked`."""
    said_words = _tokens(_body(piece))
    best, which = 0.0, -1
    for i, point in enumerate(points):
        ref = _in_one(_tokens(point), said_words)
        words = _in_one(said_words, ref)
        own = _beyond(words, asked)
        # "Anaerobic respiration needs oxygen" does not say "Aerobic respiration needs oxygen".
        confused = any(mp.confusable(w, r) for w in own for r in ref
                       if min(len(w), len(r)) >= 4 and not any(_same_word(w, x) for x in ref) and not any(_same_word(r, x) for x in words))
        if confused or _contradicts(piece, point):
            continue
        # Only words of the question ("Kangaroo:"): no point, unless the right answer is one of them
        # ("Find the odd one out").
        said = own or ([] if _beyond(ref, asked) else words)
        if not said or not ref:
            continue
        hit = sum(any(_same_word(w, r) for r in ref) for w in said) / len(said)
        covered = sum(any(_same_word(w, r) for w in words) for r in ref) / len(ref)
        score = hit * (0.5 + 0.5 * min(1.0, covered / 0.5))
        new = _beyond(ref, asked)
        if len(new) >= 2:
            score = max(score, sum(any(_same_word(w, r) for w in own) for r in new) / len(new) - 0.2)
        if score > best + 1e-9:
            best, which = score, i
    return best, which


def turns_a_point(piece: str, points: Sequence[str]) -> bool:
    """A point of the model answer with nothing changed but what turns it round: "humid air" for "dry air",
    "the sea level falls" for "… rises", "it has a direction" for "it has no direction"."""
    words = _tokens(_body(piece))
    for point in points:
        ref = _tokens(point)
        same = [w for w in words if not _opposite([w], _words(point))]
        turned, negated = _opposite(_words(piece), _words(point)) or _other_way_round(piece, point), _negated(piece) != _negated(point)
        if turned != negated and len(same) >= (1 if turned else 2) and not _beyond(same, ref):
            return True
    return False


def says_opposite(piece: str, points: Sequence[str]) -> bool:
    """In a comparison: the piece gives one side what belongs to the other ("aerobic respiration
    takes place without oxygen"). It is then nearer to the point it turns round than to any point it
    agrees with. Both sides of a table row are looked at."""
    for side in re.split(r"\s*\|\s*", _body(piece)):
        words = _tokens(side)
        near = {True: 0.0, False: 0.0}
        for point in points if len(words) >= 2 else ():
            ref = _tokens(point)
            turned = _contradicts(side, point)
            near[turned] = max(near[turned], sum(any(_same_word(w, r) for r in ref) for w in words) / len(words))
        if near[True] >= 0.5 and near[True] > near[False] + 1e-9:
            return True
    return False


_BETWEEN_RE = re.compile(r"\b(?:between|compare|contrast|distinguish|differentiate)\s+(?:between\s+)?(?P<a>[^,.;:?|]+?)\s+(?:and|from|with|vs)\s+(?P<b>[^,.;:?|]+?)\s*(?:[.;:?(]|$|\s(?:with|giving|by|using|on\s+the\s+basis)\s)"
                         r"|(?:^|[।.?:]\s*)(?P<c>[^।,.;:?|]+?)\s+(?:और|तथा|एवं|आणि|व)\s+(?P<d>[^।,.;:?|]+?)\s+(?:में|मध्ये|के\s+बीच|यांच्यात|यातील|मधील)"
                         r"|بين\s+(?P<e>[^،.;:؟|]+?)\s+و\s*(?P<f>[^،.;:؟|]+?)\s*(?:[.;:؟(]|$)", re.IGNORECASE)
_SIDE_PART_RE = re.compile(r"[,;.।،؛]\s+|\s+(?:and|but|while|whereas|though|और|जबकि|लेकिन|आणि|तर|بينما|لكن)\s+", re.IGNORECASE)
# What stands between two things that a question names together: "the heart, the lungs", "when molten but not when solid".
_LINK_RE = re.compile(r"(?=.*(?:[,/&]|\b(?:and|or|but)\b))(?:[\s,/&]|\b(?:and|or|but|not|when|the|an?|of|in)\b)+", re.IGNORECASE)
SWAPPED_FROM = 4.0         # a piece that gives one thing what belongs to another: the model must be very sure of it


class Sides:
    """The things that an answer must keep apart: the two that a question compares ("metals" and "non-metals"),
    or those the model answer has a point each for ("Heart: … Lungs: …", "Steel is a good conductor. Wood is a bad
    conductor"), and what the model answer says of each. mixed_up(piece): it gives one of them what belongs to
    another ("Metals are brittle", "Lungs pump the blood")."""

    def __init__(self, question: str, model_answer: str, compares: bool = True):
        self.asked = _asked(self._whole(question))
        cells = [c.strip() for c in self._whole(model_answer).split("|") if c.strip()]
        m = _BETWEEN_RE.search(self._whole(question)) if compares else None
        named = ([g for g in m.groups() if g] if m else cells[:2] if len(cells) >= 4 and compares
                 else self._heads(self._whole(question), " ".join(cells)) if not compares else [])
        words = [_tokens(name) for name in named]
        self.names = [_beyond(own, [w for other in words if other is not own for w in other]) for own in words]
        self.points: List[List[str]] = [[] for _ in words]
        if len(words) < 2:
            return
        heads = [self.side(c) for c in cells[:3]]
        at = (next((i for i in range(len(heads) - 1) if None not in heads[i:i + 2] and heads[i] != heads[i + 1]), -1)
              if len(cells) >= 4 and len(words) == 2 else -1)
        if at >= 0:                                   # a table; its first column may say what is compared
            for i, cell in enumerate(cells[at + 2:], start=at + 2):
                if i % (at + 2) >= at:
                    self.points[heads[i % (at + 2)]].append(_body(cell))
            return
        for side, clause in self._clauses(" ".join(cells)):
            self.points[side].append(clause)

    def _special(self, words: Sequence[str]) -> Set[int]:
        """The sides that words belong to which the model answer says of one side only."""
        of = [[i for i, points in enumerate(self.points) if any(_same_word(w, v) for point in points for v in _tokens(point))]
              for w in _beyond(words, self.asked + [n for names in self.names for n in names])]
        return {sides[0] for sides in of if len(sides) == 1}

    @staticmethod
    def _whole(text: str) -> str:
        return re.sub(r"\b(non|un)[\s\-–]+(?=[^\W\d_]{3})", r"\1", text or "", flags=re.IGNORECASE)      # "non-metals" is one word

    @staticmethod
    def _heads(question: str, model_answer: str) -> List[str]:
        """What the sentences of a model answer are about, when each is about another thing: "Heart: pumps the
        blood"; "Lungs take in oxygen" for a question that lists "the heart, the lungs and the kidneys"; or two
        sentences that say alike things of two ("Steel is a good conductor. Wood is a bad conductor")."""
        headed: Dict[str, str] = {}
        about: List[Tuple[str, List[str]]] = []
        for sentence in map(_body, answer_pieces(model_answer, most=40)):
            m = re.match(r"([^:,;]{2,40}?)\s*:\s*\S", sentence)
            head = _beyond(_tokens(m.group(1)) if m else _tokens(sentence)[:1], _tokens(_HEADINGS))
            if m and head and len(head) <= NAME_WORDS:
                headed.setdefault(_stem(head[0]), " ".join(head))
            elif head:
                about.append((head[0], _tokens(_SIDE_PART_RE.split(sentence)[0])[1:]))
        if len(headed) > 1:
            return list(headed.values())
        listed = [(m.start(), m.end(), m.group().lower()) for m in re.finditer(r"[^\W\d_]+", question) if any(_same_word(m.group().lower(), w) for w, _ in about)]
        names = [w for a, b in zip(listed, listed[1:]) if _LINK_RE.fullmatch(question[a[1]:b[0]]) for w in (a[2], b[2])]
        for i, (one, said) in enumerate(about):
            for two, other in about[i + 1:]:
                alike = sum(any(_same_word(w, v) or _opposite([w], [v]) for v in other) for w in said)
                if not _same_word(one, two) and alike >= max(2, min(len(said), len(other)) / 2):
                    names += [one, two]
        return [w for i, w in enumerate(names) if not any(_same_word(w, v) for v in names[:i])]

    def side(self, text: str) -> Optional[int]:
        """Which of them a text names; None for none or several."""
        words = _tokens(text)
        named = [i for i, names in enumerate(self.names) if any(_same_word(w, n) for w in words for n in names)]
        return named[0] if len(named) == 1 else None

    def _clauses(self, text: str) -> List[Tuple[int, str]]:
        """Each part of a text that is about one of them; "… and they are brittle" goes on about the same."""
        found, side, every = [], None, [n for names in self.names for n in names]
        for clause in _SIDE_PART_RE.split(text):
            side = self.side(clause) if any(_same_word(w, n) for w in _tokens(clause) for n in every) else side
            if side is not None and _beyond(_tokens(clause), self.asked):
                found.append((side, clause))
        return found

    def said(self, piece: str) -> int:
        """How many of them a statement is about: "heat passes through steel but not through wood" is about two."""
        return len({side for side, _ in self._clauses(self._whole(_body(piece)))})

    def named(self, piece: str) -> int:
        """How many of them a text names."""
        words = _tokens(self._whole(piece))
        return sum(any(_same_word(w, n) for w in words for n in names) for names in self.names)

    def mixed_up(self, piece: str, columns: Sequence[int] = ()) -> bool:
        """`columns`: the side of each column of the student's table."""
        if sum(map(bool, self.points)) < 2:
            return False
        cells = [c for c in re.split(r"\s*\|\s*", self._whole(_body(piece))) if c.strip()]
        parts = list(zip(columns, cells[-len(columns):])) if len(cells) > 1 and columns else self._clauses(cells[0]) if len(cells) == 1 else []
        for side, part in parts:
            agrees = [_agrees(part, points, self.asked)[0] for points in self.points]
            own, other = agrees.pop(side), max(agrees)
            # "Rajya Sabha members are elected by the people" is near to both; only "the people" tells whose it is.
            if other >= SAME_POINT and (other > own + 0.2 or self._special(_tokens(part)) and side not in self._special(_tokens(part))):
                return True
        return False

    def columns(self, pieces: Sequence[str]) -> List[int]:
        """The sides of the columns of the student's table, from its heading."""
        for piece in pieces:
            heads = [self.side(self._whole(c)) for c in re.split(r"\s*\|\s*", piece) if c.strip()] if "|" in piece else []
            if len(self.names) == 2 and len(heads) >= 2 and sorted(h for h in heads[-2:] if h is not None) == [0, 1]:
                return [h for h in heads[-2:] if h is not None]
        return []


@lru_cache(maxsize=256)
def kept_apart(question: str, model_answer: str, compares: bool) -> Sides:
    return Sides(question, model_answer, compares)


def short(piece: str, most: int = 90) -> str:
    """A piece as it is shown to the teacher: without its list label, not too long."""
    text = re.sub(r"\s+", " ", _body(piece)).strip(" .;,")
    return text if len(text) <= most else text[:most - 1].rstrip() + "…"


# ── What the model says of each piece ──

# Reads the model: look(reply so far, words) → how likely each word is next (log probability).
# keep=True: the next reply goes on from this one (only saves time).
Look = Callable[..., Dict[str, float]]

VERDICTS = ("right", "wrong")
# A piece counts when the model's certainty (how much likelier "right" was than "wrong", a log ratio)
# and AGREEMENT_COUNTS × what code found in the model answer together reach this. Found on invented and
# on checked answers (see the README).
COUNTS_FROM = -0.3
STRICT_FROM = 0.5         # … a piece that the model answer speaks against: the model must be for it
TURNED_FROM = 4.0         # … a point of the model answer turned into its opposite
AGREEMENT_COUNTS = 1.5
# … in the light of the other pieces: in an answer that is right elsewhere a doubtful piece more often is
# right too. Their mean counts a little, and no piece more than REST_MOST.
REST_COUNTS = 0.25
REST_MOST = 2.0
SAME_POINT = 0.6          # agreement from which a piece is taken to say that point
CLOSE_CALL = 1.0          # the model is not sure which of two lines a piece answers (a log ratio)
DOUBT = 0.8               # a score this near to its limit: the teacher gets a note (doubtful)
SHOWN_CHARS = 300         # of a long piece in the reply; the whole of it is in the question to the model


@dataclass
class Judged:
    """One piece after both checks."""
    text: str
    line: str                       # the marking line it answers
    right: bool
    score: float                    # the certainty, the agreement and the rest of the answer together
    agrees: float                   # how far it says what the model answer says (agreement)
    point: int                      # … and which point of it, −1 = none
    fits: float = 0.0               # how likely it answers this line (a log probability)
    limit: float = COUNTS_FROM      # the score from which it counts
    instead: Tuple["Judged", ...] = ()      # the same piece for another line that it may as well answer


def reply_line(number: int, piece: str) -> str:
    """The reply's line for a piece, up to the verdict: "[3] Stop hunting. →". With the words of the
    piece right before its verdict a small model judges that piece; with the number alone it often
    judges another one."""
    text = re.sub(r"\s+", " ", piece).strip()
    return f"[{number}] {text if len(text) <= SHOWN_CHARS else text[:SHOWN_CHARS].rstrip() + '…'} →"


def lines_of_points(criteria: Sequence["mp.Criterion"], model_answer: str, points: Sequence[str]) -> List[str]:
    """Which marking line each point of the model answer belongs to, when that is clear: the text
    before the list for the first line ("What is a stem cell?"), the list for the second ("Write two
    uses"). "" = not clear."""
    if len(criteria) == 1:
        return [criteria[0].id] * len(points)
    head, items = mp.key_list(model_answer)
    if len(criteria) != 2 or not head or not items or not _tokens(head):
        return [""] * len(points)
    of_head = {_body(p).strip(" .;,:\"“”") for p in answer_pieces(head, most=40)}
    return [criteria[0].id if p in of_head else criteria[1].id for p in points]


def one_right_answer(model_answer: str) -> bool:
    """The model answer is one name or value ("Scorpion - Arthropoda"), no sentence and no list to choose from."""
    points = key_points(model_answer)
    return len(points) == 1 and len(_tokens(points[0])) <= NAME_WORDS and len(mp.key_list(model_answer)[1]) < 2


def _in_sentences(line_of: Sequence[str], points: Sequence[str]) -> Set[str]:
    """The marking lines that the model answer answers in sentences. A name alone is no answer to them."""
    words: Dict[str, int] = {}
    for line, point in zip(line_of, points):
        words[line] = min(words.get(line, 99), len(point.split()))
    return {line for line, least in words.items() if least > 2 * NAME_WORDS}


def reply_with(judged: Sequence[Judged]) -> str:
    """The reply with these verdicts: "[1] Stop hunting. → C2 right", a line for each piece."""
    return "".join(f"{reply_line(n, j.text)} {j.line} {VERDICTS[0] if j.right else VERDICTS[1]}\n" for n, j in enumerate(judged, start=1))


# A marking line that wants a name: "Identify the class", "Who am I?", "What phylum do I belong to?".
_ASKS_NAME_RE = re.compile(r"\b(?:identify|name|who|which|what\s+(?:class|phylum|kingdom|type|kind|group))\b|पहचान|नाम|ओळख", re.IGNORECASE)


def asks_one_of_each(criteria: Sequence["mp.Criterion"]) -> bool:
    """A name and something else, one of each ("Identify the class … and write one characteristic")."""
    return len(criteria) > 1 and not any(c.pick for c in criteria) and any(_ASKS_NAME_RE.search(c.label) for c in criteria)


def check_pieces(look: Look, pieces: Sequence[str], criteria: Sequence["mp.Criterion"], model_answer: str,
                 question: str) -> List[Judged]:
    """Each piece with the marking line it answers, right when the model and the code together say so.

    Whether a piece is right is asked for each piece on its own. Which line it answers is asked in the
    order of the answer, with the verdicts on the pieces before it: alone, the model says the first line
    far too often. A doubtful piece is then seen in the light of the others."""
    points = key_points(model_answer, question)
    line_of = lines_of_points(criteria, model_answer, points)
    ids = [c.id for c in criteria]
    pairs = any(c.pairs for c in criteria)
    sides = kept_apart(question, model_answer, pairs)
    columns = sides.columns(pieces)
    told = _in_sentences(line_of, points)
    one_answer = one_right_answer(model_answer)
    judged: List[Judged] = []
    may_be: List[List[Judged]] = []         # each piece for every line it could answer
    limits: List[float] = []
    for number, piece in enumerate(pieces, start=1):
        agrees, point = agreement(piece, points, question)
        home = line_of[point] if point >= 0 else ""
        start = reply_line(number, piece)
        # Clear from the model answer; else every line, but a name alone ("Soybean") is no definition.
        lines = ([home] if home and agrees >= SAME_POINT
                 else [i for i in ids if i not in told or len(_body(piece).split()) >= NAME_WORDS] or ids)
        odds = {line: look(f"{start} {line}", VERDICTS) for line in lines}
        fits = {line: 0.0 for line in lines}
        if len(lines) > 1:
            likely = look(f"{reply_with(judged)}{start} C", sorted({i[1] for i in ids}), keep=True)
            fits = {line: likely[line[1]] + odds[line]["right"] for line in lines}
        # One side of a comparison with what belongs to the other; another name than the one right answer.
        against = pairs and says_opposite(piece, points) or one_answer and agrees < SAME_POINT
        mixed_up = sides.mixed_up(piece, columns)
        turned = agrees < SAME_POINT and turns_a_point(piece, points)
        limits.append(TURNED_FROM if turned else SWAPPED_FROM if mixed_up else STRICT_FROM if against else COUNTS_FROM)
        may_be.append([])
        for line in lines:
            here = agrees if (not home or home == line) and not mixed_up else 0.0
            score = odds[line]["right"] - odds[line]["wrong"] + AGREEMENT_COUNTS * here
            may_be[-1].append(Judged(piece, line, score >= limits[-1], score, here, point if here else -1, fits[line], limits[-1]))
        judged.append(max(may_be[-1], key=lambda j: j.fits))

    # Not a list ("any two uses"): a third use is no definition.
    open_lines = {c.id for c in criteria if not c.pick}
    small = {c.id: _tokens(c.label) for c in criteria if c.marks < 1}
    wants_name = {c.id for c in criteria if _ASKS_NAME_RE.search(c.label)}
    scores = [max(-REST_MOST, min(REST_MOST, j.score)) for j in judged]
    for i, mine in enumerate(judged):
        rest = scores[:i] + scores[i + 1:]
        for j in may_be[i]:
            j.score = round(j.score + (REST_COUNTS * sum(rest) / len(rest) if rest else 0.0), 2)
            j.right = j.score >= limits[i]
        mine.instead = tuple(j for j in may_be[i] if j is not mine and j.right and mine.fits - j.fits < CLOSE_CALL
                             and {j.line, mine.line} <= open_lines)
        # ½ mark for a class and ½ for a feature: a name is no feature, a statement no class, and "Phylum:
        # Chordata" says which of them it is.
        if mine.line in small:
            others = [w for line, label in small.items() if line != mine.line for w in label]
            said = any(_same_word(w, x) for x in _beyond(small[mine.line], others) for w in _tokens(_body(mine.text)))
            name = len(_body(mine.text).split()) < NAME_WORDS
            mine.instead = tuple(j for j in mine.instead if not said and name == (j.line in wants_name))
    return judged


def settle_lines(judged: Sequence[Judged], worth: Callable[[Sequence[Judged]], float]) -> List[Judged]:
    """A right piece that two lines could take goes to the one that still needs it: in "Which fuels …? Why
    are they needed?" a reason counts wherever the student wrote it. The piece that fits the other line best
    goes first. `worth`: the marks of the pieces."""
    judged = list(judged)
    while True:
        now, moves = worth(judged), []
        for i, piece in enumerate(judged):
            for other in piece.instead:
                then = worth(judged[:i] + [other] + judged[i + 1:])
                if then > now + 1e-9:
                    moves.append((then, other.fits - piece.fits, i, other))
        if not moves:
            return judged
        _, _, i, other = max(moves, key=lambda m: m[:3])
        judged[i] = other


def doubtful(judged: Sequence[Judged], worth: Callable[[Sequence[Judged]], float], within: float = DOUBT) -> List[Judged]:
    """The pieces a teacher should look at: the verdict was close, and the other one would change the marks."""
    judged, now = list(judged), worth(judged)
    return [j for i, j in enumerate(judged) if abs(j.score - j.limit) < within
            and abs(worth(judged[:i] + [replace(j, right=not j.right)] + judged[i + 1:]) - now) >= 0.5 - 1e-9]


def missing_points(judged: Sequence[Judged], lost: Sequence[str], criteria: Sequence["mp.Criterion"], model_answer: str,
                   question: str, most: int = 4) -> List[str]:
    """What the answer could still have said: the points of the model answer that no right piece says,
    of the marking lines `lost` (those without their full marks)."""
    points = key_points(model_answer, question)
    line_of = lines_of_points(criteria, model_answer, points)
    said = {j.point for j in judged if j.right}
    return [short(p, 160) for i, p in enumerate(points) if i not in said and (line_of[i] in lost or not line_of[i])][:most]


def _same_statement(a: str, b: str) -> bool:
    """The same statement twice, not "oxygen is needed" and "oxygen is not needed"."""
    wa, wb = _tokens(_body(a)), _tokens(_body(b))
    return (bool(wa) and bool(wb) and not _contradicts(a, b)
            and all(any(_same_word(x, y) for y in wb) for x in wa) and all(any(_same_word(x, y) for y in wa) for x in wb))


def _items_in(piece: str, items: Sequence[str]) -> List[int]:
    """Which entries of the model answer's list a piece names ("organ transplant and blood cells": two).
    Each with words of its own: "protect rare species" is one step, even when the list has two that say it."""
    free = _tokens(_body(piece))
    found = []
    for i, item in enumerate(items):
        ref = _tokens(item)
        named = [r for r in ref if any(_same_word(w, r) for w in free)]
        if ref and not _contradicts(piece, item) and len(named) >= 0.6 * len(ref):
            found.append(i)
            free = [w for w in free if not any(_same_word(w, r) for r in named)]
    return found


def _sides(piece: str, question: str, model_answer: str) -> float:
    """How many differences a piece gives: a table row 1; one side of a difference ½ for each fact."""
    if "|" in piece or kept_apart(question, model_answer, True).named(piece) == 2:
        return 1.0
    asked = _tokens(question)
    facts = [f for f in re.split(r"[,;]|\s(?:and|while|whereas|but|और|जबकि)\s", _body(piece))
             if any(not any(_same_word(w, q) for q in asked) for w in _tokens(f))]
    both = re.search(r"\b(?:while|whereas|but|than)\b|जबकि", piece, re.IGNORECASE)
    return 1.0 if both else 0.5 * max(1, len(facts))


def completed_marks(criterion: "mp.Criterion", judged: Sequence[Judged], model_answer: str, question: str) -> Tuple[float, List[Judged]]:
    """The marks of a completed chart or table ("Complete the following chart"). All of it is asked for:
    the share of the model answer's points that are there. A wrong entry of a chart costs what an entry
    is worth."""
    points, asked = key_points(model_answer, question), _asked(question)
    mine = [j for j in judged if j.right]
    there = sum(any(_agrees(j.text, [point], asked)[0] >= 0.3 for j in mine) for point in points)
    wrong = sum(1 for j in judged if not j.right and "→" in j.text)
    share = criterion.marks * there / max(1, len(points))
    return max(0.0, min(share, criterion.marks - (criterion.per or mp.DEFAULT_UNIT) * wrong)), mine


def line_marks(criterion: "mp.Criterion", judged: Sequence[Judged], model_answer: str, question: str) -> Tuple[float, List[Judged]]:
    """The marks of one marking line and the right pieces they are for.

    A line that asks for a number of things: marks for each different right one. A line with one
    thing of up to 1 mark: its marks for a right piece. A longer explanation: a mark for each right
    point, as far as the model answer has points."""
    mine = [j for j in judged if j.line == criterion.id and j.right]
    if not mine:
        return 0.0, []
    # The same point twice ("protect rare animals … save rare animals") counts once.
    different: List[Judged] = []
    for j in mine:
        twin = any((j.point >= 0 and j.point == k.point and min(j.agrees, k.agrees) >= SAME_POINT)
                   or _same_statement(j.text, k.text) for k in different)
        if not twin:
            different.append(j)
    if criterion.pick:
        if criterion.pairs:
            count = sum(_sides(j.text, question, model_answer) for j in different)
        else:
            items = mp.key_list(model_answer)[1] or key_points(model_answer, question)
            count, seen = 0, set()
            for j in different:
                named = [i for i in _items_in(j.text, items) if i not in seen]
                seen.update(named)
                count += max(1, len(named))
        return min(criterion.marks, criterion.per * min(float(count), float(criterion.pick))), different
    if criterion.marks <= 1.0 + 1e-9:
        return criterion.marks, different
    points, asked, said = key_points(model_answer, question), _asked(question), set()
    count = 0
    for j in different:
        new = _points_said(j.text, points, asked) - said
        said |= new
        count += max(1, len(new), kept_apart(question, model_answer, False).said(j.text), _with_its_reason(j.text, asked))
    need = max(1.0, criterion.marks / 2, min(criterion.marks, float(len(points))))
    return criterion.marks * min(1.0, count / need), different


_REASON_RE = re.compile(r"\s*[,;]?\s+(?:because|since|so|hence|therefore|thus|as)\s+|\s+(?:क्योंकि|इसलिए|कारण|म्हणून)\s+|\s+(?:لأن|لذلك)\s*", re.IGNORECASE)


def _with_its_reason(piece: str, asked: Sequence[str]) -> int:
    """2 for a statement and its reason in one: "sweat takes heat from the skin, so the body gets cooler"."""
    parts = [_beyond(_tokens(part), asked) for part in _REASON_RE.split(_body(piece))]
    return 2 if len([p for p in parts if p]) > 1 and sum(map(len, parts)) >= 4 else 1


def _points_said(piece: str, points: Sequence[str], asked: Sequence[str]) -> Set[int]:
    """The points of the model answer that a long statement says: "light is faster than sound so it
    comes to us first" can be two."""
    found = (_agrees(part, points, asked) for part in [_body(piece)] + _PART_RE.split(_body(piece)))
    return {i for fit, i in found if fit >= 0.5}
