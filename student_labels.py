"""student_labels.py — the many ways students write a question number, turned into one.

"Q. No. 2 (B) 3)", "Ans. to Q. No. 2", "2.B.3", "Q2B3", "B-3)", "[B] [3]", "B - 3 -" and "प्रश्न 2 (ब)" all name
part 2 (B)(3). The label reader (paper_structure.segment_answers) knows only some of them, and on a sheet
written in one it does not know it found none of the answers. So the labels at the start of the lines are
rewritten as "Q.2 (B) (3)" before the sheet is read (answer_mapper.map_answers).

Two rules keep ordinary text out:
  - a compact label ("2.B.3", "B3)") counts only when the question paper has that part;
  - a way of writing that is also ordinary text ("3.1 …", "1.b", "B - …") counts only when the sheet uses
    it for one part after another: 3.1, 3.2 — not for "3.1 cm", and not for the MCQ answers 1.b, 2.d.

Pure Python. Lines keep their number; a line without such a label is returned as it is.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

import paper_structure as ps

QUESTION_WORD = r"(?:quest|qus|qu|qs|" + ps._Q_LEAD_WORD[3:]
ANSWER_WORD = ps._A_LEAD_WORD
NUMBER_WORD = r"(?:no|nos|num|number|क्र|क्रमांक|सं|संख्या|नं|नंबर)(?![^\W\d_])"
IS_NUMBER = r"\d{1,3}(?!\d|\s?\.\s?No\b)"                    # not the "1" of a printed "1. No."

# "Ans. to the Q. No. 1", "Answer of question 3": the question's number follows.
_ANSWER_TO_RE = re.compile(rf"^{ANSWER_WORD}\s*[.:\-]?\s*(?:(?:to|of|for)\s+)?(?:the\s+)?(?={QUESTION_WORD}\s*[.:)\-]{{0,2}}\s*"
                           rf"(?:{NUMBER_WORD}\s*[.:)\-]{{0,2}}\s*)?{IS_NUMBER})", re.I)
_WRITTEN_OUT_RE = re.compile(rf"^(?:(?P<q>{QUESTION_WORD})|(?P<a>{ANSWER_WORD}))\s*[.:)\-]?\s*{NUMBER_WORD}\s*[.:)\-]{{0,2}}\s*"
                             rf"(?={IS_NUMBER})", re.I)
_SHORT_WORD_RE = re.compile(rf"^(?:quest|qus|qu|qs)\s*[.:)\-]{{0,2}}\s*(?={IS_NUMBER})", re.I)

_SIGN = r"(?:\d{1,2}|[ivx]{2,4}|[IVX]{2,4}|[A-Za-z])"
# What may stand before a part's label on its line: the question's own label, plain labels.
_BEFORE = (rf"(?:(?:{QUESTION_WORD}|{ANSWER_WORD})\s*{ps.Q_LEAD_SEP}\s*\d{{1,2}}(?!\d)\s*[.):\-]{{0,2}}\s*)?"
           rf"(?:\(?{_SIGN}\s?[.):]{{1,2}}\s*)*")
_IN_BRACKETS = r"(?:\d{1,2}|[ivx]{2,4}|[IVX]{2,4}|[a-ivA-IV])"
# Not "[A] + [B] → [C]", "[x] = 2": a concentration, a value.
_BRACKET_RE = re.compile(rf"^(?P<before>{_BEFORE})(?:\[\s?(?P<a>{_IN_BRACKETS})\s?\]|(?P<b>{_IN_BRACKETS})\s?\])"
                         r"[.:]?(?=\s|$|[(\[])(?!\s*(?:[=+*/^<>≈]|→\s*\[))", re.I)
_DASH_RE = re.compile(rf"^(?P<before>{_BEFORE})(?P<sign>{_SIGN})\s*(?:[-–—]{{1,2}}\s?>?|→)\s*(?=[^\s\-–—=+*/<>→]|$)", re.I)

_DASH_NEXT_RE = re.compile(rf"^(?P<before>)(?P<sign>{_SIGN})\s*(?:[-–—]{{1,2}}\s?>?|→)\s*", re.I)

# अ ब क ड (Marathi), क ख ग घ and अ ब स द (Hindi): "क" is the third part or the first.
_SERIES = ("अबकडइफ", "कखगघङच", "अबसद")
_DEVANAGARI_RE = re.compile(rf"^(?P<before>{_BEFORE})(?P<open>[(\[]?\s?)(?P<sign>[{''.join(sorted(set(''.join(_SERIES))))}])"
                            r"(?=\s?[)\].:]|\s*[-–—→]|\s*$)(?!\s?\.\s?[ऀ-ॿ]{1,2}\s?\.)", re.I)

_TOKEN_RE = re.compile(r"\d{1,2}(?!\d)|[ivx]{2,4}(?![A-Za-z])|[IVX]{2,4}(?![A-Za-z])|[A-Za-z](?![A-Za-z])")
_BETWEEN_RE = re.compile(r"\s?[.\-–—]\s?(?=[\dA-Za-z])|(?=[\dA-Za-z])")
_LEAD_RE = re.compile(rf"^(?:(?P<q>{QUESTION_WORD})|(?P<a>{ANSWER_WORD}))\s*{ps.Q_LEAD_SEP}\s*(?=\d)", re.I)
_HEAD_RE = re.compile(rf"^{QUESTION_WORD}\s*{ps.Q_LEAD_SEP}\s*(\d{{1,2}})(?!\d)", re.I)
_CLOSE_RE = re.compile(r"\s?[).:\]]{1,2}(?=\s|$|\()")

Path = Tuple[Tuple[str, int], ...]                          # (numbering, position) from the question down


class _Run(NamedTuple):
    """A compact label at the start of a line: "2.B.3", "B-3)"."""
    path: Path                             # as far as the paper has it
    absolute: bool                         # it starts with the question's number
    end: int                               # where the label ends in the line
    sure: bool                             # it cannot be ordinary text
    shape: str                             # "num.letter", "num.num", "letter.num"


def plain_labels(roots: Sequence[ps.PaperNode], lines: Sequence[str], booklet: bool = False) -> List[str]:
    """The lines with every label at their start in the label reader's own way of writing.
    `booklet`: a printed "Q. No." stands over the margin, so the number after it may be any label's."""
    out = [_words(line) if not booklet else line for line in lines]
    out = _latin_letters(out)
    out = [_round_brackets(line) for line in _misread_brackets(roots, out)]
    out = _compact(roots, out)
    return out if booklet else _dashes(out)


def _words(line: str) -> str:
    """"Q. No. 3" → "Q. 3", "Ans. to the Q. No. 3" → "Q. 3", "Ans. No. 3" → "Ans. 3"."""
    line = _ANSWER_TO_RE.sub("", line)
    line = _WRITTEN_OUT_RE.sub(lambda m: "Q. " if m["q"] else "Ans. ", line)
    return _SHORT_WORD_RE.sub("Q. ", line)


def _latin_letters(lines: List[str]) -> List[str]:
    """(अ) (ब) (क) (ड) → (A) (B) (C) (D), by the series the sheet uses."""
    found = {i: m for i, line in enumerate(lines) if (m := _DEVANAGARI_RE.match(line))}
    if not found:
        return lines
    seen = {m["sign"] for m in found.values()}
    series = max(_SERIES, key=lambda s: (sum(c in s for c in seen), -_SERIES.index(s)))
    out = list(lines)
    for i, m in found.items():
        if m["sign"] in series:
            out[i] = line_with(out[i], m.start("sign"), m.end("sign"), chr(65 + series.index(m["sign"])))
    return out


def line_with(line: str, start: int, end: int, text: str) -> str:
    return line[:start] + text + line[end:]


def _misread_brackets(roots: Sequence[ps.PaperNode], lines: List[str]) -> List[str]:
    """"51" alone on a line is "5]" on a sheet of "3]", "4]" with no question 51, unless it is the answer
    to the label above it."""
    numbers = {node.ordinal for root in roots for node in ps.walk(root)}
    found, bracketed, above = [], 0, ""
    for i, line in enumerate(lines):
        bracketed += bool(re.match(r"\(?\d{1,2}\s?\]", line))
        if re.fullmatch(r"[1-9]1", line) and int(line) not in numbers and not re.fullmatch(rf"\W*{_SIGN}\W*", above):
            found.append(i)
        above = line or above
    if not bracketed or bracketed + len(found) < 3:
        return lines
    return [f"{line[0]}]" if i in found else line for i, line in enumerate(lines)]


def _round_brackets(line: str) -> str:
    """"[B] [3] text", "B] 3] text" → "B) 3) text"."""
    for _ in range(3):
        m = _BRACKET_RE.match(line)
        if not m:
            break
        rest = line[m.end():]
        line = f"{m['before']}{m['a'] or m['b']}){'' if not rest or rest[0].isspace() else ' '}{rest}"
    return line


# ── Compact labels ────────────────────────────────────────────────────────────

def _paths(roots: Sequence[ps.PaperNode]) -> Set[Path]:
    """Every question, group and part of the paper."""
    out: Set[Path] = set()
    for root in roots:
        for node in ps.walk(root):
            chain = node.ancestors() + [node]
            out.add((("main", chain[0].ordinal),) + tuple((up.numbering, down.ordinal) for up, down in zip(chain, chain[1:])))
    return out


def _position(token: str, numbering: str) -> int:
    """Where the sign stands in a numbering of this kind; 0 when it is none of its signs."""
    if token.isdigit():
        return int(token) if numbering in ("main", "numeric", "roman") else 0
    if numbering == "roman" or (len(token) > 1 and numbering == "numeric"):
        return ps.ROMAN_INDEX.get(token.lower(), -1) + 1
    return ord(token.lower()) - 96 if len(token) == 1 and numbering in ("alpha", "upper") else 0


def _written(path: Path) -> str:
    signs = [ps.part_token(position - 1, numbering)[0] if numbering != "main" else str(position) for numbering, position in path]
    signs = [s.upper() if numbering == "upper" else s for s, (numbering, _) in zip(signs, path)]
    return (f"Q.{signs[0]} " if path[0][0] == "main" else "") + "".join(f"({s}) " for s in signs[path[0][0] == "main":])


def _read_run(line: str, paths: Set[Path], question: int) -> Optional[_Run]:
    """The compact label `line` starts with, under the last question number written with its word (0: none)."""
    if ps.COMPACT_LABEL.match(line):
        return None                        # "Q7ia": the label reader has its own rule, with the paper's conflicts
    lead = _LEAD_RE.match(line)
    pos = lead.end() if lead else 0
    tokens: List[Tuple[str, int]] = []
    glue = ""
    while len(tokens) < 4:
        m = _TOKEN_RE.match(line, pos)
        if not m:
            break
        tokens.append((m[0], m.end()))
        between = _BETWEEN_RE.match(line, m.end())
        if not between:
            break
        glue += between[0].strip() or "+"
        pos = between.end()
    if len(tokens) < 2 or (lead and not tokens[0][0].isdigit()):
        return None

    def named(signs: Sequence[str], places: Iterable[Path]) -> Optional[Path]:
        return next((p for p in sorted(places) if len(p) == len(signs)
                     and all(_position(s, numbering) == position for s, (numbering, position) in zip(signs, p))), None)

    for n in range(len(tokens), 1, -1):    # the longest beginning that is a part of the paper
        signs, end = [t for t, _ in tokens[:n]], tokens[n - 1][1]
        # Under "Q.4" the label "2-a)" is 4 (2)(a), not 2 (a).
        path, absolute = None, False
        if not lead:
            path = named(signs, {p[1:] for p in paths if p[0][1] == question})
        if path is None and signs[0].isdigit():
            path, absolute = named(signs, paths), True
        elif path is None:
            path = named(signs, {p[1:] for p in paths})
        if path is None:
            continue
        after = line[end:]
        close = _CLOSE_RE.match(after)
        if not close and after and not after[0].isspace():
            return None                    # "2.5cm", "B12", "3.1%"
        rest = after[close.end():] if close else after
        if re.match(r"\s*[=+*/^<>≈→]", rest) or (not close and re.match(r"\s*[-–—]\s*\d", rest)):
            return None                    # working: "2.a = 4"
        numbers = all(s.isdigit() for s in signs)
        if numbers and "-" in glue[:n - 1].replace("–", "-").replace("—", "-") and not lead:
            return None                    # "2-3 days"
        if numbers and not close and (not lead or lead["a"]) and ps.science_text.looks_like_value(after):
            return None                    # "2.5 cm", "Ans. 2.5 m"
        shape = ".".join("num" if s.isdigit() else "letter" for s in signs)
        sure = bool(lead) and not (lead["a"] and numbers) or (n >= 3 and not numbers) or (not absolute and bool(close))
        return _Run(path, absolute, end + (close.end() if close else 0), sure, shape)
    return None


def _compact(roots: Sequence[ps.PaperNode], lines: List[str]) -> List[str]:
    """"2.B.3 text", "Q2B3 text", "B-3) text" → "Q.2 (B) (3) text"."""
    paths = _paths(roots)
    runs: Dict[int, _Run] = {}
    question = 0
    for i, line in enumerate(lines):
        lead = _HEAD_RE.match(line)
        question = int(lead[1]) if lead else question
        run = _read_run(line, paths, question)
        if run:
            runs[i] = run
    # A doubtful way of writing is a label where the sheet goes on with it: 3.1, 3.2 or 2.a, 2.b.
    usual: Set[str] = set()
    by_shape: Dict[str, List[_Run]] = {}
    for run in runs.values():
        by_shape.setdefault(run.shape, []).append(run)
    for shape, same in by_shape.items():
        steps = sum(a.path[:-1] == b.path[:-1] and b.path[-1][1] == a.path[-1][1] + 1 for a, b in zip(same, same[1:]))
        if steps and 2 * steps >= sum(a.path[0] != b.path[0] for a, b in zip(same, same[1:])):
            usual.add(shape)
    out = list(lines)
    for i, run in runs.items():
        if run.sure or run.shape in usual:
            out[i] = _written(run.path) + lines[i][run.end:].lstrip()
    return out


def _dashes(lines: List[str]) -> List[str]:
    """"B - 3 - text", "3 → text" → "B) 3) text", on a sheet that numbers its answers so: three in a row."""
    def kind(sign: str) -> str:
        return "num" if sign.isdigit() else "roman" if len(sign) > 1 or sign in "ivx" else "letter"

    def value(sign: str) -> int:
        return int(sign) if sign.isdigit() else ps.ROMAN_INDEX[sign.lower()] + 1 if kind(sign) == "roman" else ord(sign.lower()) - 96

    chains: Dict[int, Tuple[str, List[str], str]] = {}      # line → (what stands before, its signs, the text after)
    for i, line in enumerate(lines):
        before, signs, rest = "", [], line
        while len(signs) < 3:
            m = _DASH_RE.match(rest) if not signs else _DASH_RE.match(rest) and _DASH_NEXT_RE.match(rest)
            if not m:
                break
            before = before or (m["before"] if not signs else "")
            signs.append(m["sign"])
            rest = rest[m.end():]
        if signs and not re.fullmatch(r"[A-Za-z]\s*", rest) or signs and kind(signs[-1]) == "num":
            chains[i] = before, signs, rest
    def steps(k: str, equations: bool) -> int:
        same = [value(s) for i, (_, signs, _) in chains.items() if equations or "=" not in lines[i]
                for s in signs if kind(s) == k]
        return sum(b == a + 1 for a, b in zip(same, same[1:]))

    usual = {k for k in ("num", "letter", "roman") if steps(k, False) >= 2}
    if usual:                              # who writes "1 -" also writes "a -"
        usual |= {k for k in ("num", "letter", "roman") if steps(k, True) >= 1}
    out = list(lines)
    last: Dict[str, int] = {}
    for i, (before, signs, rest) in chains.items():
        k, n = kind(signs[-1]), value(signs[-1])
        # "5 - 3 = 2" is working; "ii - cos 30 = 30/l" after "i -" is part (ii).
        if k in usual and ("=" not in lines[i] or n == 1 or last.get(k) == n - 1):
            out[i] = (before + "".join(f"{s}) " for s in signs) + rest).rstrip()
            last.update({kind(s): value(s) for s in signs})
    return out
