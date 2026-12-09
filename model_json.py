"""The JSON a model replies with: one parser for every model call of the evaluator.

The marking model writes physics and chemistry in LaTeX inside its JSON strings: "\\Delta m",
"\\sqrt{\\mu^2 - 1}", "4 \\Omega", "\\ce{H2O}". A single backslash before those letters is not a
valid JSON escape, so json.loads failed on every such reply. The evaluator then scraped "score: N"
out of the raw text and marked the part with it, unflagged ("Evaluated by AI.", Q21 / Q23 / Q26(a)
of the Physics Final, Dec 2026); the answer search dropped such replies altogether.

Here a reply is repaired before it is read: LaTeX backslashes are kept as text ("\\times" stays
"\\times", not a tab), code fences and prose around the object are dropped, and trailing commas,
Python True / False / None and curly quotes are fixed. A reply that is still not a JSON object is
a failed reply — (None, 0.0) — and the caller retries or sends the part to review. No value is ever
read out of loose text.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, List, Optional, Tuple

# LaTeX commands that begin with a letter JSON also uses as an escape (\b \f \n \r \t): written with
# one backslash they parse as a control character ("\times" → TAB + "imes"). Any other backslash
# before letters is invalid JSON, so it can only be LaTeX.
_LATEX_ON_JSON_ESCAPES = {
    "b": ("beta", "bar", "big", "Big", "bigg", "Bigg", "bf", "begin", "bmatrix", "binom", "boldsymbol", "bullet",
          "because", "bot"),
    "f": ("frac", "forall", "flat"),
    "n": ("nabla", "neq", "ne", "nu", "not", "ni", "nolimits", "neg", "nearrow", "nwarrow"),
    "r": ("rho", "right", "rightarrow", "rightleftharpoons", "rightleftarrows", "rm", "rangle", "rceil",
          "rfloor", "rbrace", "Re"),
    "t": ("times", "text", "textbf", "textit", "textrm", "tau", "theta", "tan", "tanh", "to", "tfrac", "top",
          "triangle", "therefore", "tilde", "textstyle"),
}
_ESCAPE_RE = re.compile(r'\\\\|\\u[0-9a-fA-F]{4}|\\([A-Za-z]+)|\\([^A-Za-z])')


def _fix_backslashes(s: str) -> str:
    """Every backslash that is not a JSON escape, doubled: LaTeX in the model's text survives."""
    def fix(m: "re.Match[str]") -> str:
        whole = m.group(0)
        if whole == "\\\\" or whole.startswith("\\u") and m.group(1) is None:
            return whole                                  # an escaped backslash, \uXXXX
        word = m.group(1)
        if word is not None:
            first = word[0]
            if first in _LATEX_ON_JSON_ESCAPES:
                if any(word.startswith(cmd) and not word[len(cmd):len(cmd) + 1].isalpha()
                       for cmd in _LATEX_ON_JSON_ESCAPES[first]) or word in _LATEX_ON_JSON_ESCAPES[first]:
                    return "\\\\" + word                  # \times, \frac, \theta: LaTeX
                return whole                              # \n, \t … followed by text: JSON's own escape
            if first == "u" and re.match(r"u[0-9a-fA-F]{4}", word):
                return whole
            return "\\\\" + word                          # \Delta, \sqrt, \mu, \Omega, \ce: invalid JSON
        ch = m.group(2)
        if ch in '"/':
            return whole                                  # \" and \/ are JSON
        return "\\\\" + ch                                # \, \; \% \{ \( …: LaTeX spacing / symbols
    return _ESCAPE_RE.sub(fix, s)


def _first_object(text: str) -> Optional[str]:
    """The first balanced {...} in `text`, braces inside strings ignored."""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        start = text.find("{", start + 1)
    return None


def _candidates(raw: str) -> List[str]:
    out: List[str] = []
    s = raw.strip()
    if s:
        out.append(s)
    for m in re.finditer(r"```(?:json|JSON)?\s*(.*?)```", raw, re.DOTALL):
        out.append(m.group(1).strip())
    obj = _first_object(raw)
    if obj:
        out.append(obj)
    greedy = re.search(r"\{.*\}", raw, re.DOTALL)
    if greedy:
        out.append(greedy.group(0))
    seen, unique = set(), []
    for c in out:
        if c and c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


def _repairs(s: str) -> List[str]:
    """`s` with the slips small models make, fixed one after another."""
    fixed = _fix_backslashes(s)
    steps = [fixed]
    t = fixed.replace("“", '"').replace("”", '"')
    t = re.sub(r",\s*([}\]])", r"\1", t)                                      # trailing commas
    t = re.sub(r"(?<=[:\[,\s])True(?=\s*[,}\]])", "true", t)
    t = re.sub(r"(?<=[:\[,\s])False(?=\s*[,}\]])", "false", t)
    t = re.sub(r"(?<=[:\[,\s])None(?=\s*[,}\]])", "null", t)
    steps.append(t)
    return steps


def parse_model_json(raw: Any) -> Tuple[Optional[Dict[str, Any]], float]:
    """The JSON object in a model's reply, and how it was read: 1.0 as sent, 0.9 after repairs
    (LaTeX backslashes, a code fence or prose around it, trailing commas …). (None, 0.0) when the
    reply holds no JSON object: the caller retries, then sends the part to review."""
    if raw is None:
        return None, 0.0
    if isinstance(raw, dict):
        return raw, 1.0
    raw = str(raw)
    for i, cand in enumerate(_candidates(raw)):
        # LaTeX first: "\times" / "\frac" / "\theta" are valid JSON escapes (TAB, form feed), so the
        # reply would parse with its formulas turned into control characters.
        latex_safe = _fix_backslashes(cand)
        try:
            data = json.loads(latex_safe)
            if isinstance(data, dict):
                return data, 1.0 if i == 0 else 0.9
        except (ValueError, TypeError):
            pass
        for repaired in _repairs(cand):
            try:
                data = json.loads(repaired, strict=False)   # raw line breaks inside strings
                if isinstance(data, dict):
                    return data, 0.9
            except (ValueError, TypeError):
                pass
        try:
            data = ast.literal_eval(cand)                   # a Python dict: {'score': 2}
            if isinstance(data, dict):
                return data, 0.9
        except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
            pass
    return None, 0.0


def as_bool(value: Any) -> Optional[bool]:
    """A yes / no field as the model writes it (true, "true", "yes", 1); None when it is not one."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "yes", "y", "1"):
            return True
        if v in ("false", "no", "n", "0"):
            return False
    return None


def as_float(value: Any) -> Optional[float]:
    """A number field as the model writes it (2, 1.5, "1.5", "1.5 marks"); None when it is not one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
    elif isinstance(value, str):
        m = re.match(r"^\s*([-+]?\d+(?:\.\d+)?)", value)
        if not m:
            return None
        f = float(m.group(1))
    else:
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f
