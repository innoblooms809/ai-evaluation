"""Physics and chemistry answers in one notation, and their final values.

The OCR writes formulas in LaTeX ("$7.39 \\times 10^{-10} \\text{ m}$", "$\\text{H}_2\\text{O}$"),
students write Unicode or plain text ("7.39×10⁻¹⁰ m", "H2O"), and CBSE papers print the decimal
point as a raised dot ("0·2 A", "8·0 cm"). Anything compared — a key term, an MCQ option, an answer
against the model answer — is first written the same way on both sides by `plain_science`.

`final_quantity` reads the final value of a worked answer with its unit ("≈ 2.34 × 10^-12 m"), and
`compare_final` checks a student's final value against the model answer's, allowing for rounding
and unit prefixes (2.34 pm = 2.34 × 10^-12 m). The evaluator gives that check to the marking model
and flags marks that contradict it (full marks with a wrong final value; no marks with the right one).

Pure Python, no model: every function here is deterministic and unit-tested.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ═══════════════════════════════════════════════════════════════════════════════
#  One notation
# ═══════════════════════════════════════════════════════════════════════════════

_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ", "0123456789+-=()n")
_SUBSCRIPT = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎", "0123456789+-=()")
_SUP_RUN = re.compile("[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ]+")
_SUB_RUN = re.compile("[₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎]+")

_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ",
    "eta": "η", "theta": "θ", "vartheta": "θ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν",
    "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ", "varphi": "φ",
    "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ",
    "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}
_SYMBOLS = {
    "times": "×", "cdot": "·", "div": "÷", "pm": "±", "mp": "∓", "approx": "≈", "simeq": "≈", "cong": "≅",
    "sim": "~", "neq": "≠", "ne": "≠", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "infty": "∞",
    "propto": "∝", "partial": "∂", "nabla": "∇", "angle": "∠", "degree": "°", "circ": "°", "hbar": "ħ",
    "ell": "ℓ", "AA": "Å", "angstrom": "Å", "to": "→", "rightarrow": "→", "longrightarrow": "→",
    "xrightarrow": "→", "Rightarrow": "⇒", "Longrightarrow": "⇒", "implies": "⇒", "leftarrow": "←",
    "longleftarrow": "←", "leftrightarrow": "↔", "rightleftharpoons": "⇌", "leftrightharpoons": "⇌",
    "rightleftarrows": "⇌", "uparrow": "↑", "downarrow": "↓", "therefore": "∴", "because": "∵",
    "prime": "′", "sum": "Σ", "int": "∫", "perp": "⊥", "parallel": "∥", "cdots": "…", "ldots": "…", "dots": "…",
}
# Layout commands that carry no content of their own ("\left(", "\quad", "\displaystyle").
_LAYOUT = {"left", "right", "big", "Big", "bigg", "Bigg", "quad", "qquad", "displaystyle", "textstyle",
           "limits", "nolimits", "hspace", "vspace", "newline", "medskip", "smallskip"}
# Commands whose argument is the content: "\text{ m}" → " m", "\ce{H2O}" → "H2O", "\vec{F}" → "F".
_WRAP_RE = re.compile(
    r"\\(?:text|textrm|textbf|textit|mathrm|mathbf|mathit|mathsf|mathcal|operatorname|rm|bf|it|mbox|ce|pu"
    r"|vec|hat|bar|overline|underline|overrightarrow|widehat|tilde|dot|ddot|boldsymbol|mathbb)\s*\{([^{}]*)\}"
)
_FRAC_RE = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_SQRT_RE = re.compile(r"\\sqrt\s*\{([^{}]*)\}")
_SQRT_N_RE = re.compile(r"\\sqrt\s*\[([^\]]*)\]\s*\{([^{}]*)\}")
_COMMAND_RE = re.compile(r"\\([A-Za-z]+)")


def _command(name: str) -> str:
    if name in _GREEK:
        return _GREEK[name]
    if name in _SYMBOLS:
        return f" {_SYMBOLS[name]} " if _SYMBOLS[name] in "→⇒←↔⇌×÷≈≠≤≥∴∵" else _SYMBOLS[name]
    if name in _LAYOUT:
        return " "
    return f" {name} "   # \sin, \log, \ln …: the word itself


def plain_science(text: str) -> str:
    """`text` with formulas in one plain notation: LaTeX commands as their symbols (\\lambda → λ,
    \\times → ×, \\frac{a}{b} → (a)/(b), \\text{ m} → m, \\ce{H2O} → H2O), Unicode super- and
    subscripts as plain text (10⁻¹⁹ → 10^-19, H₂O → H2O, Fe³⁺ → Fe^3+), the CBSE raised decimal
    point as a dot (0·2 → 0.2), "x 10^" / "* 10^" as "× 10^", every minus sign as "-", and the
    arrows of reactions as → and ⇌. Line breaks are kept; other runs of spaces become one."""
    if not text:
        return ""
    s = str(text)
    # Super- and subscripts first: NFKC would drop the "raised" meaning (10⁻¹⁹ → 10-19).
    s = _SUP_RUN.sub(lambda m: "^" + m.group(0).translate(_SUPERSCRIPT), s)
    s = _SUB_RUN.sub(lambda m: m.group(0).translate(_SUBSCRIPT), s)
    s = unicodedata.normalize("NFKC", s)          # µ → μ, Ω (ohm sign) → Ω, Å, full-width digits
    s = s.replace("⁄", "/")                       # NFKC writes ½ as 1⁄2
    # LaTeX.
    s = s.replace("\\\\", " ")
    s = re.sub(r"\\[()\[\]]", " ", s)
    s = s.replace("$", " ")
    s = re.sub(r"\\[,;:! ]", " ", s)
    s = re.sub(r"\\([%&#_{}])", r"\1", s)
    for _ in range(6):                            # nested: \frac{\sqrt{2}}{\text{m}}, \sqrt{[… 10^{-27} …]}
        before = s
        s = re.sub(r"\^\s*\{\s*([^{}]*?)\s*\}", lambda m: "^" + re.sub(r"\s+", "", m.group(1)), s)
        s = re.sub(r"_\s*\{\s*([^{}]*?)\s*\}", lambda m: re.sub(r"\s+", "", m.group(1)), s)
        s = _FRAC_RE.sub(r"(\1)/(\2)", s)
        s = _SQRT_N_RE.sub(r"(\2)^(1/\1)", s)
        s = _SQRT_RE.sub(r"√(\1)", s)
        s = _WRAP_RE.sub(r"\1", s)
        if s == before:
            break
    s = _COMMAND_RE.sub(lambda m: _command(m.group(1)), s)
    s = re.sub(r"\^\s*\{\s*([^{}]*?)\s*\}", lambda m: "^" + re.sub(r"\s+", "", m.group(1)), s)
    s = re.sub(r"(?<=[A-Za-z0-9)\]α-ωΑ-Ω])_(?=[A-Za-z0-9α-ωΑ-Ω])", "", s)   # H_2O → H2O, V_B → VB
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\^\s*°", "°", s)                 # 90^\circ → 90°
    # Reaction arrows and implications typed as text.
    s = re.sub(r"<=+>|<-+>|⇄|⇋", " ⇌ ", s)
    s = re.sub(r"(?<![<=-])-{1,2}>|⟶|⟹?⟶", " → ", s)
    s = re.sub(r"(?<![<=])=+>|⟹", " ⇒ ", s)
    # Numbers.
    s = s.replace("−", "-").replace("‐", "-").replace("‑", "-")
    s = re.sub(r"[–—](?=\s*[\d.])", "-", s)
    s = re.sub(r"(?<![A-Za-z\d.])(\d+)\s?[·∙⋅•](?=\d)", r"\1.", s)   # 0·2 → 0.2, not CuSO4·5H2O
    s = re.sub(r"(?<=[\d)])\s*[xX*✕✖·∙⋅]\s*(?=10\s*\^)", " × ", s)
    s = re.sub(r"μ\s+(?=(?:F|C|A|V|m|s|g|H|T|W|J|Ω|L|mol)\b)", "μ", s)   # "2 \mu F" → 2 μF
    s = re.sub(r"[^\S\n]+", " ", s)
    return "\n".join(line.strip() for line in s.split("\n")).strip()


# ═══════════════════════════════════════════════════════════════════════════════
#  For people: formulas as they are written on paper
# ═══════════════════════════════════════════════════════════════════════════════
#
# plain_science is for comparing ("10^-19", "H2O"). display_text is for the teacher reading a result:
# "$V = E - Ir = 2 - (0.5 \times 3) = 12 \text{ V}$" → "V = E − Ir = 2 − (0.5 × 3) = 12 V",
# "10^{-19}" and the typed "10^−19" → "10⁻¹⁹", "\text{H}_2\text{O}" → "H₂O", "\sqrt{2mK}" → "√(2mK)".

_TO_SUP = str.maketrans("0123456789+-−=()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁿ")
_TO_SUB = str.maketrans("0123456789+-−=()", "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎")
_ARGLESS = set(_GREEK) | set(_SYMBOLS) | _LAYOUT
# Math in the OCR's markdown: $$…$$, \[…\], \(…\), $…$ (one paragraph at most).
_MATH_RE = re.compile(
    r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<![\\$])\$(?!\$)((?:\\.|[^$\\\n]|\n(?![^\S\n]*\n))+?)\$",
    re.DOTALL)
_DISPLAY_WRAP_RE = re.compile(
    r"\\(?:text|textrm|textbf|textit|mathrm|mathbf|mathit|mathsf|mathcal|operatorname|rm|bf|it|mbox|pu"
    r"|vec|hat|bar|overline|underline|overrightarrow|widehat|tilde|dot|ddot|boldsymbol|mathbb)\s*\{([^{}]*)\}")
_DISPLAY_TAG_RE = re.compile(r"</?(?:b|i|u|s|em|strong|p|div|span|chem|mark|small|del|ins|sup|sub|br)\b[^>]*>",
                             re.IGNORECASE)


def _sup(content: str) -> str:
    """A power as written on paper: 10⁻¹⁹, x², Fe³⁺; ^(…) when it has no superscript form (e^(-E/kT))."""
    c = re.sub(r"\s+", "", content)
    if not c or c == "°":
        return c
    if all(ch in "0123456789+-−=()n" for ch in c):
        return c.translate(_TO_SUP)
    return f"^{c}" if len(c) == 1 else f"^({c})"


def _sub(content: str) -> str:
    """A subscript: H₂O, E₁; V_B, v_max (letters have no subscript form every font shows)."""
    c = re.sub(r"\s+", "", content)
    if not c:
        return ""
    if all(ch in "0123456789+-−=()" for ch in c):
        return c.translate(_TO_SUB)
    return f"_{c}" if len(c) == 1 or c.isalnum() else f"_({c})"


def _wrapped(t: str) -> bool:
    """Whether `t` is one bracketed group: "(a + b)", "[2(x)(y)]", not "(a) + (b)"."""
    if len(t) < 2 or t[0] + t[-1] not in ("()", "[]"):
        return False
    depth = 0
    for i, ch in enumerate(t):
        depth += ch in "(["
        depth -= ch in ")]"
        if depth == 0 and i < len(t) - 1:
            return False
    return depth == 0


def _group(t: str) -> str:
    t = t.strip()
    return t if re.fullmatch(r"[√∛∜]?[\w.′'°]+", t) or _wrapped(t) else f"({t})"


def _frac(m: "re.Match[str]") -> str:
    """\\frac{a}{b} → a/b, with brackets where the reading needs them: E/(R + r), (1/2)mv²."""
    out = f"{_group(m.group(1))}/{_group(m.group(2))}"
    after, before = m.string[m.end():m.end() + 1], m.string[m.start() - 1:m.start()] if m.start() else ""
    if (after and (after.isalnum() or after in "(√\\")) or (before and before.isalnum()):
        out = f"({out})"
    return out


def _root(t: str, degree: str = "") -> str:
    t = t.strip()
    sign = {"": "√", "2": "√", "3": "∛", "4": "∜"}.get(degree.strip())
    if sign is None:
        return f"{_group(t)}^(1/{degree.strip()})"
    simple = len(t) == 1 or re.fullmatch(r"\d+(?:\.\d+)?", t) is not None
    return f"{sign}{t}" if simple or _wrapped(t) else f"{sign}({t})"


def _ce(m: "re.Match[str]") -> str:
    """mhchem: \\ce{2H2 + O2 -> 2H2O} → 2H₂ + O₂ → 2H₂O, \\ce{Fe^3+} → Fe³⁺."""
    t = re.sub(r"<=>|<->", " ⇌ ", m.group(1))
    t = re.sub(r"->", " → ", t)
    t = re.sub(r"\^\s*([0-9]*[+\-−])", lambda x: x.group(1).translate(_TO_SUP), t)
    return re.sub(r"(?<=[A-Za-z)\]])(\d+)", lambda x: x.group(1).translate(_TO_SUB), t)


def _math_text(s: str, block: bool = False) -> str:
    """One LaTeX formula as it is written on paper."""
    s = s.replace("\\\\", "\n" if block else " ")
    s = (s.replace("\\{", "\x01").replace("\\}", "\x02").replace("\\&", "\x03").replace("\\_", "\x04")
         .replace("\\%", "%").replace("\\#", "#").replace("\\$", "$"))
    s = re.sub(r"\\(?:begin|end)\s*\{[^{}]*\}", " ", s).replace("&", " ")
    s = re.sub(r"\\(?:left|right)\s*\.|\\[hv]space\*?\s*\{[^{}]*\}|\\[,;:! >]", " ", s)
    # Commands without arguments first (λ, ×, ≈), so a fraction sees its symbols. A space after a
    # command name is not shown before a letter: \Delta m → Δm, 2 \mu F → 2 μF, \lambda = h → λ = h.
    s = re.sub(r"\\([A-Za-z]+)(?:[^\S\n]+(?=\w))?",
               lambda m: _command(m.group(1)) if m.group(1) in _ARGLESS else m.group(0), s)
    s = re.sub(r"\\[dt]?frac\s*(\d)\s*(\d)", r"\1/\2", s)
    for _ in range(8):                            # innermost first: \sqrt{[2(1.675 \times 10^{-27})]}
        before = s
        s = re.sub(r"\^\s*\{([^{}]*)\}", lambda m: _sup(m.group(1)), s)
        s = re.sub(r"_\s*\{([^{}]*)\}", lambda m: _sub(m.group(1)), s)
        s = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", _frac, s)
        s = re.sub(r"\\sqrt\s*\[([^\]]*)\]\s*\{([^{}]*)\}", lambda m: _root(m.group(2), m.group(1)), s)
        s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", lambda m: _root(m.group(1)), s)
        s = re.sub(r"\\ce\s*\{([^{}]*)\}", _ce, s)
        s = _DISPLAY_WRAP_RE.sub(r"\1", s)
        if s == before:
            break
    s = re.sub(r"\\([A-Za-z]+)", lambda m: _command(m.group(1)), s)      # \sin, \log: the word
    s = re.sub(r"\^\s*°", "°", s)                                        # 90^\circ → 90°
    s = re.sub(r"\^\s*([0-9n+\-−])", lambda m: _sup(m.group(1)), s)      # x^2, 3^1n
    s = re.sub(r"(?<=[\w)\]])_\s*([0-9])", lambda m: _sub(m.group(1)), s)  # H_2O
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"(?<![^\s(\[=+×÷/,])-(?=\s|[\d.(√])", "−", s)           # a minus, not p-n
    s = re.sub(r"([(\[])[^\S\n]+", r"\1", s)
    s = re.sub(r"[^\S\n]+([)\]])", r"\1", s)
    s = s.replace("\x01", "{").replace("\x02", "}").replace("\x03", "&").replace("\x04", "_")
    return re.sub(r"[^\S\n]+", " ", s).strip()


def display_text(text: str) -> str:
    """`text` (the OCR's markdown, a typed model answer, a model's feedback) as people read it on
    paper: formulas without LaTeX ($…$ → V = E − Ir = 12 V, 10^{-19} and 10^−19 → 10⁻¹⁹, H₂O, √(2mK),
    (a)/(b) as a/b), no markdown or HTML (bold, headings, <br>, <sup>), crossed-out writing marked as
    such. Only for showing: the evaluator compares answers in plain_science's notation. Never raises:
    text it cannot convert is returned as it was."""
    if not text:
        return ""
    try:
        return _display_text(str(text))
    except Exception:
        return str(text)


def _display_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"<math\b[^>]*>(.*?)</math>", lambda m: _math_text(m.group(1)), s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"<sup>(.*?)</sup>", lambda m: _sup(m.group(1)), s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"<sub>(.*?)</sub>", lambda m: _sub(m.group(1)), s, flags=re.IGNORECASE | re.DOTALL)
    s = _DISPLAY_TAG_RE.sub("", s)
    s = _MATH_RE.sub(lambda m: _math_text(m.group(1) or m.group(2) or m.group(3) or m.group(4) or "",
                                          block=bool(m.group(1) or m.group(2))), s)
    s = re.sub(r"\\([A-Za-z]+)\b", lambda m: _command(m.group(1)).strip() if m.group(1) in _ARGLESS else m.group(0), s)
    # Markdown.
    s = re.sub(r"(?m)^[^\S\n]{0,3}#{1,6}[^\S\n]+", "", s)
    s = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), s)
    s = re.sub(r"~~(.+?)~~", lambda m: f"[crossed out: {m.group(1).strip()}]", s, flags=re.DOTALL)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "[drawing]", s)
    s = re.sub(r"(?m)^[^\S\n]*\|?[\s|:]*-{3,}[\s|:-]*$\n?", "", s)       # a table's rule row
    s = re.sub(r"\[\[PAGE:\d+\]\]", "", s)
    # Powers typed as text: 10^−19, ^235U, s^-1, Fe^3+, Cl^-.
    s = re.sub(r"\^[^\S\n]*([+\-−]?\d+(?:[+\-−](?![\w(]))?|[+\-−](?![\w(]))",
               lambda m: m.group(1).translate(_TO_SUP), s)
    s = re.sub(r"√\(\[(.*?)\]\)", r"√[\1]", s)                          # plain_science's √([…])
    s = re.sub(r"[^\S\n]+([.,;:])(?=\s|$)", r"\1", s)                  # "12 V ." → "12 V."
    s = re.sub(r"[^\S\n]+", " ", s)
    s = "\n".join(line.strip() for line in s.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", s).strip()


# ═══════════════════════════════════════════════════════════════════════════════
#  Quantities: a number, its power of ten, its unit
# ═══════════════════════════════════════════════════════════════════════════════

_PREFIXES = {"p": 1e-12, "n": 1e-9, "μ": 1e-6, "u": 1e-6, "m": 1e-3, "c": 1e-2, "d": 1e-1,
             "k": 1e3, "M": 1e6, "G": 1e9}
# symbol → (factor to the canonical unit, canonical unit as {symbol: power})
_UNITS: Dict[str, Tuple[float, Dict[str, int]]] = {
    "m": (1.0, {"m": 1}), "g": (1e-3, {"kg": 1}), "s": (1.0, {"s": 1}), "A": (1.0, {"A": 1}),
    "K": (1.0, {"K": 1}), "mol": (1.0, {"mol": 1}), "N": (1.0, {"N": 1}), "J": (1.0, {"J": 1}),
    "W": (1.0, {"W": 1}), "Pa": (1.0, {"Pa": 1}), "C": (1.0, {"C": 1}), "V": (1.0, {"V": 1}),
    "Ω": (1.0, {"Ω": 1}), "F": (1.0, {"F": 1}), "H": (1.0, {"H": 1}), "T": (1.0, {"T": 1}),
    "Wb": (1.0, {"Wb": 1}), "Hz": (1.0, {"Hz": 1}), "S": (1.0, {"S": 1}), "D": (1.0, {"D": 1}),
    "eV": (1.602176634e-19, {"J": 1}), "L": (1e-3, {"m": 3}), "M": (1e3, {"mol": 1, "m": -3}),
    "atm": (101325.0, {"Pa": 1}), "bar": (1e5, {"Pa": 1}), "Å": (1e-10, {"m": 1}),
    "u": (1.66053906660e-27, {"kg": 1}), "amu": (1.66053906660e-27, {"kg": 1}),
    "rad": (1.0, {"rad": 1}), "°": (1.0, {"°": 1}), "°C": (1.0, {"°C": 1}), "%": (1.0, {"%": 1}),
    "cal": (4.184, {"J": 1}), "min": (60.0, {"s": 1}), "hr": (3600.0, {"s": 1}),
    "ppm": (1.0, {"ppm": 1}), "ppb": (1e-3, {"ppm": 1}), "torr": (133.322, {"Pa": 1}), "mmHg": (133.322, {"Pa": 1}),
}
# Spellings students use for the same units.
_UNIT_ALIASES = {
    "Kg": "kg", "KG": "kg", "Km": "km", "KJ": "kJ", "Kj": "kJ", "KV": "kV", "KΩ": "kΩ", "Mev": "MeV",
    "MEV": "MeV", "ev": "eV", "EV": "eV", "Kev": "keV", "hz": "Hz", "HZ": "Hz", "sec": "s", "secs": "s",
    "ohm": "Ω", "ohms": "Ω", "volt": "V", "volts": "V", "ampere": "A", "amperes": "A", "amp": "A", "amps": "A",
    "joule": "J", "joules": "J", "metre": "m", "metres": "m", "meter": "m", "meters": "m", "newton": "N",
    "newtons": "N", "coulomb": "C", "coulombs": "C", "tesla": "T", "henry": "H", "farad": "F", "farads": "F",
    "watt": "W", "watts": "W", "hertz": "Hz", "kelvin": "K", "mole": "mol", "moles": "mol", "gram": "g",
    "grams": "g", "kilogram": "kg", "kilograms": "kg", "litre": "L", "litres": "L", "liter": "L",
    "liters": "L", "dioptre": "D", "diopter": "D", "radian": "rad", "radians": "rad", "degree": "°", "degrees": "°",
    "mho": "S", "l": "L", "ml": "mL", "mL": "mL", "cc": "cm^3", "Torr": "torr", "PPM": "ppm",
}

_UNIT_ATOM_RE = re.compile(
    r"(?P<sep>\s*(?:/|·|\*|\.(?=[A-Za-zΩμÅ°])|\s)\s*|)(?P<open>\(?)"
    r"(?P<sym>°C|°|%|[A-Za-zΩμÅ]+)(?:\s*\^\s*(?P<eopen>\()?\s*(?P<exp>[-+]?\d+)(?(eopen)\s*\)))?(?P<close>\)?)"
)


def _unit_symbol(sym: str) -> Optional[Tuple[float, Dict[str, int]]]:
    """(factor, canonical unit) of one unit symbol with its prefix: "mA", "μF", "kΩ", "MeV", "cm"."""
    sym = _UNIT_ALIASES.get(sym, sym)
    if "^" in sym:                           # an alias such as "cc" → "cm^3"
        base, _, exp = sym.partition("^")
        one = _unit_symbol(base)
        return (one[0] ** int(exp), {k: v * int(exp) for k, v in one[1].items()}) if one else None
    if sym in _UNITS:
        return _UNITS[sym]
    if len(sym) >= 2 and sym[0] in _PREFIXES and sym[1:] in _UNITS and sym[1:] not in ("u", "amu", "%", "°", "°C"):
        factor, dims = _UNITS[sym[1:]]
        return _PREFIXES[sym[0]] * factor, dims
    return None


def read_unit(text: str) -> Tuple[str, float, Dict[str, int], int]:
    """The unit written at the start of `text` ("m s^-1 …", "μF (D)", "kg m/s"):
    (unit as written, factor to the canonical unit, canonical unit, characters read).
    ("", 1.0, {}, 0) when `text` does not start with a unit."""
    pos = 0
    written: List[str] = []
    factor = 1.0
    dims: Dict[str, int] = {}
    denominator = False
    in_paren = False
    while pos < len(text):
        m = _UNIT_ATOM_RE.match(text, pos)
        if not m or not m.group("sym"):
            break
        sep = (m.group("sep") or "").strip()
        if written and not m.group("sep") and not m.group("open"):
            break                                # "mK" right after "m": one word, not two units
        if not written and sep in ("/", "·", "*", "."):
            break
        if m.group("open") and sep != "/":
            break                                # "(D)" after "2 μF": the option chosen, not a unit
        if not m.group("exp") and not m.group("close") and re.match(r"[A-Za-z0-9(]", text[m.end():m.end() + 1]):
            break                                # "2H2O", "5H2O": a formula, not 2 henry
        one = _unit_symbol(m.group("sym"))
        if one is None:
            break
        if sep == "/":
            denominator = True
        if m.group("open"):
            in_paren = denominator
        exp = int(m.group("exp") or 1)
        if denominator:
            exp = -exp
        factor *= one[0] ** exp
        for k, v in one[1].items():
            dims[k] = dims.get(k, 0) + v * exp
        written.append(m.group(0).strip())
        pos = m.end()
        if m.group("close") and in_paren:
            in_paren = False
            denominator = False
        elif not in_paren and sep == "/":
            denominator = False                  # "m/s kg": only the next unit is divided
    dims = {k: v for k, v in dims.items() if v}
    unit = " ".join(written).replace("( ", "(")
    return unit, factor, dims, pos if written else 0


@dataclass
class Quantity:
    value: float                 # as written, in the written unit
    unit: str                    # the unit as written ("m", "kg m s^-1", "Ω"), "" when none
    text: str                    # the number and unit as written (plain notation)
    start: int                   # where it is in the plain text
    after_equals: bool           # written right after "=", "≈", "~" or an "Ans:" label
    si: float = 0.0              # the value in the canonical unit
    dims: Dict[str, int] = field(default_factory=dict)

    @property
    def has_unit(self) -> bool:
        return bool(self.unit)


_QTY_RE = re.compile(
    r"(?<![\w.^/])(?P<sign>[-+])?"
    r"(?:(?P<mant>\d+(?:\.\d+)?|\.\d+)"
    r"(?:\s*×\s*10\s*\^\s*\(?\s*(?P<exp>[-+]?\d+)\s*\)?"        # 2.34 × 10^-12
    r"|\s*[×xX*]\s*10\s*-(?P<exp_lost>\d{1,2})(?![\d.^])"         # 2.34 × 10-12 (the OCR lost the ^)
    r"|[eE](?P<exp2>[-+]?\d+)(?![A-Za-z])"                         # 2.34e-12
    r"|\s*/\s*(?P<den>\d+(?:\.\d+)?)(?![\d.^\w])"                  # 1/2
    r"|(?::|\s:\s)(?P<rden>\d+(?:\.\d+)?)(?![\d.^\w]))?"           # a ratio, 1:2 or 1 : 2 (not "Step 1: 5")
    r"|10\s*\^\s*\(?\s*(?P<exp3>[-+]?\d+)\s*\)?)"                  # 10^-6
    r"(?![\d.^])"
)
_EQUALS_BEFORE_RE = re.compile(r"(?:[=≈~∼]|\bis|\bans(?:wer)?\s*[:.\-]?|\bthen)\s*$", re.IGNORECASE)


def quantities(text: str, plain: bool = False) -> List[Quantity]:
    """Every number written in `text`, with its power of ten and unit, in order."""
    s = text if plain else plain_science(text)
    out: List[Quantity] = []
    consumed = 0                                 # end of the last quantity's unit ("mol^-1" is not a "1")
    for m in _QTY_RE.finditer(s):
        if m.start() < consumed or re.search(r"\^\s*\(?\s*[-+]?$", s[max(0, m.start() - 3):m.start()]):
            continue
        if m.group("exp3") is not None:
            value = 10.0 ** int(m.group("exp3"))
        else:
            value = float(m.group("mant"))
            if m.group("exp") is not None:
                value *= 10.0 ** int(m.group("exp"))
            elif m.group("exp_lost") is not None:
                value *= 10.0 ** -int(m.group("exp_lost"))
            elif m.group("exp2") is not None:
                value *= 10.0 ** int(m.group("exp2"))
            elif m.group("den") is not None or m.group("rden") is not None:
                den = float(m.group("den") or m.group("rden"))
                if den == 0:
                    continue
                value /= den
        if m.group("sign") == "-":
            value = -value
        ratio = m.group("den") is not None or m.group("rden") is not None
        unit, factor, dims, used = ("", 1.0, {}, 0) if ratio else read_unit(s[m.end():])
        end = m.end() + used
        consumed = end
        before = s[max(0, m.start() - 12):m.start()]
        out.append(Quantity(value=value, unit=unit, text=s[m.start():end].strip(), start=m.start(),
                            after_equals=bool(_EQUALS_BEFORE_RE.search(before)), si=value * factor, dims=dims))
    return out


def final_quantity(text: str) -> Optional[Quantity]:
    """The final value of a worked answer: the last number written with a unit, else the last one
    written after "=" (a ratio, a refractive index); None when there is neither."""
    qs = quantities(text)
    with_unit = [q for q in qs if q.has_unit]
    if with_unit:
        return with_unit[-1]
    after_eq = [q for q in qs if q.after_equals]
    return after_eq[-1] if after_eq else None


def option_value(option: str) -> Optional[Quantity]:
    """The value an MCQ option states ("0·2 A", "2 μF", "1/2", "0"); None for an option that is
    not one plain value ("1/√2", "2π", "remains the same")."""
    s = plain_science(option)
    if not s or re.search(r"[√π∞]|[A-Za-z]{4,}", s):
        return None
    qs = quantities(s, plain=True)
    return qs[0] if len(qs) == 1 else None


def same_value(a: Quantity, b: Quantity, rel_tol: float = 0.01) -> bool:
    """Two values are the same (after unit prefixes); a value without a unit is compared as written."""
    if a.has_unit and b.has_unit:
        if a.dims != b.dims:
            return False
        x, y = a.si, b.si
    else:
        x, y = a.value, b.value
    return abs(x - y) <= max(rel_tol * abs(y), 1e-12 if y == 0 else 0.0)


def looks_like_value(text: str) -> bool:
    """`text` (what follows a number) makes that number a value, not a question number: a decimal
    part, a power of ten, or a unit — "Ans: 12 V", "Ans. 2.34 × 10^-12 m", "Answer- 4 Ω".
    A one-letter unit counts only at the end of the line or before punctuation: "Ans 5 A cell is …"
    is the answer to question 5."""
    s = plain_science(text[:40])
    if re.match(r"^[.,]\d", s) or re.match(r"^\s*(?:×\s*10|[eE][-+]?\d|\^)", s):
        return True
    unit, _, _, used = read_unit(s.lstrip())
    if not unit:
        return False
    rest = s.lstrip()[used:]
    if len(unit) == 1 and unit.isalpha() and re.match(r"^\s*[A-Za-z]", rest):
        return False
    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  Final answer: the student's against the model answer's
# ═══════════════════════════════════════════════════════════════════════════════

FINAL_REL_TOL = 0.03          # rounding (2.3 for 2.34, g = 9.8 / 10) is not a wrong answer


@dataclass
class FinalCheck:
    verdict: str              # "match", "differ", or "" (cannot tell)
    key: str = ""             # the model answer's final value, as written
    student: str = ""         # the student's final value, as written
    note: str = ""            # "unit missing", "unit differs" …

    def describe(self) -> str:
        if not self.verdict:
            return ""
        same = "MATCH" if self.verdict == "match" else "DIFFER"
        extra = f" ({self.note})" if self.note else ""
        return f"model answer's final value {self.key}; student's final value {self.student} — they {same}{extra}"


def _fmt(q: Quantity) -> str:
    return q.text or f"{q.value:g}"


# "(1 mark)", "[½]", "(1M)", "1 mark for the formula": a marking note in a model answer, not a value.
_MARKS_NOTE_RE = re.compile(
    r"[(\[]\s*(?:[1-5](?:\.5)?|½|1/2|0\.5)\s*(?:\+\s*(?:[1-5](?:\.5)?|½|1/2|0\.5)\s*)*(?:marks?|mks?|M)?\s*[)\]]"
    r"|\b(?:[1-5](?:\.5)?|½|1/2|0\.5)\s*(?:marks?|mks?)\b",
    re.IGNORECASE,
)


def _close(a: float, b: float, rel_tol: float) -> bool:
    return abs(a - b) <= max(rel_tol * abs(b), 1e-12 if b == 0 else 0.0)


def compare_final(student_text: str, key_text: str, rel_tol: float = FINAL_REL_TOL) -> FinalCheck:
    """The student's final value against the model answer's (within `rel_tol`, after unit
    prefixes): "match", "differ", or "" when it cannot be told.

    The verdict leans to the student: "match" when the model answer's final value is anywhere
    in the student's answer (with the same kind of unit, or as the last value after "="), and
    "differ" only when it is nowhere and the student's own final value — the last one in the
    model answer's kind of unit — is another number. "" when either side has no final value, or
    the student's final value measures something else (a different quantity, not a wrong value)."""
    key_plain = _MARKS_NOTE_RE.sub(" ", key_text or "")
    key = final_quantity(key_plain)
    qs = quantities(student_text or "")
    if key is None or not qs:
        return FinalCheck("")
    # The key's final value is the last number it writes ("≈ 5.8 ppm" after "1030 g"): otherwise
    # it may be a given value, and the student is never told they differ from it.
    key_is_last = quantities(key_plain)[-1].start == key.start
    last_after_eq = next((q for q in reversed(qs) if q.after_equals), None)

    # The key's value written anywhere by the student: the final answer is there.
    for q in qs:
        if key.has_unit and q.has_unit:
            if q.dims == key.dims and _close(q.si, key.si, rel_tol):
                return FinalCheck("match", _fmt(key), _fmt(q))
        elif not key.has_unit and q.after_equals and _close(q.value, key.value, rel_tol):
            return FinalCheck("match", _fmt(key), _fmt(q))
    if key.has_unit and last_after_eq is not None and not last_after_eq.has_unit \
            and last_after_eq is qs[-1] and _close(last_after_eq.value, key.value, rel_tol):
        return FinalCheck("match", _fmt(key), _fmt(last_after_eq), "unit missing")

    # Not there: the student's own final value, in the key's kind of unit when there is one.
    if not key_is_last:
        return FinalCheck("")
    if key.has_unit:
        same_kind = [q for q in qs if q.has_unit and q.dims == key.dims]
        if same_kind:
            return FinalCheck("differ", _fmt(key), _fmt(same_kind[-1]))
        student = final_quantity(student_text)
        if student is None:
            return FinalCheck("")
        if student.has_unit:
            return FinalCheck("", _fmt(key), _fmt(student), "different units")
        return FinalCheck("differ", _fmt(key), _fmt(student), "unit missing")
    if last_after_eq is None or last_after_eq.has_unit:
        return FinalCheck("")
    return FinalCheck("differ", _fmt(key), _fmt(last_after_eq))


# ═══════════════════════════════════════════════════════════════════════════════
#  Working: does each step add up?
# ═══════════════════════════════════════════════════════════════════════════════
#
# "R = E/I − r = 21/3 − 3 = 4 Ω" adds up; the OCR's "2/0.5 − 3 = 4 Ω" does not (Physics Final, Dec
# 2026: the OCR copied numbers from the line above and a correct answer lost its mark). A step that
# does not add up is the student's slip or the OCR's misreading: either way a teacher should look.

# Where one equation ends and the next begins on a line: "1/2, so C = 2 μF". A comma or colon
# before a digit is part of a number or a ratio ("1,000", "1:2"), not a break.
_STEP_BREAK_RE = re.compile(
    r",(?!\s*\d)|;|:(?!\s*\d)|[∴⇒→]|\s(?:so|hence|thus|therefore|then|and|where|but|or|i\.e\.?|ans(?:wer)?)\s",
    re.IGNORECASE,
)
_NUMERIC_EXPR_RE = re.compile(r"[\d\s.+\-×*/÷()\[\]^√π]+")
_TRAILING_OPTION_RE = re.compile(r"^[\s.,;!)\]]*(?:\(\s*[A-Da-d]\s*\))?[\s.,;!)\]]*$")


def _evaluate(expr: str) -> Optional[float]:
    """The value of a plain arithmetic expression ("21/3 - 3", "150 × 1.6 × 10^-19", "√(2 × 4.5)",
    "2(1.675 × 10^-27)(2.4 × 10^-17)", "2π"), or None for anything else. No names but sqrt, no huge
    powers, and two numbers side by side ("2 3") are not read as a product."""
    import ast
    import operator

    e = expr.replace("×", "*").replace("÷", "/").replace("π", "(3.141592653589793)").replace("^", "**")
    e = e.replace("[", "(").replace("]", ")")
    e = re.sub(r"\*\s*10\s*-\s*(\d{1,2})(?![\d.])", r"* 10**-\1", e)      # "× 10-12": the OCR lost the ^
    e = re.sub(r"√\s*\(", "sqrt(", e)
    e = re.sub(r"√\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", e)
    if "√" in e or re.search(r"\d\s+\d", e):
        return None
    # A product written without its sign: 2(1.675 × 10^-27)(2.4 × 10^-17), 2√3, (a)(b).
    e = re.sub(r"(?<=[\d.)])\s*(?=\(|sqrt)", "*", e)
    e = re.sub(r"\)\s*(?=\d)", ")*", e)
    try:
        tree = ast.parse(e.strip(), mode="eval")
    except (SyntaxError, ValueError):
        return None
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def value(node: Any) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = value(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            base, power = value(node.left), value(node.right)
            if abs(power) > 400:
                raise ValueError("power too large")
            return base ** power
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt"
                and len(node.args) == 1 and not node.keywords):
            v = value(node.args[0])
            if v < 0:
                raise ValueError("square root of a negative")
            return v ** 0.5
        raise ValueError("not arithmetic")

    try:
        result = value(tree.body)
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None
    return result if isinstance(result, float) and result == result and abs(result) != float("inf") else None


def _side_value(side: str) -> Optional[Tuple[float, float, Dict[str, int]]]:
    """One side of an "=": (value as written, value in the canonical unit, unit) when it is only
    arithmetic with an optional unit after it ("2.4 × 10^-17 J", "2 μF (D)"); None otherwise."""
    side = side.strip()
    m = _NUMERIC_EXPR_RE.match(side)
    if not m or not re.search(r"\d", m.group(0)):
        return None
    expr, rest = m.group(0), side[m.end():]
    unit, factor, dims, used = read_unit(rest.lstrip()) if rest.strip() else ("", 1.0, {}, 0)
    if rest.strip() and not unit:
        return None                                   # words, a variable: not a value
    if not _TRAILING_OPTION_RE.match(rest.lstrip()[used:]):
        return None
    value = _evaluate(expr)
    if value is None:
        return None
    return value, value * factor, dims


def working_slips(text: str, rel_tol: float = FINAL_REL_TOL, approx_tol: float = 0.1) -> List[str]:
    """Steps of the working that do not add up: "a = b" where both sides are numbers (or arithmetic,
    with or without a unit) of different value. Sides with letters are not judged, nor two sides in
    different kinds of unit. "≈" is given `approx_tol`. Each slip as written ("2/0.5 - 3 = 4 Ω")."""
    slips: List[str] = []
    for line in plain_science(text or "").split("\n"):
        parts = re.split(r"(=|≈)", line)
        sides, ops = parts[0::2], parts[1::2]
        for i, op in enumerate(ops):
            left = _STEP_BREAK_RE.split(sides[i])[-1]
            right = _STEP_BREAK_RE.split(sides[i + 1])[0]
            a, b = _side_value(left), _side_value(right)
            if a is None or b is None or (a[2] and b[2] and a[2] != b[2]):
                continue
            tol = approx_tol if op == "≈" else rel_tol
            if not (_close(a[1], b[1], tol) or _close(a[0], b[0], tol)):
                slips.append(f"{left.strip()} {op} {right.strip()}")
    return slips


_CALCULATION_RE = re.compile(
    r"\b(?:calculate|compute|find|determine|evaluate|estimate|obtain|work\s+out|how\s+much|how\s+many|"
    r"what\s+(?:is|will\s+be|would\s+be)\s+the\s+(?:value|magnitude|ratio|number)|value\s+of)\b",
    re.IGNORECASE,
)


def is_calculation(question_text: str) -> bool:
    """The question asks for a value to be worked out ("Calculate …", "Find the resistance …")."""
    return bool(_CALCULATION_RE.search(question_text or ""))


_SCIENCE_HINT_RE = re.compile(
    r"\\(?:frac|sqrt|times|ce|Omega|lambda|mu|Delta|rightarrow)|[×√→⇌Ωλμ°]|\d\s*(?:×|x)\s*10\s*\^"
    r"|\b[A-Z][a-z]?\d*(?:\s*\+\s*[A-Z][a-z]?\d*)+\s*(?:→|->|⇌|=)",
)


def is_science(*texts: str) -> bool:
    """Formulas, units or a reaction in the question or its model answer (physics, chemistry,
    or any numerical): the marking prompt then explains the notation and step marking."""
    joined = " ".join(t for t in texts if t)
    if not joined:
        return False
    if _SCIENCE_HINT_RE.search(joined):
        return True
    return any(q.has_unit for q in quantities(joined))
