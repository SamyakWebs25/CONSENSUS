"""
Equation Engine — detects a simple math equation in a claim's text
("x = 5", "2 + 2 = 4", "3x + 2 = 11") and, when both claims in a pair
contain one, compares their final numeric answer directly. This is a
suggestion from a real hackathon judge: LLMs asked the same math
question sometimes give textually very different but numerically
identical (or numerically different but textually similar) answers,
which the text-similarity/structure signals alone can't judge -- this
is pure arithmetic, so it should be checked with arithmetic, not NLP.

SECURITY: this evaluates text pulled from user input as a math
expression, which is inherently risky (sympy's sympify() is NOT safe on
arbitrary strings by default -- verified during development that
sympify() will actually execute a plain os.system() call embedded in a
string). Two independent gates prevent that:
  1. The extraction regex only ever captures a narrow set of math
     characters in the first place.
  2. _is_safe_expression() re-validates that same narrow allowlist
     immediately before any string reaches sympy, regardless of how it
     was produced -- so a bug in the extraction regex alone could never
     open this up.
Nothing here is ever passed to eval(), exec(), or a raw sympify() call
without first clearing both gates.
"""
import re
from dataclasses import dataclass
from typing import Optional

try:
    import sympy
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application
    _TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
    _SYMPY_AVAILABLE = True
except ImportError:
    _SYMPY_AVAILABLE = False


# Common English connectors that land inside the LHS capture when a
# solution follows normal prose ("...so x = 5" captures "so x", not "x").
_LHS_FILLER = re.compile(r"^(so|thus|therefore|then|hence|giving|gives|which gives)\s+", re.IGNORECASE)


def _to_latex(raw_expr: str) -> Optional[str]:
    """Proper math typesetting via sympy's own latex() converter.
    Returns None (never raises) if the expression can't be parsed; the
    frontend then shows the original text instead."""
    if not _SYMPY_AVAILABLE:
        return None
    raw_expr = _LHS_FILLER.sub("", raw_expr.strip())
    parsed = _safe_parse(raw_expr)
    # A filler-word list can't cover every phrasing ("the answer is y").
    # General fallback: the real variable is almost always the LAST token
    # before "=", so retry with just that if the full capture is messy.
    if parsed is None or (hasattr(parsed, "free_symbols") and len(parsed.free_symbols) > 1):
        tokens = raw_expr.split()
        retry = _safe_parse(tokens[-1]) if tokens else None
        if retry is not None:
            parsed = retry
    if parsed is None:
        return None
    try:
        return sympy.latex(parsed)
    except Exception:
        return None

# Equation-shaped text: something, an "=", something else. Kept
# deliberately narrow -- letters, digits, whitespace, and basic math
# operators/parens only. This is gate #1 (see module docstring).
_EQUATION_PATTERN = re.compile(
    r"\b([a-zA-Z0-9\s\+\-\*/\^\(\)\.]{1,40}?)\s*=\s*([a-zA-Z0-9\s\+\-\*/\^\(\)\.]{1,40}?)(?=\.(?!\d)|[,;\s]|$)"
)
# Gate #2: re-validated independently right before sympy ever sees the
# string, so this check alone -- not the regex above -- is what actually
# guarantees safety.
_SAFE_CHARS = re.compile(r"^[0-9a-zA-Z\s\+\-\*/\^\(\)\.=]+$")


@dataclass
class EquationInfo:
    raw_lhs: str
    raw_rhs: str
    value: Optional[float]  # the RHS evaluated as a plain real number, if possible


def _is_safe_expression(expr: str) -> bool:
    return bool(_SAFE_CHARS.match(expr)) and "=" not in expr


def _safe_parse(expr: str):
    if not _is_safe_expression(expr):
        return None
    cleaned = expr.replace("^", "**")
    try:
        return parse_expr(cleaned, transformations=_TRANSFORMS)
    except Exception:
        return None


def extract_final_equation(text: str) -> Optional[EquationInfo]:
    """Find the LAST equation-shaped substring in text (the final-answer
    line is usually last, e.g. "...so x = 5.") and try to evaluate its
    right-hand side to a plain real number. Returns None if sympy isn't
    installed, no equation-shaped text is found, or the RHS doesn't
    reduce to a plain real number (e.g. it still has a free variable)."""
    if not _SYMPY_AVAILABLE:
        return None
    matches = list(_EQUATION_PATTERN.finditer(text))
    if not matches:
        return None
    lhs_raw, rhs_raw = matches[-1].group(1).strip(), matches[-1].group(2).strip()
    if not lhs_raw or not rhs_raw:
        return None

    rhs_parsed = _safe_parse(rhs_raw)
    if rhs_parsed is None:
        return None
    try:
        numeric = complex(rhs_parsed.evalf())
    except Exception:
        return None
    if abs(numeric.imag) > 1e-9:
        return None  # not a plain real value (still symbolic, or genuinely complex)
    return EquationInfo(raw_lhs=lhs_raw, raw_rhs=rhs_raw, value=numeric.real)


_VAR_VALUE_PATTERN = re.compile(r"\b([a-zA-Z])\s*=\s*(-?\d+(?:\.\d+)?)\b")


def extract_all_solutions(text: str):
    """Multi-root support: a quadratic states several 'x = value' lines
    for the SAME variable ('x = -1 or x = -2'). extract_final_equation()
    only keeps the LAST match, silently dropping earlier roots. This
    collects every 'var = number' for whichever variable is solved for
    most often and returns the sorted distinct values, or None."""
    matches = _VAR_VALUE_PATTERN.findall(text)
    if not matches:
        return None
    from collections import Counter
    target_var, _ = Counter(v for v, _ in matches).most_common(1)[0]
    values = sorted({float(val) for v, val in matches if v == target_var})
    return values or None


def _full_latex(eq):
    l = _to_latex(eq.raw_lhs.replace("^", "**"))
    r = _to_latex(eq.raw_rhs.replace("^", "**"))
    return f"{l} = {r}" if l and r else None


def solution_set_latex(text: str):
    """LaTeX like 'x \\in \\{2, 3\\}' for the multi-root answer, or None."""
    matches = _VAR_VALUE_PATTERN.findall(text)
    if not matches:
        return None
    from collections import Counter
    var, _ = Counter(v for v, _ in matches).most_common(1)[0]
    vals = sorted({float(val) for v, val in matches if v == var})
    return var + " \\in \\{" + ", ".join(f"{x:g}" for x in vals) + "\\}"


def latex_for_text(text: str):
    """Typeset every equation-shaped span in text. Returns a list of
    {'raw': str, 'latex': str}. Same two-gate safety as the rest of this
    module: nothing reaches sympy unless it passes _is_safe_expression."""
    out = []
    if not _SYMPY_AVAILABLE:
        return out
    for m in _EQUATION_PATTERN.finditer(text or ""):
        lhs, rhs = m.group(1).strip(), m.group(2).strip()
        lhs_l = _to_latex(lhs.replace("^", "**"))
        rhs_l = _to_latex(rhs.replace("^", "**"))
        if lhs_l and rhs_l:
            out.append({"raw": f"{lhs} = {rhs}", "latex": f"{lhs_l} = {rhs_l}"})
        if len(out) >= 12:
            break
    return out


def compare_equations(text_a: str, text_b: str):
    """Returns ('MATCH' | 'CONFLICT' | 'NONE', detail_dict). NONE means
    the signal doesn't apply -- never treated as agreement/disagreement.
    Multi-root path compares full solution SETS (order-independent);
    otherwise the original single-final-answer comparison, unchanged."""
    solutions_a = extract_all_solutions(text_a)
    solutions_b = extract_all_solutions(text_b)
    if solutions_a and solutions_b and (len(solutions_a) > 1 or len(solutions_b) > 1):
        same = solutions_a == solutions_b
        return ("MATCH" if same else "CONFLICT"), {
            "a_equation": "solutions: " + ", ".join(f"{v:g}" for v in solutions_a),
            "b_equation": "solutions: " + ", ".join(f"{v:g}" for v in solutions_b),
            "a_value": solutions_a, "b_value": solutions_b,
            "a_latex": solution_set_latex(text_a), "b_latex": solution_set_latex(text_b),
        }

    eq_a = extract_final_equation(text_a)
    eq_b = extract_final_equation(text_b)
    if eq_a is None or eq_b is None:
        return "NONE", None
    same = abs(eq_a.value - eq_b.value) < 1e-6
    return ("MATCH" if same else "CONFLICT"), {
        "a_equation": f"{eq_a.raw_lhs} = {eq_a.raw_rhs}",
        "b_equation": f"{eq_b.raw_lhs} = {eq_b.raw_rhs}",
        "a_value": eq_a.value, "b_value": eq_b.value,
        "a_latex": _full_latex(eq_a), "b_latex": _full_latex(eq_b),
    }
