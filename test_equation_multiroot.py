"""Multi-root + LaTeX tests. Each of these was a REAL bug found by running
the code, not a hypothetical: multi-root answers silently dropped all but
the last root, then crashed the whole request once fixed (':g' on a list),
and LaTeX output initially captured prose fragments like 'so x'."""
from engine.consensus import analyze_responses
from engine.equation import compare_equations, extract_all_solutions


def _pair(a, b):
    r = analyze_responses([{"model": "A", "answer": a}, {"model": "B", "answer": b}])
    return r["pairwise"][0]


def test_quadratic_same_roots_different_order_agree():
    p = _pair("x^2 + 3x + 2 = 0, solving: x = -1 or x = -2", "Factoring gives x = -2 or x = -1")
    assert p["label"] == "AGREE" and p["evidence"]["equation"] == "MATCH"


def test_quadratic_different_roots_contradict():
    p = _pair("x^2 - 5x + 6 = 0, so x = 2 or x = 3", "x^2 - 5x + 6 = 0, so x = 2 or x = 4")
    assert p["label"] == "CONTRADICT" and p["evidence"]["equation"] == "CONFLICT"


def test_quadratic_does_not_crash_pipeline():
    # Regression: formatting a list of roots with ':g' used to raise TypeError.
    p = _pair("so x = 1 or x = 2", "so x = 1 or x = 2")
    assert p["label"] == "AGREE"


def test_extract_all_solutions_dedupes_and_sorts():
    assert extract_all_solutions("x = 3, x = 1, x = 3") == [1.0, 3.0]


def test_latex_strips_prose_prefix():
    _, d = compare_equations("Solving 2x + 5 = 15: so x = 5.", "The answer is x = 5")
    assert d["a_latex"].startswith("x = ") and d["b_latex"].startswith("x = ")


def test_latex_handles_arbitrary_phrasing():
    _, d = compare_equations("We can conclude that z = 100", "z = 100")
    assert d["a_latex"] == "z = 100"


def test_injection_still_blocked():
    from engine.equation import extract_final_equation
    assert extract_final_equation('r = __import__("os").system("echo x")') is None
