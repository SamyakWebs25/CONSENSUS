import unittest
from engine.equation import compare_equations, extract_final_equation, _is_safe_expression


class TestEquationSafety(unittest.TestCase):
    def test_blocks_code_injection_attempt(self):
        # Verified during development: sympy's sympify() will actually
        # execute a plain os.system() call embedded in a string if you
        # pass it through unchecked. This is the regression test for the
        # gate that prevents that.
        payload = '__import__("os").system("echo pwned")'
        self.assertFalse(_is_safe_expression(payload))
        label, detail = compare_equations(payload, "x = 5")
        self.assertEqual(label, "NONE")  # never evaluated, safely ignored

    def test_rejects_expression_containing_extra_equals(self):
        self.assertFalse(_is_safe_expression("5 = 5 = 5"))


class TestEquationExtraction(unittest.TestCase):
    def test_simple_variable_equation(self):
        info = extract_final_equation("The answer is x = 5.")
        self.assertIsNotNone(info)
        self.assertEqual(info.value, 5.0)

    def test_arithmetic_equation(self):
        info = extract_final_equation("2 + 2 = 4")
        self.assertEqual(info.value, 4.0)

    def test_algebra_with_implicit_multiplication(self):
        info = extract_final_equation("Solving 3x + 2 = 11, we get x = 3.")
        # Takes the LAST equation in the text -- "x = 3", the final answer.
        self.assertEqual(info.value, 3.0)

    def test_no_equation_returns_none(self):
        self.assertIsNone(extract_final_equation("The sky is blue."))


class TestCompareEquations(unittest.TestCase):
    def test_matching_final_answers(self):
        label, detail = compare_equations(
            "The answer is x = 5.", "Solving the equation, x = 5."
        )
        self.assertEqual(label, "MATCH")

    def test_conflicting_final_answers(self):
        label, detail = compare_equations("So x = 5.", "Therefore x = 7.")
        self.assertEqual(label, "CONFLICT")
        self.assertEqual(detail["a_value"], 5.0)
        self.assertEqual(detail["b_value"], 7.0)

    def test_wrong_arithmetic_flagged(self):
        label, _ = compare_equations("2 + 2 = 4", "2 + 2 = 5")
        self.assertEqual(label, "CONFLICT")

    def test_no_equation_on_either_side_is_none(self):
        label, _ = compare_equations("The sky is blue.", "Grass is green.")
        self.assertEqual(label, "NONE")

    def test_equation_on_only_one_side_is_none(self):
        label, _ = compare_equations("x = 5", "The sky is blue.")
        self.assertEqual(label, "NONE")


if __name__ == "__main__":
    unittest.main()
