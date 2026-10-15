
import unittest

from mental_model_validation import validate_mental_model


class MentalModelValidationTests(unittest.TestCase):

    def test_valid_model(self):
        model = {
            "notations": [
                {
                    "symbol": "L_S(h)",
                    "meaning": "Training error",
                }
            ],
            "concepts": [],
            "formulas": [
                {
                    "name": "Training error",
                    "latex": r"L_S(h)=\frac{1}{m}\sum_{i=1}^{m}\mathbf{1}[h(x_i)\ne y_i]",
                    "interpretation": "Fraction of training predictions that are wrong.",
                }
            ],
        }

        self.assertEqual(validate_mental_model(model), [])

    def test_incomplete_formula(self):
        model = {
            "notations": [],
            "concepts": [],
            "formulas": [
                {
                    "name": "Training error",
                    "latex": "L_S(h)",
                    "interpretation": "Training error",
                }
            ],
        }

        warnings = validate_mental_model(model)

        self.assertTrue(
            any("incomplete formula" in w for w in warnings)
        )

    def test_invalid_notation(self):
        model = {
            "notations": [
                {
                    "symbol": "overfitting",
                    "meaning": "A concept",
                }
            ],
            "concepts": [],
            "formulas": [],
        }

        warnings = validate_mental_model(model)

        self.assertTrue(
            any("math symbol" in w for w in warnings)
        )

    def test_missing_interpretation(self):
        model = {
            "notations": [],
            "concepts": [],
            "formulas": [
                {
                    "name": "Training error",
                    "latex": "L_S(h)=0",
                    "interpretation": "",
                }
            ],
        }

        warnings = validate_mental_model(model)

        self.assertTrue(
            any("interpretation" in w for w in warnings)
        )


    def test_summation_without_lhs(self):
        model = {
            "notations": [],
            "concepts": [],
            "formulas": [
                {
                    "name": "Training Error",
                    "latex": (
                        r"\frac{1}{n}\sum_{i=1}^{n}"
                        r"\mathbf{1}[h(x_i)\neq y_i]"
                    ),
                    "interpretation": "Average training error",
                }
            ],
        }

        warnings = validate_mental_model(model)

        self.assertTrue(
            any("incomplete formula" in w for w in warnings)
        )


    def test_missing_formula_notation(self):
        model = {
            "notations": [
                {
                    "symbol": "L_S(h)",
                    "meaning": "Training error",
                }
            ],
            "concepts": [],
            "formulas": [
                {
                    "name": "True Error",
                    "latex": r"L_D(h)=\Pr_{(x,y)\sim D}[h(x)\neq y]",
                    "interpretation": "Population error",
                }
            ],
        }

        warnings = validate_mental_model(model)

        self.assertTrue(
            any("no matching notation" in w for w in warnings)
        )



    def test_matching_formula_notation(self):
        model = {
            "notations": [
                {
                    "symbol": "L_{D}(h)",
                    "meaning": "True error",
                }
            ],
            "concepts": [],
            "formulas": [
                {
                    "name": "True Error",
                    "latex": r"L_D(h)=\Pr_{(x,y)\sim D}[h(x)\neq y]",
                    "interpretation": "Population error",
                }
            ],
        }

        warnings = validate_mental_model(model)

        self.assertFalse(
            any("no matching notation" in w for w in warnings)
        )

    
    def test_unbound_label_expectation(self):
        model = {
            "notations": [],
            "concepts": [],
            "formulas": [
                {
                    "name": "True Error",
                    "latex": (
                        r"L_D(h)=\mathbb{E}_{x\sim D}"
                        r"[\mathbf{1}(h(x)\neq y)]"
                    ),
                    "interpretation": "Expected classification error",
                }
            ],
        }

        warnings = validate_mental_model(model)

        self.assertTrue(
            any("samples x alone" in w for w in warnings)
        )

    def test_joint_distribution_expectation(self):
        model = {
            "notations": [],
            "concepts": [],
            "formulas": [
                {
                    "name": "True Error",
                    "latex": (
                        r"L_D(h)=\mathbb{E}_{(x,y)\sim D}"
                        r"[\mathbf{1}(h(x)\neq y)]"
                    ),
                    "interpretation": "Expected classification error",
                }
            ],
        }

        warnings = validate_mental_model(model)

        self.assertFalse(
            any("samples x alone" in w for w in warnings)
        )



if __name__ == "__main__":
    unittest.main()
