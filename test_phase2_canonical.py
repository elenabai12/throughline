"""Offline regression tests for ThroughLine's single-source model schema."""

import unittest

from pydantic import ValidationError

from phase2_canonical import MentalModelV2, resolved_relationships


def example_model():
    return {
        "focus_id": "true_error",
        "notations": [{"symbol": "D", "meaning": "Data distribution"}],
        "concepts": [
            {"id": "distribution", "name": "Probability distribution", "role": "prerequisite",
             "explanation": "Provides probabilities for possible examples."},
            {"id": "expectation", "name": "Expected value", "role": "prerequisite",
             "explanation": "Averages quantities using their probabilities."},
            {"id": "loss", "name": "Loss function", "role": "prerequisite",
             "explanation": "Defines the cost for one example."},
            {"id": "true_error", "name": "True error", "role": "focus",
             "explanation": "Expected loss under the distribution."},
        ],
        "formulas": [
            {"id": "true_error_formula", "name": "True error definition",
             "latex": r"L_D(h)=\mathbb{E}_{(x,y)\sim D}[\ell(h(x),y)]",
             "interpretation": "Expected per-example loss."},
        ],
        "relationships": [
            {"source_id": "distribution", "target_id": "expectation", "type": "prerequisite_for",
             "rationale": "The distribution provides the weights used in the expectation."},
            {"source_id": "expectation", "target_id": "true_error", "type": "used_in",
             "rationale": "True error averages loss over the distribution."},
            {"source_id": "loss", "target_id": "true_error", "type": "used_in",
             "rationale": "The loss specifies what is averaged."},
            {"source_id": "true_error", "target_id": "true_error_formula", "type": "defined_by",
             "rationale": "This equation defines the expected loss."},
        ],
    }


class CanonicalModelTests(unittest.TestCase):
    def setUp(self):
        self.data = example_model()

    def test_valid_example(self):
        model = MentalModelV2.model_validate(self.data)
        self.assertEqual(len(model.relationships), 4)

    def test_formula_is_stored_once_and_referenced_by_id(self):
        model = MentalModelV2.model_validate(self.data)
        self.assertEqual(len(model.formulas), 1)
        self.assertEqual(model.relationships[-1].target_id, model.formulas[0].id)
        self.assertNotIn("latex", model.relationships[-1].model_dump())

    def test_resolved_links_are_ready_for_display(self):
        model = MentalModelV2.model_validate(self.data)
        rows = resolved_relationships(model)
        self.assertEqual(rows[-1]["source"], "True error")
        self.assertEqual(rows[-1]["target"], "True error definition")

    def test_missing_formula_id_is_rejected(self):
        self.data["relationships"][-1]["target_id"] = "missing_formula"
        with self.assertRaises(ValidationError):
            MentalModelV2.model_validate(self.data)

    def test_duplicate_ids_are_rejected(self):
        self.data["concepts"][1]["id"] = "distribution"
        with self.assertRaises(ValidationError):
            MentalModelV2.model_validate(self.data)

    def test_concept_formula_id_collision_is_rejected(self):
        self.data["formulas"][0]["id"] = "loss"
        with self.assertRaises(ValidationError):
            MentalModelV2.model_validate(self.data)

    def test_empty_formula_latex_is_rejected(self):
        self.data["formulas"][0]["latex"] = "  "
        with self.assertRaises(ValidationError):
            MentalModelV2.model_validate(self.data)

    def test_defined_by_reversed_is_rejected(self):
        link = self.data["relationships"][-1]
        link["source_id"], link["target_id"] = link["target_id"], link["source_id"]
        with self.assertRaises(ValidationError):
            MentalModelV2.model_validate(self.data)

    def test_unknown_focus_rejected(self):
        self.data["focus_id"] = "missing"
        with self.assertRaises(ValidationError):
            MentalModelV2.model_validate(self.data)

    def test_focus_role_must_be_unique(self):
        self.data["concepts"][0]["role"] = "focus"
        with self.assertRaises(ValidationError):
            MentalModelV2.model_validate(self.data)

    def test_no_forced_relationships(self):
        self.data["relationships"] = []
        self.assertEqual(MentalModelV2.model_validate(self.data).relationships, [])


if __name__ == "__main__":
    unittest.main()
