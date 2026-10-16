import unittest

from pydantic import ValidationError
from phase2_schema import LogicFlow


def sample():
    return {
        "focus_id": "true_error",
        "nodes": [
            {"id": "distribution", "label": "Probability distribution", "kind": "concept", "role": "prerequisite", "description": "Assigns probabilities to examples."},
            {"id": "expectation", "label": "Expected value", "kind": "concept", "role": "prerequisite", "description": "Weights losses by their probabilities."},
            {"id": "true_error", "label": "True error", "kind": "concept", "role": "focus", "description": "Expected zero-one loss."},
            {"id": "definition", "label": "True error formula", "kind": "formula", "role": "supporting", "description": "Defines population risk.", "latex": r"L_D(h)=\mathbb{E}_{(x,y)\sim D}[\mathbf{1}(h(x)\ne y)]"},
        ],
        "relationships": [
            {"source_id": "distribution", "target_id": "expectation", "type": "prerequisite_for", "rationale": "The distribution provides the probabilities used in an expectation."},
            {"source_id": "expectation", "target_id": "true_error", "type": "used_in", "rationale": "True error averages zero-one losses over the data distribution."},
            {"source_id": "true_error", "target_id": "definition", "type": "defined_by", "rationale": "The equation states true error as expected zero-one loss."},
        ],
    }


class LogicFlowSchemaTests(unittest.TestCase):
    def test_valid_prerequisite_flow(self):
        model = LogicFlow.model_validate(sample())
        self.assertEqual(len(model.relationships), 3)

    def test_allows_focus_only_without_forced_edges(self):
        obj = sample()
        obj["nodes"] = [obj["nodes"][2]]
        obj["relationships"] = []
        self.assertEqual(LogicFlow.model_validate(obj).relationships, [])

    def test_duplicate_ids_rejected(self):
        obj = sample()
        obj["nodes"][1]["id"] = "distribution"
        with self.assertRaises(ValidationError):
            LogicFlow.model_validate(obj)

    def test_missing_edge_endpoint_rejected(self):
        obj = sample()
        obj["relationships"][0]["target_id"] = "missing"
        with self.assertRaises(ValidationError):
            LogicFlow.model_validate(obj)

    def test_self_link_rejected(self):
        obj = sample()
        obj["relationships"][0]["target_id"] = "distribution"
        with self.assertRaises(ValidationError):
            LogicFlow.model_validate(obj)

    def test_undefined_type_rejected(self):
        obj = sample()
        obj["relationships"][0]["type"] = "related_to"
        with self.assertRaises(ValidationError):
            LogicFlow.model_validate(obj)

    def test_blank_rationale_rejected(self):
        obj = sample()
        obj["relationships"][0]["rationale"] = "   "
        with self.assertRaises(ValidationError):
            LogicFlow.model_validate(obj)

    def test_formula_requires_latex(self):
        obj = sample()
        obj["nodes"][-1]["latex"] = ""
        with self.assertRaises(ValidationError):
            LogicFlow.model_validate(obj)

    def test_defined_by_must_target_formula(self):
        obj = sample()
        obj["relationships"][-1]["target_id"] = "expectation"
        with self.assertRaises(ValidationError):
            LogicFlow.model_validate(obj)


if __name__ == "__main__":
    unittest.main()
