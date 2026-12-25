"""Offline integration tests. These never call Qwen, Nebius, or Gradio."""

import json
import unittest

from pydantic import ValidationError

from phase2_live_adapter import parse_canonical_extraction, render_live_sidebar
from test_phase2_canonical import example_model


class LiveAdapterTests(unittest.TestCase):
    def test_valid_response_renders_every_sidebar_section(self):
        result = parse_canonical_extraction(json.dumps(example_model()))
        self.assertNotIn("_relationships_invalid", result)
        sections = render_live_sidebar(result)
        self.assertEqual(len(sections), 5)
        self.assertIn("$D$", sections[0])
        self.assertIn("Expected value", sections[1])
        self.assertIn("True error definition", sections[2])
        self.assertIn("True error → True error definition", sections[3])

    def test_invalid_reference_drops_only_relationships(self):
        sample = example_model()
        sample["relationships"][-1]["target_id"] = "not_a_real_formula"
        result = parse_canonical_extraction(json.dumps(sample))
        self.assertTrue(result["_relationships_invalid"])
        self.assertEqual(result["relationships"], [])
        sections = render_live_sidebar(result)
        self.assertIn("True error definition", sections[2])
        self.assertIn("could not be validated", sections[3])

    def test_missing_latex_is_not_silently_accepted(self):
        sample = example_model()
        sample["formulas"][0].pop("latex")
        with self.assertRaises(ValidationError):
            parse_canonical_extraction(json.dumps(sample))

    def test_unknown_focus_is_not_silently_accepted(self):
        sample = example_model()
        sample["focus_id"] = "unknown"
        with self.assertRaises(ValidationError):
            parse_canonical_extraction(json.dumps(sample))

    def test_empty_links_are_a_valid_structure(self):
        sample = example_model()
        sample["relationships"] = []
        result = parse_canonical_extraction(json.dumps(sample))
        self.assertNotIn("_relationships_invalid", result)
        self.assertIn("No essential conceptual relationships", render_live_sidebar(result)[3])

    def test_malformed_json_raises(self):
        with self.assertRaises(ValueError):
            parse_canonical_extraction("{broken json")

    def test_invalid_relation_type_keeps_valid_sections(self):
        sample = example_model()
        sample["relationships"][0]["type"] = "vaguely_related"
        result = parse_canonical_extraction(json.dumps(sample))
        self.assertTrue(result["_relationships_invalid"])
        self.assertIn("Probability distribution", render_live_sidebar(result)[1])


if __name__ == "__main__":
    unittest.main()
