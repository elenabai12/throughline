"""Offline tests for ThroughLine's single-source sidebar renderer."""

import unittest

from pydantic import ValidationError
from phase2_canonical_render import render_canonical_sidebar
from test_phase2_canonical import example_model


class CanonicalSidebarRenderTests(unittest.TestCase):
    def setUp(self):
        self.model = example_model()

    def test_returns_four_markdown_sections(self):
        sections = render_canonical_sidebar(self.model)
        self.assertEqual(len(sections), 4)
        self.assertIn("$D$", sections[0])
        self.assertIn("Loss function", sections[1])
        self.assertIn("True error definition", sections[2])
        self.assertIn("Probability distribution → Expected value", sections[3])

    def test_formula_latex_appears_once_across_all_sections(self):
        sections = render_canonical_sidebar(self.model)
        latex = self.model["formulas"][0]["latex"]
        self.assertEqual("\n".join(sections).count(latex), 1)
        self.assertNotIn(latex, sections[3])

    def test_focus_concept_not_mislabeled_as_prerequisite(self):
        sections = render_canonical_sidebar(self.model)
        self.assertNotIn("**True error**", sections[1])
        self.assertIn("**Expected value**", sections[1])

    def test_empty_optional_sections_have_meaningful_placeholders(self):
        self.model["notations"] = []
        self.model["formulas"] = []
        self.model["relationships"] = []
        self.model["concepts"] = [c for c in self.model["concepts"] if c["role"] == "focus"]
        sections = render_canonical_sidebar(self.model)
        self.assertIn("No notations", sections[0])
        self.assertIn("No prerequisite", sections[1])
        self.assertIn("No key formulas", sections[2])
        self.assertIn("No essential conceptual relationships", sections[3])

    def test_missing_relationship_target_is_rejected(self):
        self.model["relationships"][-1]["target_id"] = "missing_formula"
        with self.assertRaises(ValidationError):
            render_canonical_sidebar(self.model)

    def test_formula_wrappers_are_not_nested(self):
        self.model["formulas"][0]["latex"] = r"$$L_D(h)=\mathbb{E}_D[\ell]$$"
        sections = render_canonical_sidebar(self.model)
        self.assertEqual(sections[2].count("$$"), 2)
        self.assertIn("$$\nL_D(h)", sections[2])


if __name__ == "__main__":
    unittest.main()
