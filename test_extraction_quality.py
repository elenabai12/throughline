"""Offline instruction-contract and warning tests, not claims about model quality."""

import ast
from copy import deepcopy
import json
from pathlib import Path
import unittest

from pydantic import ValidationError

from mental_model_validation import check_formula_source, validate_mental_model
from phase2_live_adapter import parse_canonical_extraction, render_live_sidebar
from test_phase2_canonical import example_model


class ExtractionInstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("app_canonical.py")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "extract_current_mental_model")
        messages = next(node for node in function.body if isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == "messages"
                                for t in node.targets))
        namespace = {"question": "What is L_D(h)?", "answer": "It is expected loss."}
        exec(compile(ast.Module(body=[messages], type_ignores=[]), str(path), "exec"), namespace)
        cls.messages = namespace["messages"]
        cls.prompt = cls.messages[0]["content"]

    def test_notation_instructions_cover_both_sources_with_optional_empty_list(self):
        notation = self.prompt.split("NOTATIONS (maximum 4):", 1)[1].split("RELATIONSHIPS:", 1)[0]
        for instruction in (
            "BOTH the student's question and\n  the tutor's explanation",
            "Prioritize symbols needed to understand the focus concept and formulas",
            "at most four notations", "do not invent symbols",
            "Return notations: [] when no meaningful mathematical symbols are involved",
        ):
            self.assertIn(instruction, notation)
        self.assertIn("What is L_D(h)?", self.messages[1]["content"])
        self.assertIn("It is expected loss.", self.messages[1]["content"])

    def test_formula_instructions_require_source_and_keep_distribution_cases_separate(self):
        formula = self.prompt.split("FORMULAS (maximum 2):", 1)[1].split("NOTATIONS", 1)[0]
        for instruction in (
            "actual LaTeX source", "Unicode mathematical alphanumeric symbols",
            "subscripts/superscripts", "zero-width characters", "escape each LaTeX backslash",
            "sums for discrete probability masses", "integrals for continuous",
            "Prefer expectation notation when the distribution type is",
            'prose such as "(or ...)" in interpretation, not inside latex',
        ):
            self.assertIn(instruction, formula)

    def test_json_formula_example_decodes_to_correct_zero_one_risk(self):
        line, = [line.strip() for line in self.prompt.splitlines()
                 if line.strip().startswith('{"latex":')]
        example = json.loads(line)
        self.assertEqual(
            example["latex"],
            r"L_D(h)=\mathbb{E}_{(x,y)\sim D}[\mathbf{1}[h(x)\ne y]]",
        )
        self.assertEqual(check_formula_source(example["latex"]), [])
        self.assertIn("not a formula to copy into every answer", self.prompt)


class FormulaSourceWarningTests(unittest.TestCase):
    def test_suspicious_unicode_warns_without_changing_or_rejecting_content(self):
        for character in ("𝔼", "ℓ", "∼", "ₓ", "ⁿ", "²", "³", "¹", "\u200b", "\ufeff"):
            with self.subTest(character=repr(character)):
                data = example_model()
                latex = "R(h)=" + character
                data["formulas"][0]["latex"] = latex
                original = deepcopy(data)
                parsed = parse_canonical_extraction(json.dumps(data))
                warnings = validate_mental_model(parsed)
                codepoint = f"U+{ord(character):04X}"
                self.assertTrue(any("formulas[1]" in w and codepoint in w for w in warnings))
                self.assertEqual(parsed["formulas"][0]["latex"], latex)
                self.assertIn(latex, render_live_sidebar(parsed)[2])
                self.assertEqual(data, original)

    def test_warnings_name_the_issue_without_echoing_formula_content(self):
        warnings = check_formula_source("private-formula=𝔼\u200b")
        self.assertTrue(any("invisible Unicode format characters" in w for w in warnings))
        self.assertTrue(any("Unicode mathematical typography" in w for w in warnings))
        self.assertTrue(all("no repair applied" in w for w in warnings))
        self.assertNotIn("private-formula", " ".join(warnings))

    def test_valid_latex_and_ordinary_unicode_text_do_not_trigger_source_warnings(self):
        for latex in (r"L_D(h)=\mathbb{E}_{(x,y)\sim D}[\ell(h(x),y)]",
                      r"a_{i}^{2}=\sum_{j=1}^{m}\frac{\sqrt{j}}{m}",
                      r"x=\text{café}"):
            with self.subTest(latex=latex):
                self.assertEqual(check_formula_source(latex), [])

    def test_empty_notations_are_allowed_but_omission_is_rejected(self):
        for omit in (False, True):
            with self.subTest(omit=omit):
                data = example_model()
                if omit:
                    data.pop("notations")
                else:
                    data["notations"] = []
                if omit:
                    with self.assertRaises(ValidationError):
                        parse_canonical_extraction(json.dumps(data))
                else:
                    parsed = parse_canonical_extraction(json.dumps(data))
                    self.assertEqual(parsed["notations"], [])
                    self.assertEqual(render_live_sidebar(parsed)[0], "*No notations extracted.*")


if __name__ == "__main__":
    unittest.main()
