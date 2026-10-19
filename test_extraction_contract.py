"""Offline contract regressions; no model clients or database initialization."""

import json
import unittest

from pydantic import ValidationError

from phase2_canonical import MentalModelV2
from phase2_live_adapter import parse_canonical_extraction
from test_phase2_canonical import example_model


def reported_q02_failure_cases():
    """Reproduce reported symptoms, not the unavailable verbatim Q02 response.

    The complete formula/raw JSON was not provided. This deliberately malformed
    fragment uses the reported tilde/sim/mathcal/ell tokens; it is not a claimed
    transcription or a reconstruction of character position 749.
    """
    data = example_model()
    data["formulas"][0]["latex"] = r"\tilde{E} ... sim mathcal ell"
    data.pop("notations")
    omitted = json.dumps(data)
    literal_tab = omitted.replace(r"\\tilde", "\t" + "ilde")
    data["notations"] = []
    underescaped = json.dumps(data).replace(r"\\tilde", r"\tilde")
    return (
        ("literal_tab_and_omitted_notations", literal_tab, json.JSONDecodeError),
        ("escaped_json_tab_in_latex", underescaped, ValidationError),
        ("omitted_notations", omitted, ValidationError),
    )


class ExtractionContractTests(unittest.TestCase):
    def test_schema_requires_notations_but_allows_empty_list(self):
        schema = MentalModelV2.model_json_schema()
        self.assertIn("notations", schema["required"])
        self.assertNotIn("minItems", schema["properties"]["notations"])
        data = example_model()
        data["notations"] = []
        self.assertEqual(parse_canonical_extraction(json.dumps(data))["notations"], [])
        data.pop("notations")
        with self.assertRaises(ValidationError) as caught:
            parse_canonical_extraction(json.dumps(data))
        self.assertIn(("notations",), [error["loc"] for error in caught.exception.errors()])

    def test_relationship_fallback_cannot_hide_missing_notations(self):
        data = example_model()
        data.pop("notations")
        data["relationships"][0]["target_id"] = "unknown"
        with self.assertRaises(ValidationError):
            parse_canonical_extraction(json.dumps(data))

    def test_control_characters_are_rejected_before_whitespace_stripping(self):
        for codepoint in (*range(0x20), *range(0x7F, 0xA0)):
            for template in ("{}x=1", "x={}1", "x=1{}"):
                with self.subTest(codepoint=codepoint, position=template):
                    data = example_model()
                    data["formulas"][0]["latex"] = template.format(chr(codepoint))
                    with self.assertRaises(ValidationError) as caught:
                        parse_canonical_extraction(json.dumps(data))
                    error, = [e for e in caught.exception.errors()
                              if e["loc"] == ("formulas", 0, "latex")]
                    self.assertIn(f"U+{codepoint:04X}", error["msg"])

    def test_reported_q02_failure_patterns_are_rejected(self):
        for name, raw, error in reported_q02_failure_cases():
            with self.subTest(case=name):
                with self.assertRaises(error) as caught:
                    parse_canonical_extraction(raw)
                if error is json.JSONDecodeError:
                    self.assertEqual(raw[caught.exception.pos], "\t")
                elif name == "escaped_json_tab_in_latex":
                    self.assertEqual(
                        json.loads(raw)["formulas"][0]["latex"],
                        "\t" + "ilde{E} ... sim mathcal ell",
                    )
                    self.assertIn("U+0009", str(caught.exception))

    def test_correctly_escaped_latex_survives_without_rewriting(self):
        data = example_model()
        latex = r"\tilde{E}=\mathbb{E}_{(x,y)\sim\mathcal{D}}[\ell(h(x),y)]"
        data["formulas"][0]["latex"] = latex
        self.assertEqual(
            parse_canonical_extraction(json.dumps(data))["formulas"][0]["latex"], latex
        )


if __name__ == "__main__":
    unittest.main()
