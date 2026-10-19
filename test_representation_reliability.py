"""Offline fixtures for notation, LaTeX preservation, labels, and local evidence."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from pydantic import ValidationError

import extraction_diagnostics
from extraction_diagnostics import parse_with_diagnostics
from phase2_canonical_render import render_canonical_sidebar
from phase2_live_adapter import parse_canonical_extraction, render_live_sidebar
from test_phase2_canonical import example_model


# String-preservation fixture, not an assertion of equivalence between expressions.
LATEX = (
    r"L_S(h)=\frac{1}{m}\sum_{i=1}^{m}\ell\left(h(x_i),y_i\right)"
    r",\quad \mathbb{E}[\sqrt{X}]"
)


def extraction_fixture():
    data = example_model()
    data["formulas"][0]["latex"] = LATEX
    return data


class RepresentationReliabilityTests(unittest.TestCase):
    def test_omitted_empty_and_populated_notations(self):
        for state in ("omitted", "empty", "populated"):
            with self.subTest(state=state):
                data = extraction_fixture()
                if state == "omitted":
                    data.pop("notations")
                    with self.assertRaises(ValidationError):
                        parse_canonical_extraction(json.dumps(data))
                    continue
                elif state == "empty":
                    data["notations"] = []
                parsed = parse_canonical_extraction(json.dumps(data))
                notation = render_live_sidebar(parsed)[0]
                if state == "populated":
                    self.assertEqual(notation, "- $D$ — Data distribution")
                else:
                    self.assertEqual(notation, "*No notations extracted.*")

    def test_same_name_concept_formula_labels_are_distinct_without_mutation(self):
        data = extraction_fixture()
        data["formulas"][0]["name"] = "True error"
        original = deepcopy(data)
        sections = render_canonical_sidebar(data)
        self.assertIn("True error (concept) → True error (formula)", sections[3])
        self.assertIn("Probability distribution → Expected value", sections[3])
        self.assertIn("**True error**", sections[2])
        self.assertNotIn("(formula)", sections[2])
        self.assertEqual("\n".join(sections).count(LATEX), 1)
        self.assertEqual(data, original)

    def test_latex_survives_json_parsing_and_markdown_unchanged(self):
        raw = json.dumps(extraction_fixture())
        parsed = parse_canonical_extraction(raw)
        self.assertEqual(parsed["formulas"][0]["latex"], LATEX)
        markdown = render_live_sidebar(parsed)[2]
        self.assertIn(f"$$\n{LATEX}\n$$", markdown)
        for command in ("mathbb", "sum", "ell", "sqrt", "frac", "right"):
            self.assertIn("\\" + command, markdown)


class ExtractionDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / ".throughline_diagnostics"
        directory_patch = patch.object(extraction_diagnostics, "DIAGNOSTICS_DIR", self.directory)
        directory_patch.start()
        self.addCleanup(directory_patch.stop)
        setting = patch.dict(os.environ, {"THROUGHLINE_EXTRACTION_DIAGNOSTICS": "1"})
        setting.start()
        self.addCleanup(setting.stop)

    def capture(self, raw):
        return parse_with_diagnostics(raw, parse_canonical_extraction, render_live_sidebar)

    def records(self):
        return [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(self.directory.glob("*.json"))]

    def test_disabled_by_default_and_requires_explicit_one(self):
        for setting in (None, "0", "true"):
            with self.subTest(setting=setting):
                with patch.dict(os.environ):
                    os.environ.pop("THROUGHLINE_EXTRACTION_DIAGNOSTICS", None)
                    if setting is not None:
                        os.environ["THROUGHLINE_EXTRACTION_DIAGNOSTICS"] = setting
                    parser = Mock(return_value={"result": "unchanged"})
                    renderer = Mock()
                    result = parse_with_diagnostics("raw", parser, renderer)
                    self.assertIs(result, parser.return_value)
                    parser.assert_called_once_with("raw")
                    renderer.assert_not_called()
                    self.assertFalse(self.directory.exists())

    def test_records_raw_parsed_and_formula_markdown_without_shared_logs_or_secrets(self):
        raw = json.dumps(extraction_fixture())
        output = StringIO()
        with patch.dict(os.environ, {"NEBIUS_API_KEY": "secret-not-to-be-recorded"}), \
             redirect_stdout(output), redirect_stderr(output):
            parsed = self.capture(raw)
        self.assertEqual(output.getvalue(), "")
        record, = self.records()
        self.assertEqual(record["raw_response"], raw)
        self.assertEqual(record["raw_response_repr"], repr(raw))
        self.assertEqual(record["parsed_notations"], parsed["notations"])
        self.assertEqual(record["parsed_latex"][0]["latex"], LATEX)
        self.assertEqual(record["parsed_latex"][0]["latex_repr"], repr(LATEX))
        self.assertEqual(record["formula_markdown"], render_live_sidebar(parsed)[2])
        self.assertEqual(record["formula_markdown_repr"], repr(record["formula_markdown"]))
        self.assertEqual(record["stage"], "rendered")
        self.assertNotIn("secret-not-to-be-recorded", json.dumps(record))
        self.assertNotIn("NEBIUS_API_KEY", json.dumps(record))
        if os.name == "posix":
            self.assertEqual(self.directory.stat().st_mode & 0o777, 0o700)
            self.assertEqual(next(self.directory.glob("*.json")).stat().st_mode & 0o777, 0o600)

    def test_invalid_or_underescaped_json_is_recorded_and_still_rejected(self):
        raw = json.dumps(extraction_fixture())
        cases = ["{broken json"] + [
            raw.replace("\\\\" + command, "\\" + command)
            for command in ("mathbb", "sum", "ell", "sqrt")
        ]
        for invalid in cases:
            with self.subTest(raw=invalid):
                with self.assertRaises(json.JSONDecodeError):
                    self.capture(invalid)
        records = self.records()
        self.assertEqual({r["raw_response"] for r in records}, set(cases))
        for record in records:
            self.assertEqual(record["stage"], "parse_failed")
            self.assertEqual(record["error_type"], "JSONDecodeError")
            self.assertIn("json_error_location", record)
            self.assertNotIn("parsed_latex", record)
            self.assertNotIn("formula_markdown", record)

    def test_legal_json_control_escapes_are_recorded_and_rejected_without_repair(self):
        raw = json.dumps(extraction_fixture())
        for command in ("frac", "right"):
            with self.subTest(command=command):
                underescaped = raw.replace("\\\\" + command, "\\" + command)
                with self.assertRaises(ValidationError):
                    self.capture(underescaped)
                matching = [r for r in self.records() if r["raw_response"] == underescaped]
                record, = matching
                self.assertEqual(record["stage"], "parse_failed")
                self.assertEqual(record["error_type"], "ValidationError")
                self.assertEqual(record["raw_response_repr"], repr(underescaped))
                self.assertNotIn("formula_markdown", record)

    def test_recording_failure_does_not_change_result_or_parse_exception(self):
        raw = json.dumps(extraction_fixture())
        with patch.object(Path, "mkdir", side_effect=PermissionError("blocked")):
            self.assertEqual(self.capture(raw), parse_canonical_extraction(raw))
            with self.assertRaises(json.JSONDecodeError):
                self.capture("{broken")

    def test_diagnostic_render_failure_does_not_change_parser_result(self):
        raw = json.dumps(extraction_fixture())
        result = parse_with_diagnostics(
            raw, parse_canonical_extraction, Mock(side_effect=RuntimeError("render failed"))
        )
        self.assertEqual(result, parse_canonical_extraction(raw))
        record, = self.records()
        self.assertEqual(record["stage"], "diagnostic_render_failed")

    def test_repeated_extractions_do_not_overwrite_evidence(self):
        raw = json.dumps(extraction_fixture())
        self.capture(raw)
        self.capture(raw)
        self.assertEqual(len(self.records()), 2)


if __name__ == "__main__":
    unittest.main()
