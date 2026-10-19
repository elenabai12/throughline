"""Offline integration tests of the complete canonical response generator.

Load production functions as the existing app-wiring test does, avoiding
Gradio, credential loading, and SQLite initialization. Only the tutor runner
and provider clients are mocked; extraction, parsing, validation, and rendering
execute their real code. No model server or API key is needed.
"""

import ast
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import time
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch, sentinel

from mental_model_validation import validate_mental_model
from phase2_canonical import MentalModelV2
from phase2_live_adapter import parse_canonical_extraction, render_live_sidebar
from extraction_diagnostics import parse_with_diagnostics
from test_phase2_canonical import example_model
from test_extraction_contract import reported_q02_failure_cases


class CanonicalRespondTests(unittest.TestCase):
    question = "What is true error?"
    answer = "True error is expected loss on the underlying data distribution."
    loading = (
        "*Extracting notations...*",
        "*Identifying relevant concepts...*",
        "*Finding relevant formulas...*",
        "*Building conceptual relationships...*",
    )
    errors = (
        "*Unable to extract notations.*",
        "*Unable to extract concepts.*",
        "*Unable to extract formulas.*",
        "*Unable to extract conceptual relationships.*",
    )

    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("app_canonical.py")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {"respond", "extract_current_mental_model", "render_sidebar"}
        functions = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
        if {node.name for node in functions} != names:
            raise AssertionError("Expected canonical application functions are missing")
        cls.app_code = compile(
            ast.Module(body=functions, type_ignores=[]), str(path), "exec"
        )

    def setUp(self):
        diagnostic_setting = patch.dict(
            "os.environ", {"THROUGHLINE_EXTRACTION_DIAGNOSTICS": "0"}
        )
        diagnostic_setting.start()
        self.addCleanup(diagnostic_setting.stop)
        # Keep timing/validation logs out of the test runner's results.
        output = redirect_stdout(StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)
        self.history = [
            {"role": "user", "content": "What is a loss function?"},
            {"role": "assistant", "content": "It measures prediction error."},
        ]
        self.expected_history = self.history + [
            {"role": "user", "content": self.question},
            {"role": "assistant", "content": self.answer},
        ]

    def make_app(self, provider, raw_content=None, extraction_error=None):
        if raw_content is None:
            raw_content = json.dumps(example_model())
        tutor_call = Mock(return_value=SimpleNamespace(final_output=self.answer))
        if provider == "nebius":
            response = SimpleNamespace(
                choices=[SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=raw_content),
                )],
                usage=None,
            )
        else:
            response = SimpleNamespace(message=SimpleNamespace(content=raw_content))
        extraction_call = Mock(return_value=response, side_effect=extraction_error)
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=extraction_call))
        )
        namespace = {
            "Runner": SimpleNamespace(run_sync=tutor_call),
            "tutor": sentinel.tutor,
            "session": sentinel.session,
            "time": time,
            "MentalModelV2": MentalModelV2,
            "parse_canonical_extraction": parse_canonical_extraction,
            "parse_with_diagnostics": parse_with_diagnostics,
            "render_live_sidebar": render_live_sidebar,
            "validate_mental_model": validate_mental_model,
            "EXTRACTOR_PROVIDER": provider,
            "OpenAI": Mock(return_value=client),
            "ollama_chat": extraction_call if provider == "ollama" else Mock(),
            "os": SimpleNamespace(environ={"NEBIUS_API_KEY": "fake-offline-key"}),
        }
        exec(self.app_code, namespace)
        return SimpleNamespace(
            respond=namespace["respond"], tutor_call=tutor_call,
            extraction_call=extraction_call,
            unused_client=(namespace["OpenAI"] if provider == "ollama"
                           else namespace["ollama_chat"]),
        )

    def first_update(self, app):
        generator = app.respond(self.question, self.history)
        self.addCleanup(generator.close)
        first = next(generator)
        self.assertEqual(first, ("", self.expected_history, *self.loading))
        app.tutor_call.assert_called_once_with(
            sentinel.tutor, self.question, session=sentinel.session
        )
        # Extraction must wait until the tutor answer has been yielded.
        app.extraction_call.assert_not_called()
        self.assertEqual(len(self.history), 2)
        return generator

    def final_update(self, app, generator):
        final = next(generator)
        self.assertEqual(len(final), 6)
        self.assertEqual(final[:2], ("", self.expected_history))
        with self.assertRaises(StopIteration):
            next(generator)
        app.tutor_call.assert_called_once()
        app.extraction_call.assert_called_once()
        app.unused_client.assert_not_called()
        messages = app.extraction_call.call_args.kwargs["messages"]
        self.assertIn(self.question, messages[-1]["content"])
        self.assertIn(self.answer, messages[-1]["content"])
        return final

    def assert_valid_content(self, final):
        self.assertEqual(final[2], "- $D$ — Data distribution")
        for name in ("Probability distribution", "Expected value", "Loss function"):
            self.assertIn(f"**{name}**", final[3])
        self.assertIn("Averages quantities using their probabilities.", final[3])
        self.assertNotIn("**True error**", final[3])
        self.assertIn("**True error definition**", final[4])
        self.assertIn(example_model()["formulas"][0]["latex"], final[4])
        self.assertIn("Expected per-example loss.", final[4])

    def test_first_update_shows_answer_before_extraction(self):
        for provider in ("ollama", "nebius"):
            with self.subTest(provider=provider):
                app = self.make_app(provider)
                self.first_update(app)

    def test_final_update_renders_canonical_sidebar(self):
        for provider in ("ollama", "nebius"):
            with self.subTest(provider=provider):
                app = self.make_app(provider)
                final = self.final_update(app, self.first_update(app))
                self.assert_valid_content(final)
                self.assertIn("Probability distribution → Expected value", final[5])
                self.assertIn("True error → True error definition", final[5])
                self.assertIn("*Defined by*", final[5])
                self.assertIn("This equation defines the expected loss.", final[5])
                latex = example_model()["formulas"][0]["latex"]
                self.assertEqual("\n".join(final[2:]).count(latex), 1)

    def test_enabled_diagnostics_match_the_actual_formula_sidebar(self):
        for provider in ("ollama", "nebius"):
            with self.subTest(provider=provider), tempfile.TemporaryDirectory() as directory:
                evidence = Path(directory) / "evidence"
                with patch("extraction_diagnostics.DIAGNOSTICS_DIR", evidence), \
                     patch.dict("os.environ", {"THROUGHLINE_EXTRACTION_DIAGNOSTICS": "1"}):
                    app = self.make_app(provider)
                    final = self.final_update(app, self.first_update(app))
                record_path, = evidence.glob("*.json")
                record = json.loads(record_path.read_text(encoding="utf-8"))
                self.assertEqual(json.loads(record["raw_response"]), example_model())
                self.assertEqual(record["parsed_notations"], example_model()["notations"])
                self.assertEqual(record["formula_markdown"], final[4])

    def test_reported_q02_failures_preserve_answer_and_diagnostic_evidence(self):
        for provider in ("ollama", "nebius"):
            for name, raw, error in reported_q02_failure_cases():
                with self.subTest(provider=provider, case=name), \
                     tempfile.TemporaryDirectory() as directory:
                    evidence = Path(directory) / "evidence"
                    with patch("extraction_diagnostics.DIAGNOSTICS_DIR", evidence), \
                         patch.dict("os.environ", {"THROUGHLINE_EXTRACTION_DIAGNOSTICS": "1"}):
                        app = self.make_app(provider, raw)
                        final = self.final_update(app, self.first_update(app))
                    self.assertEqual(final[2:], self.errors)
                    record_path, = evidence.glob("*.json")
                    record = json.loads(record_path.read_text(encoding="utf-8"))
                    self.assertEqual(record["raw_response"], raw)
                    self.assertEqual(record["raw_response_repr"], repr(raw))
                    self.assertEqual(record["stage"], "parse_failed")
                    self.assertEqual(record["error_type"], error.__name__)
                    self.assertNotIn("formula_markdown", record)
                    if name == "escaped_json_tab_in_latex":
                        self.assertTrue(any(
                            e["loc"] == ["formulas", 0, "latex"] and "U+0009" in e["msg"]
                            for e in record["validation_errors"]
                        ))
                    if name == "omitted_notations":
                        self.assertTrue(any(
                            e["loc"] == ["notations"] and e["type"] == "missing"
                            for e in record["validation_errors"]
                        ))

    def test_invalid_relationships_preserve_answer_and_valid_sections(self):
        for provider in ("ollama", "nebius"):
            for defect in ("unknown_target", "invalid_type"):
                with self.subTest(provider=provider, defect=defect):
                    data = example_model()
                    if defect == "unknown_target":
                        data["relationships"][-1]["target_id"] = "missing_formula"
                    else:
                        data["relationships"][0]["type"] = "vaguely_related"
                    app = self.make_app(provider, json.dumps(data))
                    final = self.final_update(app, self.first_update(app))
                    self.assert_valid_content(final)
                    self.assertEqual(
                        final[5], "*Conceptual relationships could not be validated.*"
                    )

    def test_extraction_failure_preserves_answer_and_shows_errors(self):
        invalid_model = example_model()
        invalid_model["formulas"][0].pop("latex")
        cases = (
            ("malformed_json", "{broken json", None),
            ("invalid_formula", json.dumps(invalid_model), None),
            ("provider_error", None, RuntimeError("Offline simulated failure")),
        )
        for provider in ("ollama", "nebius"):
            for name, raw_content, error in cases:
                with self.subTest(provider=provider, failure=name):
                    app = self.make_app(provider, raw_content, error)
                    final = self.final_update(app, self.first_update(app))
                    self.assertEqual(final[2:], self.errors)

    def test_empty_question_calls_neither_tutor_nor_extractor(self):
        for provider in ("ollama", "nebius"):
            for question in ("", " \n\t"):
                for history in (None, self.history):
                    with self.subTest(provider=provider, question=question, history=history):
                        app = self.make_app(provider)
                        updates = list(app.respond(question, history))
                        self.assertEqual(updates, [("", history or [],
                            "*Ask a question to see relevant notations.*",
                            "*Relevant concepts will appear here.*",
                            "*Related formulas will appear here.*",
                            "*Conceptual relationships will appear here.*",
                        )])
                        app.tutor_call.assert_not_called()
                        app.extraction_call.assert_not_called()
                        app.unused_client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
