"""Offline smoke test of app_canonical.py's extraction and sidebar wiring.

It isolates the two functions without starting Gradio or importing SDKs.
No network requests, keys, or user data are needed.
"""

import ast
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from phase2_canonical import MentalModelV2
from phase2_live_adapter import parse_canonical_extraction, render_live_sidebar
from extraction_diagnostics import parse_with_diagnostics
from test_phase2_canonical import example_model


class AppWiringTests(unittest.TestCase):
    def test_session_id_defaults_or_uses_environment_override(self):
        path = Path(__file__).with_name("app_canonical.py")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assignments = [
            node for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "session"
                    for target in node.targets)
        ]
        self.assertEqual(len(assignments), 1)
        code = compile(ast.Module(body=assignments, type_ignores=[]), str(path), "exec")
        for environment, expected in (
            ({}, "canonical_trial_session"),
            ({"THROUGHLINE_SESSION_ID": "pilot-q02-unique"}, "pilot-q02-unique"),
        ):
            with self.subTest(environment=environment):
                session_factory = Mock()
                namespace = {
                    "os": os,
                    "BASE_DIR": path.parent,
                    "SQLiteSession": session_factory,
                }
                with patch.dict(os.environ, environment, clear=True):
                    exec(code, namespace)
                session_factory.assert_called_once_with(
                    expected, str(path.parent / "tutor_history.db")
                )
                self.assertIs(namespace["session"], session_factory.return_value)

    def test_nebius_schema_and_sidebar_are_canonical(self):
        tree = ast.parse(Path(__file__).with_name("app_canonical.py").read_text(encoding="utf-8"))
        functions = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name in ("extract_current_mental_model", "render_sidebar")
        ]
        self.assertEqual(len(functions), 2)
        requests = []

        class FakeCompletions:
            def create(self, **kwargs):
                requests.append(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content=json.dumps(example_model())),
                    )],
                    usage=None,
                )

        class FakeOpenAI:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=FakeCompletions())

        namespace = {
            "MentalModelV2": MentalModelV2,
            "parse_canonical_extraction": parse_canonical_extraction,
            "parse_with_diagnostics": parse_with_diagnostics,
            "render_live_sidebar": render_live_sidebar,
            "EXTRACTOR_PROVIDER": "nebius",
            "OpenAI": FakeOpenAI,
            "os": SimpleNamespace(environ={"NEBIUS_API_KEY": "fake-offline-test-key"}),
        }
        exec(compile(ast.Module(body=functions, type_ignores=[]), "app_canonical.py", "exec"), namespace)
        with patch.dict(os.environ, {"THROUGHLINE_EXTRACTION_DIAGNOSTICS": "0"}):
            extracted = namespace["extract_current_mental_model"]("What is true error?", "Expected loss.")
        sidebar = namespace["render_sidebar"](extracted)
        self.assertEqual(len(sidebar), 4)
        self.assertIn("True error definition", sidebar[2])
        self.assertIn("True error → True error definition", sidebar[3])
        self.assertEqual(len(requests), 1)
        self.assertEqual(
            requests[0]["response_format"]["json_schema"]["schema"],
            MentalModelV2.model_json_schema(),
        )


if __name__ == "__main__":
    unittest.main()
