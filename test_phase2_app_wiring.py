"""Offline smoke test of app_canonical.py's extraction and sidebar wiring.

It isolates the two functions without starting Gradio or importing SDKs.
No network requests, keys, or user data are needed.
"""

import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from phase2_canonical import MentalModelV2
from phase2_live_adapter import parse_canonical_extraction, render_live_sidebar
from test_phase2_canonical import example_model


class AppWiringTests(unittest.TestCase):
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
            "render_live_sidebar": render_live_sidebar,
            "EXTRACTOR_PROVIDER": "nebius",
            "OpenAI": FakeOpenAI,
            "os": SimpleNamespace(environ={"NEBIUS_API_KEY": "fake-offline-test-key"}),
        }
        exec(compile(ast.Module(body=functions, type_ignores=[]), "app_canonical.py", "exec"), namespace)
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
