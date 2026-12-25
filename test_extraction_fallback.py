
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import app


class TestExtractionFallback(unittest.TestCase):

    def test_invalid_flow_preserves_other_sections(self):
        # Simulate a model response with valid concepts
        # and formulas, but an invalid relationship node.
        data = {
            "notations": [
                {"symbol": "D", "meaning": "Data distribution"}
            ],
            "concepts": [
                {
                    "name": "Expectation",
                    "connection": "Averages losses over a distribution"
                }
            ],
            "formulas": [
                {
                    "name": "True Error",
                    "latex": "R(h)=\\mathbb{E}_D[\\ell]",
                    "interpretation": "Expected loss"
                }
            ],
            "logic_flow": {
                "focus_id": "true_error",
                "nodes": [
                    {
                        "id": "true_error",
                        "label": "True Error",
                        "kind": "concept",
                        "role": "focus",
                        "description": "Expected loss"
                    },
                    {
                        "id": "formula_node",
                        "label": "Formula",
                        "kind": "formula",
                        "role": "supporting",
                        "description": "Missing its LaTeX field"
                    }
                ],
                "relationships": [
                    {
                        "source_id": "true_error",
                        "target_id": "formula_node",
                        "type": "defined_by",
                        "rationale": "Defines true error"
                    }
                ]
            }
        }

        fake_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content=json.dumps(data)
                    )
                )
            ],
            usage=None
        )

        # Mock Nebius so no real API request occurs.
        with patch.dict(os.environ, {"NEBIUS_API_KEY": "fake-offline-key"}), \
                patch.object(app, "EXTRACTOR_PROVIDER", "nebius"):
            with patch.object(app, "OpenAI") as mock_client:
                mock_client.return_value.chat.completions.create.return_value = fake_response

                result = app.extract_current_mental_model(
                    "What is true error?",
                    "True error is expected loss."
                )

        self.assertTrue(result["_logic_flow_invalid"])
        self.assertIsNone(result["logic_flow"])
        self.assertEqual(result["notations"][0]["symbol"], "D")
        self.assertEqual(result["concepts"][0]["name"], "Expectation")
        self.assertEqual(result["formulas"][0]["name"], "True Error")
        self.assertIn(
            "could not be validated",
            app.render_sidebar(result)[3]
        )


if __name__ == "__main__":
    unittest.main()
