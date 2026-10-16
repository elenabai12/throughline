import unittest

from phase2_render import render_logic_flow
from test_phase2_schema import sample


class LogicFlowRenderTests(unittest.TestCase):
    def test_renders_prerequisite_chain_with_rationales(self):
        result = render_logic_flow(sample())
        self.assertIn("**Probability distribution → Expected value**", result)
        self.assertIn("**Expected value → True error**", result)
        self.assertIn("*Prerequisite for*", result)
        self.assertIn("The distribution provides the probabilities", result)

    def test_renders_concept_to_formula(self):
        result = render_logic_flow(sample())
        self.assertIn("**True error → True error formula**", result)
        self.assertIn("*Defined by*", result)

    def test_does_not_invent_relationships_when_none_exist(self):
        data = sample()
        data["nodes"] = [data["nodes"][2]]
        data["relationships"] = []
        result = render_logic_flow(data)
        self.assertIn("No essential conceptual relationships", result)
        self.assertNotIn("→", result)

    def test_rejects_unknown_endpoints(self):
        data = sample()
        data["relationships"][0]["source_id"] = "missing"
        with self.assertRaises(ValueError):
            render_logic_flow(data)


if __name__ == "__main__":
    unittest.main()
