"""Offline tests for the dependency-graph renderer (no Gradio or models)."""

import re
import unittest

from phase2_canonical import MentalModelV2
from phase2_graph import (
    GraphNode, assign_layers, build_graph, dependency_pair, order_columns,
    render_dependency_graph,
)


def model(relationships, extra_concepts=()):
    concepts = [
        {"id": "focus", "name": "Focus", "role": "focus", "explanation": "The question."},
        {"id": "base", "name": "Base", "role": "prerequisite", "explanation": "Needed first."},
        {"id": "mid", "name": "Middle", "role": "prerequisite", "explanation": "In between."},
        *extra_concepts,
    ]
    return {
        "focus_id": "focus",
        "concepts": concepts,
        "formulas": [{"id": "f", "name": "Formula", "latex": "x", "interpretation": "A formula."}],
        "relationships": relationships,
    }


def rel(a, b, kind="prerequisite_for", why="Because."):
    return {"source_id": a, "target_id": b, "type": kind, "rationale": why}


def layers(data):
    nodes, edges = build_graph(MentalModelV2.model_validate(data))
    assign_layers(nodes, edges)
    return {n.id: n.layer for n in nodes}


class LayoutTests(unittest.TestCase):
    def test_chain_flows_left_to_right(self):
        found = layers(model([rel("base", "mid"), rel("mid", "focus")]))
        self.assertEqual((found["base"], found["mid"], found["focus"]), (0, 1, 2))

    def test_defining_formula_sits_before_its_concept(self):
        found = layers(model([rel("focus", "f", "defined_by")]))
        self.assertLess(found["f"], found["focus"])

    def test_estimates_and_special_case_point_to_the_dependent_item(self):
        self.assertEqual(dependency_pair("estimates", "emp", "true"), ("true", "emp"))
        self.assertEqual(dependency_pair("special_case_of", "a", "b"), ("b", "a"))
        self.assertIsNone(dependency_pair("contrasts_with", "a", "b"))

    def test_cycles_terminate(self):
        found = layers(model([rel("base", "mid"), rel("mid", "focus"), rel("focus", "base")]))
        self.assertEqual(set(found), {"focus", "base", "mid", "f"})

    def test_unlinked_nodes_stay_in_first_column_and_come_last(self):
        data = model([rel("base", "focus")])
        nodes, edges = build_graph(MentalModelV2.model_validate(data))
        assign_layers(nodes, edges)
        first = order_columns(nodes, edges)[0]
        self.assertEqual(first[-1].linked, False)
        self.assertEqual({n.id for n in nodes if not n.linked}, {"mid", "f"})

    def test_long_labels_are_wrapped_and_capped(self):
        data = model([rel("base", "focus")])
        data["concepts"][1]["name"] = "Extraordinarily long concept name that keeps going and going on"
        nodes, _ = build_graph(MentalModelV2.model_validate(data))
        base = next(n for n in nodes if n.id == "base")
        self.assertLessEqual(len(base.lines), 3)


class RenderTests(unittest.TestCase):
    def test_svg_has_a_box_and_arrow_per_item_and_link(self):
        out = render_dependency_graph(model([rel("base", "mid"), rel("mid", "focus")]))
        self.assertTrue(out.startswith('<div class="tlg"'))
        self.assertEqual(out.count('class="tlg-node"'), 4)
        self.assertEqual(out.count('class="tlg-edge"'), 2)
        self.assertEqual(out.count("<svg"), 1)

    def test_arrow_labels_read_in_arrow_direction(self):
        out = render_dependency_graph(model([rel("focus", "f", "defined_by")]))
        self.assertIn(">defines<", out)
        self.assertNotIn(">defined by<", out.split("</svg>")[0])

    def test_contrast_is_dashed_without_arrowhead(self):
        out = render_dependency_graph(model([rel("base", "mid", "contrasts_with")]))
        edge = re.search(r'<g class="tlg-edge">.*?</g>', out, re.S).group(0)
        self.assertIn("stroke-dasharray", edge)
        self.assertNotIn("marker-end", edge)

    def test_model_text_is_escaped(self):
        data = model([rel("base", "focus", why="<script>alert(1)</script>")])
        data["concepts"][1]["name"] = '"><img src=x onerror=alert(1)>'
        out = render_dependency_graph(data)
        self.assertNotIn("<script>", out)
        self.assertNotIn("<img", out)

    def test_same_layer_link_does_not_crash(self):
        out = render_dependency_graph(model([rel("base", "mid", "contrasts_with")]))
        self.assertIn("<svg", out)

    def test_notices_instead_of_a_graph(self):
        self.assertIn("will appear", render_dependency_graph(None))
        self.assertIn("No essential dependencies", render_dependency_graph(model([])))
        flagged = model([rel("base", "focus")])
        flagged["_relationships_invalid"] = True
        self.assertIn("could not be validated", render_dependency_graph(flagged))
        self.assertNotIn("<svg", render_dependency_graph(flagged))

    def test_extra_underscore_keys_are_ignored(self):
        data = model([rel("base", "focus")])
        data["_something"] = 1
        self.assertIn("<svg", render_dependency_graph(data))


if __name__ == "__main__":
    unittest.main()
