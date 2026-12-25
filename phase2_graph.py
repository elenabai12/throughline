"""Dependency-graph view of ThroughLine's canonical mental model.

Turns the concepts, formulas and typed relationships of a ``MentalModelV2``
into a layered, left-to-right diagram: what you need to know first sits on the
left and what it builds toward sits on the right.

Pure Python. No Gradio, Ollama or graph libraries: the result is a string of
inline SVG plus a small legend, so it can be unit-tested offline. Like the rest
of Phase 2 it draws AI-proposed links; it checks structure, not mathematical
truth.
"""

from __future__ import annotations

import html
import textwrap
from dataclasses import dataclass, field

from phase2_canonical import MentalModelV2

RELATION_TEXT = {
    "prerequisite_for": "prerequisite for",
    "used_in": "used in",
    "defined_by": "defined by",
    "estimates": "estimates",
    "special_case_of": "special case of",
    "contrasts_with": "contrasts with",
}

# Arrows always point from "needed first" to "builds on it", so the label is
# worded to read left to right along the arrow (the stored link may be the
# reverse, e.g. "concept defined_by formula" is drawn formula -> concept).
ARROW_TEXT = {
    "prerequisite_for": "prerequisite for",
    "used_in": "used in",
    "defined_by": "defines",
    "estimates": "estimated by",
    "special_case_of": "general case of",
    "contrasts_with": "contrasts with",
}

RELATION_COLOR = {
    "prerequisite_for": "#3b5bdb",
    "used_in": "#2b8a3e",
    "defined_by": "#9c36b5",
    "estimates": "#e8590c",
    "special_case_of": "#0c8599",
    "contrasts_with": "#868e96",
}

# Node geometry.
NODE_W = 150
LINE_H = 17
NODE_PAD_Y = 14
COL_GAP = 74
ROW_GAP = 26
MARGIN = 18
SAME_LAYER_BULGE = 54


def dependency_pair(link_type: str, source: str, target: str):
    """Return (needed_first, builds_on_it) for layout, or None if lateral.

    A prerequisite or a thing that is *used in* another comes first. A formula
    that defines a concept, a general case, and the quantity being estimated
    all come before the thing that depends on them. Contrasts have no order.
    """
    if link_type in ("prerequisite_for", "used_in"):
        return source, target
    if link_type in ("defined_by", "special_case_of", "estimates"):
        return target, source
    return None


@dataclass
class GraphNode:
    id: str
    label: str
    kind: str  # "concept" | "formula"
    role: str  # "focus" | "prerequisite" | "supporting" | "formula"
    detail: str
    linked: bool = False
    layer: int = 0
    lines: list[str] = field(default_factory=list)
    x: float = 0.0
    y: float = 0.0
    h: float = 0.0


@dataclass
class GraphEdge:
    source: str
    target: str
    type: str
    rationale: str


def build_graph(model: MentalModelV2) -> tuple[list[GraphNode], list[GraphEdge]]:
    nodes = [
        GraphNode(c.id, c.name, "concept", c.role, c.explanation)
        for c in model.concepts
    ]
    nodes += [
        GraphNode(f.id, f.name, "formula", "formula", f.interpretation)
        for f in model.formulas
    ]
    edges = [
        GraphEdge(r.source_id, r.target_id, r.type, r.rationale)
        for r in model.relationships
    ]
    linked = {e.source for e in edges} | {e.target for e in edges}
    for node in nodes:
        node.linked = node.id in linked
        wrapped = textwrap.wrap(node.label, width=17, break_long_words=True) or [node.label]
        if len(wrapped) > 3:
            wrapped = wrapped[:3]
            wrapped[-1] = wrapped[-1][:15].rstrip() + "…"
        node.lines = wrapped
        node.h = NODE_PAD_Y * 2 + LINE_H * len(wrapped)
    return nodes, edges


def assign_layers(nodes: list[GraphNode], edges: list[GraphEdge]) -> None:
    """Longest-path layering; cycles are tolerated, never looped on."""
    by_id = {n.id: n for n in nodes}
    pairs = []
    for edge in edges:
        pair = dependency_pair(edge.type, edge.source, edge.target)
        if pair:
            pairs.append(pair)
    limit = max(len(nodes) - 1, 0)
    for _ in range(len(nodes)):
        changed = False
        for first, then in pairs:
            wanted = by_id[first].layer + 1
            if by_id[then].layer < wanted <= limit:
                by_id[then].layer = wanted
                changed = True
        if not changed:
            break
    # Unlinked nodes wait in the first column, after the connected ones.
    for node in nodes:
        if not node.linked:
            node.layer = 0


def order_columns(nodes: list[GraphNode], edges: list[GraphEdge]) -> list[list[GraphNode]]:
    """Group by layer and reduce crossings with a few barycenter sweeps."""
    depth = max((n.layer for n in nodes), default=0)
    columns = [[n for n in nodes if n.layer == i] for i in range(depth + 1)]
    for column in columns:  # connected first, unlinked last, stable otherwise
        column.sort(key=lambda n: not n.linked)

    neighbours: dict[str, list[str]] = {n.id: [] for n in nodes}
    for edge in edges:
        neighbours[edge.source].append(edge.target)
        neighbours[edge.target].append(edge.source)

    layer_of = {n.id: n.layer for n in nodes}

    def sweep(indices):
        for i in indices:
            position = {n.id: row for col in columns for row, n in enumerate(col)}

            def barycenter(node):
                near = [position[m] for m in neighbours[node.id] if layer_of[m] != i]
                return sum(near) / len(near) if near else position[node.id]

            columns[i].sort(key=lambda n: (not n.linked, barycenter(n)))

    for _ in range(2):
        sweep(range(1, len(columns)))
        sweep(range(len(columns) - 2, -1, -1))
    return columns


def place(columns: list[list[GraphNode]]) -> tuple[float, float]:
    heights = [
        sum(n.h for n in col) + ROW_GAP * max(len(col) - 1, 0) for col in columns
    ]
    inner_h = max(heights, default=0)
    for i, col in enumerate(columns):
        y = MARGIN + (inner_h - heights[i]) / 2
        for node in col:
            node.x = MARGIN + i * (NODE_W + COL_GAP)
            node.y = y
            y += node.h + ROW_GAP
    width = MARGIN * 2 + len(columns) * NODE_W + (len(columns) - 1) * COL_GAP
    return width, inner_h + MARGIN * 2


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _node_svg(node: GraphNode) -> str:
    fills = {
        "focus": ("#3b5bdb", "#364fc7", "#ffffff"),
        "prerequisite": ("#edf2ff", "#3b5bdb", "#1c2b66"),
        "supporting": ("#f1f3f5", "#868e96", "#343a40"),
        "formula": ("#fff4e6", "#e8590c", "#5c2b00"),
    }
    fill, stroke, ink = fills[node.role]
    radius = node.h / 2 if node.kind == "formula" else 10
    dash = ' stroke-dasharray="4 3"' if not node.linked else ""
    opacity = ' opacity="0.7"' if not node.linked else ""
    weight = "700" if node.role == "focus" else "600"
    text_lines = []
    first_y = node.y + NODE_PAD_Y + LINE_H * 0.78
    for i, line in enumerate(node.lines):
        text_lines.append(
            f'<text x="{node.x + NODE_W / 2:.1f}" y="{first_y + i * LINE_H:.1f}" '
            f'text-anchor="middle" font-size="13.5" font-weight="{weight}" '
            f'fill="{ink}">{_esc(line)}</text>'
        )
    kind = "formula" if node.kind == "formula" else node.role + " concept"
    return (
        f'<g class="tlg-node"{opacity}><title>{_esc(node.label)} ({kind})\n'
        f'{_esc(node.detail)}</title>'
        f'<rect x="{node.x:.1f}" y="{node.y:.1f}" width="{NODE_W}" height="{node.h:.1f}" '
        f'rx="{radius:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1.6"{dash}/>'
        + "".join(text_lines)
        + "</g>"
    )


def _edge_svg(edge: GraphEdge, nodes: dict[str, GraphNode]) -> tuple[str, float]:
    lateral = edge.type == "contrasts_with"
    pair = dependency_pair(edge.type, edge.source, edge.target)
    first_id, then_id = pair if pair else (edge.source, edge.target)
    if lateral and nodes[first_id].layer > nodes[then_id].layer:
        first_id, then_id = then_id, first_id
    src, tgt = nodes[first_id], nodes[then_id]
    color = RELATION_COLOR[edge.type]
    y1, y2 = src.y + src.h / 2, tgt.y + tgt.h / 2
    extra_right = 0.0
    if src.layer < tgt.layer:
        x1, x2 = src.x + NODE_W, tgt.x
        dx = max(30.0, (x2 - x1) / 2)
        c1, c2 = (x1 + dx, y1), (x2 - dx, y2)
    elif src.layer > tgt.layer:  # only possible inside a dependency cycle
        x1, x2 = src.x, tgt.x + NODE_W
        dx = max(30.0, (x1 - x2) / 2)
        c1, c2 = (x1 - dx, y1), (x2 + dx, y2)
    else:  # same column: loop out to the right
        x1, x2 = src.x + NODE_W, tgt.x + NODE_W
        c1, c2 = (x1 + SAME_LAYER_BULGE, y1), (x2 + SAME_LAYER_BULGE, y2)
        extra_right = SAME_LAYER_BULGE * 0.75
    path = (f"M {x1:.1f} {y1:.1f} C {c1[0]:.1f} {c1[1]:.1f}, "
            f"{c2[0]:.1f} {c2[1]:.1f}, {x2:.1f} {y2:.1f}")
    mx = (x1 + 3 * c1[0] + 3 * c2[0] + x2) / 8
    my = (y1 + 3 * c1[1] + 3 * c2[1] + y2) / 8
    dash = ' stroke-dasharray="5 4"' if lateral else ""
    marker = "" if lateral else f' marker-end="url(#tlg-arrow-{edge.type})"'
    label = ARROW_TEXT[edge.type]
    stored = (f"{nodes[edge.source].label} {RELATION_TEXT[edge.type]} "
              f"{nodes[edge.target].label}")
    svg = (
        f'<g class="tlg-edge"><title>{_esc(stored)}\n{_esc(edge.rationale)}</title>'
        f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2"{dash}{marker}/>'
        f'<text x="{mx:.1f}" y="{my - 5:.1f}" text-anchor="middle" font-size="11" '
        f'font-weight="600" fill="{color}" stroke="var(--background-fill-primary, #ffffff)" '
        f'stroke-width="4" paint-order="stroke" stroke-linejoin="round">{label}</text></g>'
    )
    return svg, extra_right


def _legend(edges: list[GraphEdge], has_unlinked: bool) -> str:
    chip = (
        "display:inline-flex;align-items:center;gap:6px;margin:2px 14px 2px 0;"
        "font-size:12px;color:var(--body-text-color-subdued,#555)"
    )
    items = []
    for kind in dict.fromkeys(e.type for e in edges):
        dash = "border-top:2px dashed" if kind == "contrasts_with" else "border-top:2px solid"
        items.append(
            f'<span style="{chip}"><span style="display:inline-block;width:22px;'
            f'{dash} {RELATION_COLOR[kind]}"></span>{ARROW_TEXT[kind]}</span>'
        )
    swatches = [
        ("#3b5bdb", "#364fc7", "question focus", "6px"),
        ("#edf2ff", "#3b5bdb", "prerequisite", "6px"),
        ("#fff4e6", "#e8590c", "formula", "9px"),
    ]
    if has_unlinked:
        swatches.append(("#f1f3f5", "#868e96", "not yet connected", "6px"))
    for fill, stroke, text, radius in swatches:
        items.append(
            f'<span style="{chip}"><span style="display:inline-block;width:14px;height:10px;'
            f'border-radius:{radius};background:{fill};border:1.5px solid {stroke}"></span>{text}</span>'
        )
    return f'<div style="margin-top:8px;line-height:1.7">{"".join(items)}</div>'


def graph_message(text: str) -> str:
    return (
        '<div style="font-style:italic;color:var(--body-text-color-subdued,#666)">'
        f"{_esc(text)}</div>"
    )


def render_dependency_graph(data: MentalModelV2 | dict | None) -> str:
    """Return HTML (inline SVG + legend) for one mental model.

    Safe with untrusted model output: validation runs first and every piece of
    text is escaped before it reaches the markup.
    """
    if data is None:
        return graph_message("The dependency graph will appear after a question is answered.")
    if isinstance(data, dict):
        if data.get("_relationships_invalid"):
            return graph_message("Dependency graph unavailable: the proposed relationships could not be validated.")
        data = {k: v for k, v in data.items() if not k.startswith("_")}
    model = MentalModelV2.model_validate(data)
    if not model.relationships:
        return graph_message("No essential dependencies were identified for this question.")

    nodes, edges = build_graph(model)
    assign_layers(nodes, edges)
    columns = order_columns(nodes, edges)
    width, height = place(columns)
    by_id = {n.id: n for n in nodes}

    edge_parts, extra = [], 0.0
    for edge in edges:
        part, more = _edge_svg(edge, by_id)
        edge_parts.append(part)
        extra = max(extra, more)
    width += extra

    markers = "".join(
        f'<marker id="tlg-arrow-{kind}" viewBox="0 0 10 10" refX="9" refY="5" '
        f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{color}"/></marker>'
        for kind, color in RELATION_COLOR.items()
    )
    summary = (
        f"Dependency graph with {len(nodes)} items and {len(edges)} relationships. "
        + "; ".join(
            f"{by_id[e.source].label} {RELATION_TEXT[e.type]} {by_id[e.target].label}"
            for e in edges
        )
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
        f'role="img" aria-label="{_esc(summary)}" '
        f'style="width:100%;min-width:{min(width, 480):.0f}px;height:auto;display:block;'
        f'font-family:inherit">'
        f"<defs>{markers}</defs>"
        + "".join(edge_parts)
        + "".join(_node_svg(n) for col in columns for n in col)
        + "</svg>"
    )
    legend = _legend(edges, any(not n.linked for n in nodes))
    return (
        '<div class="tlg" style="overflow-x:auto">'
        f"{svg}{legend}"
        '<div style="margin-top:4px;font-size:12px;color:var(--body-text-color-subdued,#777)">'
        "Hover an arrow or box for the reason. Links are proposed by the model "
        "and checked for structure, not for mathematical truth.</div></div>"
    )
