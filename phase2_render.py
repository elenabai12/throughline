"""Render a validated question-centered logic flow as compact Gradio Markdown."""

from phase2_schema import LogicFlow


RELATION_LABELS = {
    "prerequisite_for": "Prerequisite for",
    "used_in": "Used in",
    "defined_by": "Defined by",
    "estimates": "Estimates",
    "special_case_of": "Special case of",
    "contrasts_with": "Contrasts with",
}


def render_logic_flow(flow: LogicFlow | dict | None) -> str:
    """Format AI-proposed links with an explanation of each connection.

    Validation checks the structure, not whether the mathematical claim is true.
    """
    if flow is None:
        return "*Relationships will appear after a question is answered.*"

    validated = LogicFlow.model_validate(flow)

    if not validated.relationships:
        return "*No essential conceptual relationships identified for this question.*"

    labels = {node.id: node.label for node in validated.nodes}
    entries = []

    for relation in validated.relationships:
        source = labels[relation.source_id]
        target = labels[relation.target_id]
        relation_label = RELATION_LABELS[relation.type]
        entries.append(
            f"**{source} → {target}**\n\n"
            f"*{relation_label}* — {relation.rationale}"
        )

    return "\n\n---\n\n".join(entries)
