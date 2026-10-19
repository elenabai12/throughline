"""Offline Markdown renderer for ThroughLine's canonical Phase 2 mental model.

Use independently of app.py: no Gradio, Ollama, or Nebius dependencies.
Render relations by concept/formula IDs; formula LaTeX lives only in formulas.
"""

from phase2_canonical import MentalModelV2

RELATION_LABELS = {
    "prerequisite_for": "Prerequisite for",
    "used_in": "Used in",
    "defined_by": "Defined by",
    "estimates": "Estimates",
    "special_case_of": "Special case of",
    "contrasts_with": "Contrasts with",
}


def _display_math(latex: str) -> str:
    """Give one display-math wrapper even if a stored formula has $ marks."""
    latex = latex.strip()
    if latex.startswith("$$") and latex.endswith("$$"):
        latex = latex[2:-2].strip()
    elif latex.startswith("$") and latex.endswith("$"):
        latex = latex[1:-1].strip()
    return f"$$\n{latex}\n$$"


def render_canonical_sidebar(data: MentalModelV2 | dict) -> tuple[str, str, str, str]:
    """Return notations, prerequisites, formulas, relationships for 4 Markdown panes.

    Validation happens before rendering. Bad references are rejected, not guessed.
    Relationship text displays names and rationales, never copies formula LaTeX.
    """
    model = MentalModelV2.model_validate(data)

    notations = "\n\n".join(
        f"- ${n.symbol}$ — {n.meaning}" for n in model.notations
    ) or "*No notations extracted.*"

    prerequisites = "\n\n".join(
        f"**{c.name}** — {c.explanation}"
        for c in model.concepts
        if c.role == "prerequisite"
    ) or "*No prerequisite concepts needed for this question.*"

    formulas = "\n\n".join(
        f"**{f.name}**\n\n{_display_math(f.latex)}\n\n{f.interpretation}"
        for f in model.formulas
    ) or "*No key formulas needed for this question.*"

    shared_names = {c.name for c in model.concepts} & {f.name for f in model.formulas}
    labels = {
        c.id: c.name + (" (concept)" if c.name in shared_names else "")
        for c in model.concepts
    }
    labels.update({
        f.id: f.name + (" (formula)" if f.name in shared_names else "")
        for f in model.formulas
    })
    relationships = "\n\n".join(
        f"**{labels[link.source_id]} → {labels[link.target_id]}**  \n"
        f"*{RELATION_LABELS[link.type]}* — {link.rationale}"
        for link in model.relationships
    ) or "*No essential conceptual relationships identified for this question.*"

    return notations, prerequisites, formulas, relationships
