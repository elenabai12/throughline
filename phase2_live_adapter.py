"""Safe integration layer between a model response and ThroughLine's V2 sidebar.

No model/API/Gradio dependencies. A bad relationship list never causes us to
present invented links, and cannot hide otherwise valid canonical content.
"""

import json

from pydantic import ValidationError

from phase2_canonical import MentalModelV2
from phase2_canonical_render import render_canonical_sidebar
from phase2_graph import render_dependency_graph


def parse_canonical_extraction(raw_content: str) -> dict:
    """Parse canonical JSON; suppress *all* links if their structure is invalid.

    Only recover when the same response validates with relationships removed.
    Errors in concepts, formulas, focus IDs, or notations are never concealed.
    This checks structural consistency, not mathematical truth.
    """
    data = json.loads(raw_content)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object for the mental model")

    try:
        return MentalModelV2.model_validate(data).model_dump()
    except ValidationError:
        # If no relationships were supplied, this is not a relationship failure.
        if data.get("relationships", []) == []:
            raise

        without_links = {**data, "relationships": []}
        # If another field was invalid, this still raises ValidationError.
        validated = MentalModelV2.model_validate(without_links)
        result = validated.model_dump()
        result["_relationships_invalid"] = True
        return result


def render_live_sidebar(data: dict) -> tuple[str, str, str, str, str]:
    """Render canonical data, showing a warning when relationships were dropped.

    Returns four Markdown sections (notations, prerequisites, formulas,
    relationships) plus an HTML dependency graph as the fifth item.
    """
    # Strip our UI-only flag before handing off to the strict V2 model.
    canonical = {key: value for key, value in data.items()
                 if key != "_relationships_invalid"}
    sections = list(render_canonical_sidebar(canonical))
    if data.get("_relationships_invalid"):
        sections[3] = "*Conceptual relationships could not be validated.*"
    # The graph never sees invalid links: it shows a short notice instead.
    sections.append(render_dependency_graph(data))
    return tuple(sections)
