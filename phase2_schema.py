"""Phase 2: question-centered logic-flow data contract.

This module is intentionally independent from app.py and Ollama. It models
AI-proposed relationships; validation checks structure, not mathematical truth.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

NonemptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
NodeId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]


class LogicNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: NodeId
    label: NonemptyText
    kind: Literal["concept", "formula"]
    role: Literal["focus", "prerequisite", "supporting"]
    description: NonemptyText
    latex: str | None = None  # Only required for formula nodes.

    @model_validator(mode="after")
    def validate_formula_node(self):
        if self.kind == "formula" and not (self.latex or "").strip():
            raise ValueError("Formula nodes must include LaTeX")
        return self


class LogicRelationship(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: NodeId
    target_id: NodeId
    type: Literal[
        "prerequisite_for",
        "used_in",
        "defined_by",
        "estimates",
        "special_case_of",
        "contrasts_with",
    ]
    rationale: NonemptyText


class LogicFlow(BaseModel):
    """The minimal explanation structure for the current question."""

    model_config = ConfigDict(extra="forbid")

    focus_id: NodeId
    nodes: list[LogicNode] = Field(min_length=1)
    relationships: list[LogicRelationship] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_links(self):
        ids = [node.id for node in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("Node IDs must be unique")
        nodes_by_id = {node.id: node for node in self.nodes}
        if self.focus_id not in nodes_by_id:
            raise ValueError("focus_id must reference an existing node")
        if nodes_by_id[self.focus_id].role != "focus":
            raise ValueError("The focus node must have role='focus'")
        for link in self.relationships:
            if link.source_id not in nodes_by_id or link.target_id not in nodes_by_id:
                raise ValueError("Relationship references an unknown node")
            if link.source_id == link.target_id:
                raise ValueError("A relationship cannot point to itself")
            if link.type == "defined_by" and nodes_by_id[link.target_id].kind != "formula":
                raise ValueError("defined_by must target a formula node")
        return self
