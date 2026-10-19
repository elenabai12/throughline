"""ThroughLine Phase 2: canonical, model-independent mental-model contract.

This is an OFFLINE prototype. Do not import it into app.py until the
existing extraction and sidebar adapters have been updated and tested.

Key invariant: each concept and each formula is stored exactly once.
Relationships refer to their IDs; they never contain a second LaTeX copy.
"""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

NonemptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
NodeId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]

RelationType = Literal[
    "prerequisite_for",
    "used_in",
    "defined_by",
    "estimates",
    "special_case_of",
    "contrasts_with",
]


class NotationEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: NonemptyText
    meaning: NonemptyText


class ConceptEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: NodeId
    name: NonemptyText
    role: Literal["focus", "prerequisite", "supporting"]
    explanation: NonemptyText  # What it means / why it is needed here.


class FormulaEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: NodeId
    name: NonemptyText
    latex: NonemptyText  # The ONLY authoritative LaTeX for this formula.
    interpretation: NonemptyText

    @field_validator("latex", mode="before")
    @classmethod
    def reject_control_characters(cls, value):
        # Run before whitespace stripping so leading/trailing tabs cannot vanish.
        if isinstance(value, str):
            controls = sorted({
                f"U+{ord(char):04X}" for char in value
                if ord(char) < 0x20 or 0x7F <= ord(char) <= 0x9F
            })
            if controls:
                raise ValueError("LaTeX contains control characters: " + ", ".join(controls))
        return value


class ConceptRelation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: NodeId
    target_id: NodeId
    type: RelationType
    rationale: NonemptyText


class MentalModelV2(BaseModel):
    """Concepts and formulas are single-source records; edges reference IDs."""

    model_config = ConfigDict(extra="forbid")

    focus_id: NodeId
    notations: list[NotationEntry]
    concepts: list[ConceptEntry] = Field(min_length=1)
    formulas: list[FormulaEntry] = Field(default_factory=list)
    relationships: list[ConceptRelation] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_model_links(self):
        concepts_by_id = {c.id: c for c in self.concepts}
        formulas_by_id = {f.id: f for f in self.formulas}
        ids = [c.id for c in self.concepts] + [f.id for f in self.formulas]

        if len(ids) != len(set(ids)):
            raise ValueError("Concept and formula IDs must be globally unique")

        if self.focus_id not in concepts_by_id:
            raise ValueError("focus_id must identify a concept")

        focus_nodes = [c.id for c in self.concepts if c.role == "focus"]
        if focus_nodes != [self.focus_id]:
            raise ValueError("Exactly one focus concept must match focus_id")

        known = set(ids)
        for link in self.relationships:
            if link.source_id not in known or link.target_id not in known:
                raise ValueError("Relationship references an unknown ID")
            if link.source_id == link.target_id:
                raise ValueError("Self-links are not allowed")
            if link.type == "defined_by":
                if link.source_id not in concepts_by_id:
                    raise ValueError("defined_by must start at a concept")
                if link.target_id not in formulas_by_id:
                    raise ValueError("defined_by must target a formula")

        return self


def resolved_relationships(model: MentalModelV2) -> list[dict[str, str]]:
    """Convert ID references into display-ready labels; never duplicate math."""
    by_id = {item.id: item.name for item in model.concepts}
    by_id.update({item.id: item.name for item in model.formulas})

    return [
        {
            "source": by_id[link.source_id],
            "target": by_id[link.target_id],
            "type": link.type,
            "rationale": link.rationale,
        }
        for link in model.relationships
    ]
