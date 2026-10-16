"""One-request ThroughLine test of Nemotron structured mental-model extraction.

Place beside phase2_schema.py in ai-tutor. Reads the existing .env, never
modifies app.py, and validates model output locally with Pydantic.
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from phase2_schema import LogicFlow


# Copy of the current app's output contract, with its new Phase 2 field.
# Intentionally avoid importing app.py (which initializes the Gradio app).
class Notation(BaseModel):
    symbol: str = Field(description="One mathematical symbol in LaTeX, no $ delimiters")
    meaning: str = Field(description="Meaning for the student's current question")


class Concept(BaseModel):
    name: str = Field(description="A necessary prerequisite concept")
    connection: str = Field(
        min_length=1,
        description="A nonempty explanation of why this prerequisite is needed",
    )


class Formula(BaseModel):
    name: str = Field(description="Name of a relevant mathematical definition")
    latex: str = Field(description="Complete equation in LaTeX, without $ delimiters")
    interpretation: str = Field(description="Meaning of the complete equation")


class MentalModel(BaseModel):
    notations: list[Notation]
    concepts: list[Concept]
    formulas: list[Formula]
    logic_flow: LogicFlow | None = None


# Same question as the earlier live Qwen test. Reuse a fixed explanation so
# the comparison tests extraction rather than a new, variable tutor answer.
QUESTION = "Why is true error defined as an expectation over a probability distribution?"
EXPLANATION = (
    "True error is the expected value of the model's loss when evaluated "
    "on new examples drawn from the underlying data distribution — i.e., "
    "the population risk rather than the empirical error observed on a "
    "finite training set."
)

SYSTEM_PROMPT = r"""
You generate a compact, QUESTION-SPECIFIC mental model for a math/ML learner.
Return only JSON conforming to the provided schema.

NOTATIONS: At most 4. One actual mathematical symbol per entry; define it.
CONCEPTS: At most 2. Select only prerequisites essential to WHY/HOW the
asked-about mathematical idea works; don't include mere applications or
motivations such as 'generalization ability' as prerequisites.
FORMULAS: At most 2. Include the complete defining equation (LHS = RHS),
correctly typed LaTeX, and an accurate interpretation. No $ delimiters.

LOGIC FLOW: Center on what the student is trying to understand. Include the
central concept, essential prerequisites, and a formula node where helpful.
Represent prerequisite-to-prerequisite links where they reveal intermediate
reasoning. Show how quantities/operations combine, rather than producing a
list of related buzzwords. Links are directed and each requires a concise
specific mathematical rationale. Do not invent a 'derivation' for a definition.
For defined_by links, point FROM the concept TO its formula node.
Use lowercase underscore-separated unique IDs and existing IDs in all links.
Use one node with role 'focus', referenced by focus_id; label other nodes
'prerequisite' or 'supporting'. Each formula node needs a latex field.
Use only the relation types allowed by the schema.
Use null for logic_flow if the question needs no meaningful links.

LOGICAL FLOW QUALITY:

- When the question asks why a mathematical expression
  has a particular form, identify the essential inputs
  and operations that construct that expression.

- Include intermediate prerequisite relationships when
  they explain the mathematical reasoning.

- When a defining formula is central to the question,
  represent it as a formula node and link the main
  concept to it using "defined_by".

- Do not add relationships merely to increase the
  number of nodes or edges.

STRICT OUTPUT REQUIREMENTS:

- Every formula node MUST have a separate "latex" field.
  Put the complete mathematical equation in "latex",
  not only in "description".
- Use valid LaTeX commands, not Unicode math characters,
  in every latex field.
- Every concept in the top-level "concepts" list MUST
  have a nonempty "connection" explaining its necessity.
- A "defined_by" relationship MUST point from the
  concept to its defining formula:
  source_id = concept node ID
  target_id = formula node ID
- Never reverse a "defined_by" relationship.
- Ensure formulas and logic-flow nodes use consistent
  mathematical notation.
- Before returning JSON, check that every formula
  node includes latex and every link points in
  the correct direction.

NODE AND RELATIONSHIP CONSISTENCY:

- Create the complete list of nodes BEFORE generating
  relationships.

- Every source_id and target_id in relationships MUST
  exactly match an id in logic_flow.nodes.

- If a relationship refers to a defining formula,
  include that formula as a node in logic_flow.nodes.

- The formula node must have kind "formula",
  role "supporting", and a nonempty latex field.

- A formula in the top-level formulas list is NOT
  automatically a node in logic_flow.nodes.

- Before returning, verify that no relationship
  references an undefined node.

Prefer accuracy and a minimal explanatory structure over comprehensiveness.
"""


def main():
    load_dotenv(Path(__file__).with_name(".env"))
    key = os.environ.get("NEBIUS_API_KEY")
    if not key:
        raise SystemExit("NEBIUS_API_KEY not found. Check the local .env file.")

    client = OpenAI(
        base_url=os.environ.get(
            "NEBIUS_BASE_URL", "https://api.tokenfactory.us-central1.nebius.com/v1/"
        ),
        api_key=key,
        timeout=90.0,
        max_retries=0,  # Exactly one attempt: avoid accidental extra credit usage.
    )

    print("Testing structured extraction with Nemotron 3 Super...")
    print("Question:", QUESTION)

    # Nebius documents the Chat Completions json_schema response format.
    # The cross-field link rules in LogicFlow are still checked by Pydantic.
    response = client.chat.completions.create(
        model="nvidia/nemotron-3-super-120b-a12b",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Student question:\n{QUESTION}\n\nTutor explanation:\n{EXPLANATION}",
            },
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "throughline_mental_model",
                "schema": MentalModel.model_json_schema(),
            },
        },
        temperature=0,
        max_tokens=4000,
    )

    choice = response.choices[0]
    raw = choice.message.content or ""
    print("\nFINISH REASON:", choice.finish_reason)
    if response.usage:
        print("INPUT TOKENS:", response.usage.prompt_tokens)
        print("OUTPUT TOKENS:", response.usage.completion_tokens)
        print("TOTAL TOKENS:", response.usage.total_tokens)

    if not raw.strip():
        print("\nEmpty response; no model data to validate.")
        return

    try:
        result = MentalModel.model_validate_json(raw)
    except ValidationError as exc:
        print("\nPYDANTIC VALIDATION FAILED:")
        print(exc)
        print("\nRAW RESPONSE (no API key):\n", raw)
        return

    data = result.model_dump()
    print("\nVALIDATED MENTAL MODEL:")
    print(json.dumps(data, indent=2, ensure_ascii=False))
    print("\nFORMULA STRING CHECK (repr reveals escaped LaTeX):")
    for item in data["formulas"]:
        print(f"- {item['name']}: {item['latex']!r}")

    # Existing Phase 1 heuristic validator is optional here. It may flag
    # mathematically suspicious formulas even if Pydantic accepts the JSON.
    try:
        from mental_model_validation import validate_mental_model
    except ImportError:
        print("\nPhase 1 heuristic validator not available; skipped.")
    else:
        warnings = validate_mental_model(data)
        print("\nMATH / STRUCTURAL WARNINGS:")
        print("\n".join(f"- {w}" for w in warnings) if warnings else "None detected")

    print("\nReminder: schema validity does not prove mathematical correctness.")


if __name__ == "__main__":
    main()
