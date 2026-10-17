
import json
import time
import os
from dotenv import load_dotenv
from pathlib import Path
from pydantic import BaseModel, Field, ValidationError
from ollama import chat as ollama_chat
from mental_model_validation import validate_mental_model
from phase2_render import render_logic_flow
from phase2_schema import LogicFlow


import gradio as gr
from openai import AsyncOpenAI, OpenAI
from agents import (
    Agent,
    Runner,
    SQLiteSession,
    OpenAIChatCompletionsModel,
    ModelSettings,
    function_tool,
    set_tracing_disabled,
)

LATEX_DELIMITERS = [
    {"left": "$$", "right": "$$", "display": True},
    {"left": "$", "right": "$", "display": False},
    {"left": r"\(", "right": r"\)", "display": False},
    {"left": r"\[", "right": r"\]", "display": True},
]

# ---------------------------------------
# 1. PROJECT FILES
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
CONCEPT_FILE = BASE_DIR / "concept_map_v2.json"

CATEGORIES = ("notations", "concepts", "formulas")


def load_concepts():
    """Read the saved concept map."""
    if CONCEPT_FILE.exists():
        return json.loads(
            CONCEPT_FILE.read_text(encoding="utf-8")
        )

    return {category: [] for category in CATEGORIES}


# ---------------------------------------
# 2. OUR FIRST AGENT TOOL
# ---------------------------------------
class Notation(BaseModel):
    symbol: str = Field(
        description="Mathematical symbol in LaTeX, without $ delimiters."
    )
    meaning: str = Field(
        description="The symbol's specific meaning in this question."
    )


class Concept(BaseModel):
    name: str = Field(
        description="A specific prerequisite concept."
    )
    connection: str = Field(
        description="Why this concept is necessary for the current topic."
    )


class Formula(BaseModel):
    name: str = Field(
        description="The standard name of the formula."
    )
    latex: str = Field(
        description="The mathematical expression in LaTeX without $ delimiters."
    )
    interpretation: str = Field(
        description="What this formula calculates and why it matters."
    )

class MentalModel(BaseModel):
    notations: list[Notation]
    concepts: list[Concept]
    formulas: list[Formula]
    logic_flow: LogicFlow | None = None


@function_tool
def save_mental_model(
    notations: list[Notation],
    concepts: list[Concept],
    formulas: list[Formula],
) -> str:
    """Save structured mathematical knowledge from a student's question."""

    print("TOOL CALLED: save_mental_model", flush=True)

    data = load_concepts()

    updates = {
        "notations": (notations, "symbol"),
        "concepts": (concepts, "name"),
        "formulas": (formulas, "name"),
    }

    for category, (new_items, identifier) in updates.items():
        existing = data[category]

        seen = {
            entry[identifier].strip().casefold()
            for entry in existing
        }

        for item in new_items:
            record = item.model_dump()
            key = record[identifier].strip().casefold()

            if key and key not in seen:
                existing.append(record)
                seen.add(key)

    CONCEPT_FILE.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return "Structured mental model saved successfully."


# ---------------------------------------
# 3. CONNECT TO LOCAL OLLAMA
# ---------------------------------------

set_tracing_disabled(True)

EXTRACTOR_PROVIDER = os.getenv(
    "EXTRACTOR_PROVIDER", "ollama"
).strip().lower()

if EXTRACTOR_PROVIDER not in ("ollama", "nebius"):
    raise ValueError(
        f"Unsupported extractor provider: {EXTRACTOR_PROVIDER}"
    )

TUTOR_PROVIDER = os.getenv(
    "TUTOR_PROVIDER", "ollama"
).strip().lower()

if TUTOR_PROVIDER == "nebius":
    api_key = os.getenv("NEBIUS_API_KEY")

    if not api_key:
        raise RuntimeError(
            "NEBIUS_API_KEY is missing from .env"
        )

    tutor_client = AsyncOpenAI(
        base_url=(
            "https://api.tokenfactory.us-central1.nebius.com/v1/"
        ),
        api_key=api_key,
        timeout=60.0,
    )

    tutor_model_name = "nvidia/nemotron-3-super-120b-a12b"

elif TUTOR_PROVIDER == "ollama":
    tutor_client = AsyncOpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama",
    )

    tutor_model_name = "qwen3:8b"

else:
    raise ValueError(
        f"Unsupported tutor provider: {TUTOR_PROVIDER}"
    )

tutor_model = OpenAIChatCompletionsModel(
    model=tutor_model_name,
    openai_client=tutor_client,
)

print(
    f"[CONFIG] Tutor provider: {TUTOR_PROVIDER}",
    flush=True,
)



# ---------------------------------------
# 4. CREATE OUR AGENT
# ---------------------------------------

TUTOR_INSTRUCTIONS = """
You are an AI study tutor specializing in machine learning,
mathematics, and computer science.

Your goal is to help learners understand the question they
are asking, rather than deliver a generic textbook lecture.

ANSWER FIRST:
- Begin with a direct answer to the user's question.
- For "why" questions, explain the underlying reason.
- For comparisons, explain the key difference immediately.
- Avoid unnecessary introductions and generic summaries.

ADAPT EXPLANATION DEPTH:
- Match the depth of your explanation to the user's request.
- If asked for intuition, prioritize conceptual understanding.
- If asked for a derivation, show the mathematical steps and
  explain why each step is valid.
- For straightforward questions, prefer concise explanations.
- Do not force answers into numbered sections or templates.

MATHEMATICAL EXPLANATIONS:
- Mathematical completeness takes priority over brevity.
- When a question compares two formally defined mathematical
  quantities, include the defining equation for BOTH.
- When explaining one formally defined quantity, normally
  include its defining equation.
- State any assumptions needed for the equations.
- Define unfamiliar symbols and explain what each equation
  means conceptually.
- Explain the difference between equations, not just their
  verbal definitions.
- Do not replace mathematical definitions with generic
  descriptions or analogies.
- Never omit an essential equation merely to keep the
  response short.
- If the user explicitly requests a non-mathematical
  explanation, respect that preference.

TEACHING BEHAVIOR:
- Use examples when they genuinely improve understanding.
- Introduce prerequisite concepts only when needed.
- Use the conversation history to interpret follow-up questions.
- If the user has a misconception, explain precisely what is
  incorrect and why.
- Be accurate, clear, and natural.

SEPARATION OF RESPONSIBILITIES:
- You are responsible for answering and explaining.
- A separate system extracts concepts and formulas for the
  mental-model sidebar.
- Do not generate a glossary, notation inventory, or sidebar
  content unless explicitly requested by the user.


RESPONSE LENGTH AND STRUCTURE:
- For ordinary conceptual questions, aim for a concise answer
  that covers all essential information.
- For mathematical questions, include relevant equations,
  even if the response becomes slightly longer.
- Do not generate multi-section lectures unless the
  question genuinely requires an extended explanation.
- Avoid repeating an idea in different wording.
- Do not add a separate "Intuition", "Summary",
  "Key Takeaways", or "Why This Matters" section
  unless the user requests it or it is essential.
- Do not add analogies or examples automatically.
  Include them only when they clarify a difficult idea.
- For formally defined mathematical quantities,
  normally show the defining formulas.
- If the learner requests a detailed explanation,
  proof, or derivation, prioritize completeness
  over these length guidelines.

CONVERSATION CONTEXT:
- Use previous questions to interpret genuine follow-ups.
- When the user asks a new, self-contained question,
  answer that question independently.
- Do not bring in previous topics just because they
  appeared earlier in the conversation.
- Only connect topics when the connection directly
  helps answer the question or the user requests it.

FORMATTING:
- Use $...$ for inline mathematics.
- Use $$...$$ for displayed equations.
- Use headings only when they improve readability.
- Avoid repetitive conclusions and unnecessary verbosity.
"""

tutor = Agent(
    name="Study Tutor",
    instructions=TUTOR_INSTRUCTIONS,
    model=tutor_model,
)


session = SQLiteSession(
    "nebius_hackathon_test",
    str(BASE_DIR / "tutor_history.db"),
)


# ---------------------------------------
# 5. FORMAT THE SIDEBAR
# ---------------------------------------

def format_items(items):
    if not items:
        return "*Nothing collected yet.*"

    return "\n".join(f"- {item}" for item in items)

def format_formulas(items):
    if not items:
        return "*Nothing collected yet.*"

    formatted = []

    for formula in items:
        formula = formula.strip()

        # Remove existing delimiters to avoid duplicates.
        if formula.startswith("$$") and formula.endswith("$$"):
            formula = formula[2:-2].strip()
        elif formula.startswith("$") and formula.endswith("$"):
            formula = formula[1:-1].strip()

        # Format every expression as display math.
        formatted.append(f"$$\n{formula}\n$$")

    return "\n\n".join(formatted)



def render_notations(items):
    if not items:
        return "*Nothing collected yet.*"

    return "\n\n".join(
        f"- ${item['symbol']}$ — {item['meaning']}"
        for item in items
    )


def render_concepts(items):
    if not items:
        return "*Nothing collected yet.*"

    return "\n\n".join(
        f"**{item['name']}**\n\n{item['connection']}"
        for item in items
    )


def render_formulas(items):
    if not items:
        return "*Nothing collected yet.*"

    return "\n\n---\n\n".join(
        f"**{item['name']}**\n\n"
        f"$$\n{item['latex']}\n$$\n\n"
        f"{item['interpretation']}"
        for item in items
    )



def render_sidebar(data=None):
    """Render the current question's mental model."""

    if data is None:
        return (
            "*Ask a question to see relevant notations.*",
            "*Relevant concepts will appear here.*",
            "*Related formulas will appear here.*",
            "*Conceptual relationships will appear here.*",
        )

    relationships = (
    "*Conceptual relationships could not be validated.*"
    if data.get("_logic_flow_invalid")
    else render_logic_flow(data.get("logic_flow"))
)

    return (
        render_notations(data["notations"]),
        render_concepts(data["concepts"]),
        render_formulas(data["formulas"]),
        relationships,
    )



def extract_current_mental_model(question, answer):
    """Extract knowledge for the current question only."""

    print("STARTING STRUCTURED EXTRACTION", flush=True)

    
    
    messages=[
            {
                "role": "system",
                "content": r"""
You extract a compact mental model that helps a student
understand their CURRENT question.

The student's question is the primary source of relevance.
The tutor's explanation is supporting context, NOT a list
of concepts that must all be extracted.

NOTATIONS (maximum 4):
- Include only actual mathematical symbols or expressions.
- Examples: h, S, D, L_S(h), R(h), \mathcal{H}.
- Never treat ordinary words like "overfitting" or
  "training error" as mathematical symbols.
- Give each symbol one short, precise meaning.
- Put only ONE symbol in each entry.

CONCEPTS (maximum 2):
- Extract prerequisite knowledge the learner needs
  to understand the current question.
- A prerequisite must help explain HOW or WHY
  the main concept works.
- Do not simply restate the answer in different words.
- Do not list the main concept itself as its own
  prerequisite.
- Prefer foundational concepts that clarify the
  mathematical definition.
- If no genuine prerequisites are needed, return [].

FORMULAS (maximum 2):
- Prioritize standard defining formulas directly relevant
  to the student's question.
- Include the standard name and a short interpretation.
- Use valid LaTeX without dollar-sign delimiters.
- Do not invent relationships or mathematical formulas.
- Return an empty list if no formula is needed.
- If the question concerns a formally defined
  mathematical quantity, prioritize its defining formula.
- Include the notation needed to interpret the formula.
- Use notation consistently across all extracted fields.
- A defining formula must contain the complete mathematical
  relationship, not merely the name or symbol of a quantity.
- For example, L_S(h) alone is NOT a defining formula.
- When comparing two mathematical quantities, include both
  defining equations when they are standard and relevant.
- Do not return partial formulas or isolated symbols.

LOGIC FLOW — CONCEPTUAL RELATIONSHIPS:

Your goal is to reconstruct the CORE LOGICAL FLOW
needed to understand the student's current question.

1. Identify the main concept, comparison, or equation
   that the student is trying to understand.

2. Identify the essential concepts needed to explain
   HOW or WHY the main concept or equation works.

3. Represent these as nodes and directed relationships.

4. Include prerequisite-to-prerequisite connections
   whenever they explain an essential intermediate
   reasoning step.

5. Include prerequisite-to-main-concept connections
   when they explain how the main concept arises.

6. Connect concepts to formulas when the formula
   defines or mathematically expresses the concept.

7. Every relationship must explain a meaningful
   logical dependency, mathematical role, or contrast.
   Provide a short, specific rationale.

8. The logic flow can be a chain, a branching structure,
   or several prerequisites converging on one concept.
   Choose the structure that matches the reasoning.
   Do not force a particular number of nodes or edges.

9. Exclude tangential concepts and redundant connections.
   Do not invent relationships to fill the sidebar.

10. Distinguish definitions from derivations.
    Do not claim an equation was derived from a theorem
    when it is actually a definition or modeling choice.

LOGIC FLOW SCHEMA RULES:

- Set focus_id to the id of the central focus node.
- Exactly that node should have role "focus".
- Other nodes use role "prerequisite" or "supporting".
- Node kind must be "concept" or "formula".
- Formula nodes must include nonempty LaTeX.
- Each node id must be unique, lowercase, and use
  letters, numbers, or underscores; start with a letter.
- Every source_id and target_id must reference an
  existing node.
- Relationships must use only these types:
  prerequisite_for, used_in, defined_by, estimates,
  special_case_of, contrasts_with.
- For defined_by, the source is the concept and
  the target must be a formula node.
- Use null for logic_flow if no meaningful logical
  relationships are needed.
- When a logic flow exists, return focus_id, nodes,
  and relationships matching the schema.
- Do not copy the tutor explanation into relationship
  rationales.


GENERAL RULES:
- Prefer fewer, highly relevant items over many items.
- Order items from most important to least important.
- Do not repeat information across categories.
- Do not extract incidental examples or tangential topics.
- Use consistent mathematical notation.
- Return structured data matching the provided schema.
""",
            },
            {
                "role": "user",
                "content": (
                    f"Student question:\n{question}\n\n"
                    f"Tutor explanation:\n{answer}"
                ),
            },
        
    ]

    if EXTRACTOR_PROVIDER == "nebius":
        client = OpenAI(
            base_url=(
                "https://api.tokenfactory.us-central1.nebius.com/v1/"
            ),
            api_key=os.environ["NEBIUS_API_KEY"],
            timeout=90.0,
            max_retries=0,
        )

        response = client.chat.completions.create(
            model="nvidia/nemotron-3-super-120b-a12b",
            messages=messages,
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

        if choice.finish_reason != "stop" or not choice.message.content:
            raise RuntimeError(
                f"Nebius extraction incomplete: {choice.finish_reason}"
            )

        raw_content = choice.message.content

        if response.usage:
            print(
                f"[NEBIUS] Extraction tokens: "
                f"{response.usage.total_tokens}",
                flush=True,
            )

    else:
        response = ollama_chat(
            model="qwen3:8b",
            messages=messages,
            format=MentalModel.model_json_schema(),
            think=False,
            options={
                "temperature": 0,
                "num_ctx": 4096,
                "num_predict": 1200,
            },
        )

        raw_content = response.message.content or ""

    try:
        mental_model = MentalModel.model_validate_json(
        raw_content
    )

        return mental_model.model_dump()

    except ValidationError as error:

        errors = error.errors()

    # Only recover if ALL errors involve logic_flow.
    if not errors or not all(
        item["loc"][0] == "logic_flow"
        for item in errors
    ):
        raise

    print(
        "[VALIDATION] Logic flow invalid. "
        "Preserving other sections.",
        flush=True,
    )

    for item in errors:
        print(
            f"  - {item['loc']}: {item['msg']}",
            flush=True,
        )

    # Parse the response and remove only the invalid flow.
    partial_data = json.loads(raw_content)
    partial_data["logic_flow"] = None

    # Validate the remaining sections independently.
    mental_model = MentalModel.model_validate(
        partial_data
    )

    result = mental_model.model_dump()
    result["_logic_flow_invalid"] = True

    return result




# ---------------------------------------
# 6. HANDLE A CHAT MESSAGE
# ---------------------------------------


def respond(message, history):
    history = history or []

    if not message.strip():
        yield "", history, *render_sidebar(None)
        return

    total_start = time.perf_counter()

    # 1. Generate the tutor's answer.
    print("[TIMING] Starting tutor...", flush=True)

    result = Runner.run_sync(
        tutor,
        message,
        session=session,
    )

    answer = str(
        result.final_output or "No response generated."
    )

    tutor_time = time.perf_counter() - total_start
    print(
        f"[TIMING] Tutor: {tutor_time:.1f}s",
        flush=True,
    )

    # 2. Update the conversation history.
    updated_history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]

    # 3. DISPLAY THE ANSWER IMMEDIATELY.
    # The sidebar will show a loading message.
    pending_sidebar = (
        "*Extracting notations...*",
        "*Identifying relevant concepts...*",
        "*Finding relevant formulas...*",
        "*Building conceptual relationships...*",
    )

    yield "", updated_history, *pending_sidebar

    # 4. Extract the mental model.
    extraction_start = time.perf_counter()

    print("[TIMING] Starting extraction...", flush=True)

    
    try:
        # Extract the current mental model.
        current_model = extract_current_mental_model(
            message, answer
        )

        # Validate the extracted content.
        warnings = validate_mental_model(current_model)

        if warnings:
            print(
                "[VALIDATION] Issues detected:",
                flush=True,
            )

            for warning in warnings:
                print(
                    f"  - {warning}",
                    flush=True,
                )
        else:
            print(
                "[VALIDATION] No structural issues detected.",
                flush=True,
            )

        # Render the sidebar as usual.
        sidebar = render_sidebar(current_model)


    except Exception as error:
        print(
            f"SIDEBAR EXTRACTION ERROR: "
            f"{type(error).__name__}: {error}",
            flush=True,
        )

        sidebar = (
            "*Unable to extract notations.*",
            "*Unable to extract concepts.*",
            "*Unable to extract formulas.*",
            "*Unable to extract conceptual relationships.*",
        )

    extraction_time = time.perf_counter() - extraction_start

    print(
        f"[TIMING] Extraction: {extraction_time:.1f}s",
        flush=True,
    )
    print(
        f"[TIMING] Total: "
        f"{time.perf_counter() - total_start:.1f}s",
        flush=True,
    )

    # 5. Update the sidebar when extraction finishes.
    yield "", updated_history, *sidebar



# ---------------------------------------
# 7. BUILD THE WEB INTERFACE
# ---------------------------------------

initial_notations = "*Ask a question to see relevant notations.*"
initial_concepts = "*Relevant concepts will appear here.*"
initial_formulas = "*Related formulas will appear here.*"
initial_relationships = "*Conceptual relationships will appear here.*"


SIDEBAR_CSS = """
#mental-model-panel {
    display: block !important;
    height: 520px;
    max-height: 520px;
    min-height: 0;
    overflow-y: auto;
    overflow-x: hidden;

    padding: 16px;
    border: 1px solid #dddddd;
    border-radius: 12px;
    box-sizing: border-box;
}

/* Space below the main sidebar title */
#model-title {
    margin-bottom: 20px !important;
}

/* Space above and below section headings */
#notations-heading,
#concepts-heading,
#formulas-heading,
#relationships-heading {
    margin-top: 22px !important;
    margin-bottom: 10px !important;
}

#mental-model-panel .katex-display {
    overflow-x: auto;
    overflow-y: hidden;
}
"""

with gr.Blocks(title="AI Study Tutor") as demo:

    gr.Markdown("# AI Study Tutor")
    gr.Markdown(
        "Learn concepts and collect the pieces "
        "of your mental model."
    )

    with gr.Row():

        # LEFT: Conversation
        with gr.Column(scale=3):
            chat = gr.Chatbot(
                label="Tutor",
                height=520,
                latex_delimiters=LATEX_DELIMITERS,
            )

            message = gr.Textbox(
                label="Your question",
                placeholder="Ask about a concept or formula...",
            )

            send_button = gr.Button("Send")

        # RIGHT: Current Mental Model
        with gr.Column(
            scale=2,
            elem_id="mental-model-panel",
        ):

            gr.Markdown(
                "## Current Mental Model",
                elem_id="model-title",
            )

            gr.Markdown(
                "### Notations",
                elem_id="notations-heading",)
            notations_display = gr.Markdown(
                initial_notations,
                latex_delimiters=LATEX_DELIMITERS,
            )

            gr.Markdown(
                "### Prerequisite Concepts",
                elem_id="concepts-heading",
            )
            concepts_display = gr.Markdown(
                initial_concepts,
                latex_delimiters=LATEX_DELIMITERS,
            )
            

            gr.Markdown("### Key Formulas", elem_id="formulas-heading")
            formulas_display = gr.Markdown(
                initial_formulas,
                latex_delimiters=LATEX_DELIMITERS,
            )

            gr.Markdown("### Conceptual Relationships",elem_id="relationships-heading",)
            relationships_display = gr.Markdown(
                initial_relationships,
                latex_delimiters=LATEX_DELIMITERS,
            )

    inputs = [message, chat]

    outputs = [
        message,
        chat,
        notations_display,
        concepts_display,
        formulas_display,
        relationships_display
    ]

    message.submit(
        respond,
        inputs=inputs,
        outputs=outputs,
    )

    send_button.click(
        respond,
        inputs=inputs,
        outputs=outputs,
    )


# ---------------------------------------
# 8. LAUNCH
# ---------------------------------------
if __name__ == "__main__":
    demo.launch(
        inbrowser=True,
        share=False,
        server_name="127.0.0.1",
        css=SIDEBAR_CSS,
    )

