# ThroughLine

An AI study tutor that helps learners build a **structured mental model** of machine learning concepts. As you ask questions, the tutor explains in conversation while a side panel collects the pieces of your understanding: the notation, the underlying concepts, and how they relate.

It runs **locally**, with [Ollama](https://ollama.com) and Qwen3. No API key or account is needed, and nothing leaves your machine.

![ThroughLine: tutor conversation on the left, "Your Mental Model" panel on the right](docs/screenshot.png)

## Why

Chat tutors give good explanations that are gone once the conversation scrolls. ThroughLine extracts a compact, structured model from each exchange (symbols with their meanings, concepts, formulas, and the relationships between them) so a learner can see what they have built up so far. The project is part of my research on how AI can better facilitate learning.

## How it works

- **Tutor:** a conversational agent built with the OpenAI Agents SDK, pointed at a local Qwen3 model, with conversation history kept in SQLite.
- **Extractor:** after each answer, a second call pulls out a schema-validated mental model (notations, concepts, formulas).
- **Validation:** `mental_model_validation.py` checks the extracted model for structural and mathematical consistency problems.
- **Phase 2:** `phase2_*.py` and `app_canonical.py` add a canonical representation of concept relationships and render it in the sidebar, including a **dependency graph** (`phase2_graph.py`): prerequisites on the left, what they build toward on the right, with typed, labelled arrows. It is plain inline SVG with no extra dependencies. Run `python app_canonical.py` to see it.
- **Evaluation:** `evaluation/` holds a small manual benchmark (ten fixed introductory ML questions) and a diagnostics guide. It is a manual checklist, not an automated judge and not a claim of measured learning gains.

## Run it

You need a recent Python 3 (3.10+ recommended) and [Ollama](https://ollama.com/download).

```bash
# 1. Get the model
ollama pull qwen3:8b

# 2. Install dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Start the app (Ollama must be running)
python app.py             # tutor + mental-model sidebar, http://127.0.0.1:7860
python app_canonical.py   # experimental canonical-representation version, port 7861
```

`main.py` is a minimal command-line version of the tutor.

Run the tests with `python -m unittest`.

## Optional: a hosted model

By default everything uses Ollama. If you would rather use a hosted model, the app can call [Nebius Token Factory](https://nebius.com). Copy `.env.example` to `.env`, add **your own** key, and set the provider variables. Usage is billed to your own account.

## Status

A research prototype, still being developed. Expect rough edges.
