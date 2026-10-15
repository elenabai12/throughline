
from agents import (
    Agent,
    Runner,
    SQLiteSession,
    OpenAIChatCompletionsModel,
    set_tracing_disabled,
)
from openai import AsyncOpenAI

# Keep SDK tracing from sending data to OpenAI.
set_tracing_disabled(True)

# Connect to Ollama running on your Mac.
# "ollama" is a placeholder key, not a paid API key.
local_client = AsyncOpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

# Define the model running locally.
local_model = OpenAIChatCompletionsModel(
    model="qwen3:8b",
    openai_client=local_client,
)

# Create your tutoring agent.
tutor = Agent(
    name="Study Tutor",
    instructions=(
        "You are a friendly AI tutor. "
        "Explain concepts in simple language, "
        "give examples, and ask questions to check understanding."
        "Remember the context of the conversation."
    ),
    model=local_model,
)

# Create a session to maintain conversation history.
session = SQLiteSession("tutor_chat")

print("Welcome to your AI Tutor!")
print("Type /bye to end the conversation.")

# Keep chatting until the user decides to exit.
while True:
    question = input("\nYou: ").strip()

    if question.lower() in ["/bye", "exit", "quit"]:
        print("Goodbye!")
        break

    if not question:
        continue

    result = Runner.run_sync(
        tutor,
        question,
        session = SQLiteSession("tutor_chat", "tutor_history.db"),
    )

    print("\nTutor:", result.final_output)
