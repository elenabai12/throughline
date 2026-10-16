
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Load the API key from our local .env file.
load_dotenv(Path(__file__).with_name(".env"))

client = OpenAI(
    base_url="https://api.tokenfactory.us-central1.nebius.com/v1/",
    api_key=os.environ["NEBIUS_API_KEY"],
    timeout=60.0,
)

print("Connecting to Nemotron 3 Super...")

response = client.chat.completions.create(
    model="nvidia/nemotron-3-super-120b-a12b",
    messages=[
        {
            "role": "user",
            "content": "In one sentence, explain what true error means in machine learning.",
        }
    ],
    max_tokens=512,
)

print("\nMODEL RESPONSE:")
print(response.choices[0].message.content)

if response.usage:
    print("\nTOTAL TOKENS:", response.usage.total_tokens)
