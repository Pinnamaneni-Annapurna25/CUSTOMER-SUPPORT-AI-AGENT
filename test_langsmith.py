import os
from dotenv import load_dotenv

load_dotenv(".env", override=True)

# Remove conflicting project configuration
os.environ.pop("LANGSMITH_PROJECT", None)

from langsmith import Client, traceable

client = Client()

print("Tracing:", os.getenv("LANGSMITH_TRACING"))
print("API Key loaded:", bool(os.getenv("LANGSMITH_API_KEY")))
print("Agent ID:", os.getenv("LANGSMITH_AGENT_ID"))
print("Environment:", os.getenv("LANGSMITH_AGENT_ENVIRONMENT"))

@traceable(name="Customer Support Test", client=client)
def test_agent(question):
    return "Your order has been shipped."

result = test_agent("Where is my order A1001?")

print("Response:", result)

client.flush()

print("Trace test finished. Check LangSmith dashboard.")