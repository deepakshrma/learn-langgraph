from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

# 1. Initialize the local Ollama model (temperature=0.0 for deterministic JSON)
llm = ChatOllama(
    model="qwen3.5:4b",
    num_ctx=8192,
    temperature=0.0,
    reasoning=False,
)


# 2. Define the Pydantic schema for extracted long-term user facts
class UserFacts(BaseModel):
    facts: list[str] = Field(
        default_factory=list,
        description=(
            "Durable, reusable facts about the user (name, location, preferences, "
            "goals, tech stack, habits). Return an empty list if none are present."
        ),
    )


# 3. Bind the schema using Ollama's native JSON schema mode
extractor = llm.with_structured_output(UserFacts, method="json_schema")

SYSTEM_PROMPT = (
    "Extract only durable, long-term facts about the user from their message. "
    "Ignore temporary greetings, one-off questions, or small talk. "
    "If there are no durable facts, return an empty list."
)


def extract_facts(user_text: str) -> UserFacts:
    try:
        result = extractor.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_text),
            ]
        )
        if isinstance(result, UserFacts):
            return result
        return UserFacts(facts=[])
    except Exception as e:
        print(f"[debug] Extraction failed: {e}")
        return UserFacts(facts=[])


# 4. Run quick automated tests first
sample_messages = [
    "I live in Singapore and prefer TypeScript over Java.",
    "What's the weather like today?",
    "My name is Deepak and I'm building a local finance app with Python and React.",
]

print("--- Running sample tests ---")
for msg in sample_messages:
    extracted = extract_facts(msg)
    print(f"Input : {msg}")
    print(f"Output: {extracted.model_dump()}\n")

# 5. Interactive test loop
print("--- Interactive mode (type 'exit' or 'quit' to stop) ---\n")
while True:
    user_input = input("You: ").strip()
    if not user_input:
        continue
    if user_input.lower() in {"exit", "quit"}:
        print("Goodbye!")
        break

    extracted = extract_facts(user_input)
    print(f"Extracted facts ({len(extracted.facts)}): {extracted.facts}\n")
