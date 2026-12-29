from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

llm = ChatOllama(model="qwen3.5:4b", num_ctx=8192, temperature=0.0, reasoning=False)


class UserFacts(BaseModel):
    facts: list[str] = Field(default_factory=list)


extractor = llm.with_structured_output(UserFacts, method="json_schema")


def extract_facts_from_history(history: list) -> UserFacts:
    # Format the recent conversation as plain text for the extractor
    transcript = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
        for m in history[-4:]  # Last 4 messages (2 turns)
    )
    try:
        result = extractor.invoke(
            [
                SystemMessage(
                    content=(
                        "Extract durable facts about the user from the conversation below. "
                        "Ignore small talk or AI suggestions unless the user confirmed them. "
                        "Return an empty list if none are present."
                    )
                ),
                HumanMessage(content=transcript),
            ]
        )
        return result if isinstance(result, UserFacts) else UserFacts()
    except Exception:
        return UserFacts()


# --- Simple sample ---
history = [
    HumanMessage(content="I want to learn LangGraph this week."),
    AIMessage(content="Nice! Are you using Python or TypeScript?"),
    HumanMessage(content="Python, on my 16GB Mac with Ollama."),
]

print(extract_facts_from_history(history).model_dump())
# Output:
# {'facts': ['Wants to learn LangGraph', 'Uses Python', 'Uses a 16GB Mac with Ollama']}
