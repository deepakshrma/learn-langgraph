from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, trim_messages

# 1. Initialize the local Ollama model
llm = ChatOllama(
    model="qwen3.5:4b",
    num_ctx=8192,
    temperature=0.7,
    reasoning=False,
)


# 2. Fast approximate token counter (avoids slow Ollama token-counting calls)
def approx_token_counter(messages) -> int:
    total_chars = sum(len(str(m.content)) for m in messages)
    return max(1, total_chars // 4)


# 3. Prompt template now includes {summary} alongside {profile}
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a concise, helpful assistant.\n\n"
            "User profile:\n{profile}\n\n"
            "Summary of earlier conversation:\n{summary}",
        ),
        MessagesPlaceholder("history"),
        ("human", "{input}"),
    ]
)

user_profile = (
    "- Name: Deepak\n"
    "- Location: Singapore\n"
    "- Goal: Learning LangChain and LangGraph using local Ollama models."
)


# 4. Rolling summary helper
def summarize_oldest_messages(
    existing_summary: str, messages_to_summarize: list
) -> str:
    conversation_text = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
        for m in messages_to_summarize
    )
    summary_prompt = (
        "Update the running summary of this conversation by incorporating the new lines below. "
        "Keep key facts, names, goals, and decisions. Be concise (2-4 sentences).\n\n"
        f"Existing summary:\n{existing_summary or 'None yet.'}\n\n"
        f"New lines to add:\n{conversation_text}\n\n"
        "Updated summary:"
    )
    response = llm.invoke(summary_prompt)
    return response.content.strip()


# Small thresholds so you can test summarization quickly
MAX_HISTORY_MESSAGES = 6  # Trigger summary when history exceeds 6 messages (3 turns)
KEEP_RECENT_MESSAGES = 2  # Keep the latest 2 messages (1 turn) verbatim
MAX_CONTEXT_TOKENS = 2000  # Hard token budget for trimmed history

history = []
summary = ""

print("Chat started! Type 'exit' or 'quit' to stop.\n")

while True:
    user_input = input("You: ").strip()

    if not user_input:
        continue
    if user_input.lower() in {"exit", "quit"}:
        print("Goodbye!")
        break

    # 5. Trim history to stay within our token budget
    trimmed_history = trim_messages(
        history,
        strategy="last",
        max_tokens=MAX_CONTEXT_TOKENS,
        token_counter=approx_token_counter,
        include_system=True,
        start_on="human",
        allow_partial=False,
    )

    # 6. Format prompt and stream reply
    formatted_messages = prompt.invoke(
        {
            "profile": user_profile,
            "summary": summary or "None yet.",
            "history": trimmed_history,
            "input": user_input,
        }
    )

    print("AI: ", end="", flush=True)
    full_response = ""
    for chunk in llm.stream(formatted_messages):
        token = chunk.content
        print(token, end="", flush=True)
        full_response += token
    print()

    # 7. Append the new turn to history
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=full_response))

    # 8. If history grows too long, summarize the oldest messages and drop them
    if len(history) > MAX_HISTORY_MESSAGES:
        old_messages = history[:-KEEP_RECENT_MESSAGES]
        print("\n[debug] Summarizing oldest messages...")
        summary = summarize_oldest_messages(summary, old_messages)
        history = history[-KEEP_RECENT_MESSAGES:]
        print(f"[debug] New summary: {summary}")

    print(
        f"[debug] len(history)={len(history)}, "
        f"~tokens(history)={approx_token_counter(history)}, "
        f"has_summary={bool(summary)}\n"
    )
