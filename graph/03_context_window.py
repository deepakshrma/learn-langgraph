import sqlite3
import uuid
from pathlib import Path

from langchain_core.messages import (
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    trim_messages,
)
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph

# 1. Reuse the same local Ollama model
llm = ChatOllama(
    model="qwen3.5:4b",
    num_ctx=8192,
    temperature=0.7,
    reasoning=False,
)


# 2. Custom State extending MessagesState with a persistent `summary` field
class State(MessagesState):
    summary: str


# Fast approximate token counter (reused from Step 3)
def approx_token_counter(messages) -> int:
    return max(1, sum(len(str(m.content)) for m in messages) // 4)


# Small thresholds so you can see summarization trigger quickly
MAX_MESSAGES_BEFORE_SUMMARY = 6  # Trigger when > 6 messages (3+ turns)
KEEP_RECENT_MESSAGES = 2  # Keep latest 2 messages verbatim
MAX_CONTEXT_TOKENS = 2000


# 3. Node 1: Chatbot (trims messages & injects state["summary"])
def chatbot_node(state: State):
    summary = state.get("summary", "")
    system_text = "You are a concise, helpful assistant."
    if summary:
        system_text += f"\n\nSummary of earlier conversation:\n{summary}"

    trimmed = trim_messages(
        state["messages"],
        strategy="last",
        max_tokens=MAX_CONTEXT_TOKENS,
        token_counter=approx_token_counter,
        include_system=False,
        start_on="human",
        allow_partial=False,
    )

    messages = [SystemMessage(content=system_text)] + trimmed
    response = llm.invoke(messages)
    return {"messages": [response]}


# 4. Node 2: Summarize old messages & delete them with RemoveMessage
def summarize_node(state: State):
    messages = state["messages"]
    existing_summary = state.get("summary", "")

    # Slice safely at a HumanMessage boundary so tool pairs won't split (Step 10+)
    cut_index = len(messages) - KEEP_RECENT_MESSAGES
    while cut_index > 0 and not isinstance(messages[cut_index], HumanMessage):
        cut_index -= 1

    old_messages = messages[:cut_index]
    if not old_messages:
        return {}

    transcript = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
        for m in old_messages
    )

    if existing_summary:
        prompt = (
            f"Current summary:\n{existing_summary}\n\n"
            f"Extend this summary by incorporating the new conversation lines below. "
            f"Keep key facts, names, goals, and decisions (2-4 sentences):\n\n{transcript}"
        )
    else:
        prompt = (
            f"Create a concise summary (2-4 sentences) of the conversation below. "
            f"Keep key facts, names, goals, and decisions:\n\n{transcript}"
        )

    new_summary = llm.invoke(prompt).content.strip()

    # Delete old messages from checkpointed state
    delete_messages = [RemoveMessage(id=m.id) for m in old_messages]
    return {"summary": new_summary, "messages": delete_messages}


# 5. Conditional router: decide whether to summarize or stop
def should_summarize(state: State) -> str:
    if len(state["messages"]) > MAX_MESSAGES_BEFORE_SUMMARY:
        return "summarize"
    return END


# 6. Build the graph
builder = StateGraph(State)
builder.add_node("chatbot", chatbot_node)
builder.add_node("summarize", summarize_node)

builder.add_edge(START, "chatbot")
builder.add_conditional_edges(
    "chatbot",
    should_summarize,
    {"summarize": "summarize", END: END},
)
builder.add_edge("summarize", END)

DB_PATH = Path(__file__).parent.resolve() / "langgraph_context.db"


def main():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    app = builder.compile(checkpointer=SqliteSaver(conn))

    print("--- Graph Mermaid Diagram ---")
    print(app.get_graph().draw_mermaid())
    print("-----------------------------\n")

    thread_id = uuid.uuid4().hex[:8]
    print(f"Context-window graph ready! Thread: {thread_id}")
    print("Commands: /state, /new, exit\n")

    while True:
        user_input = input(f"[{thread_id}] You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if user_input == "/new":
            thread_id = uuid.uuid4().hex[:8]
            print(f"Started new thread: {thread_id}\n")
            continue

        config = {"configurable": {"thread_id": thread_id}}

        if user_input == "/state":
            snap = app.get_state(config)
            msgs = snap.values.get("messages", [])
            summary = snap.values.get("summary", "")
            print(f"  msgs kept : {len(msgs)}")
            print(f"  summary   : {summary or '(empty)'}\n")
            continue

        result = app.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )

        print(f"AI: {result['messages'][-1].content}")
        print(
            f"[debug] msgs={len(result['messages'])}, "
            f"has_summary={bool(result.get('summary'))}\n"
        )

    conn.close()


if __name__ == "__main__":
    main()
