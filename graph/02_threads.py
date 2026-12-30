import sqlite3
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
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

SYSTEM_PROMPT = SystemMessage(content="You are a concise, helpful assistant.")


# 2. Define the graph node
def chatbot_node(state: MessagesState):
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


# 3. Build the graph (no compile yet)
builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot_node)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# 4. Attach SqliteSaver checkpointer
DB_PATH = Path(__file__).parent.resolve() / "langgraph_threads.db"


def list_threads(conn: sqlite3.Connection) -> list[str]:
    """Read distinct thread_ids directly from LangGraph's checkpoints table."""
    cur = conn.execute("SELECT DISTINCT thread_id FROM checkpoints ORDER BY thread_id")
    return [row[0] for row in cur.fetchall()]


def main():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    # Compile WITH the checkpointer
    app = builder.compile(checkpointer=checkpointer)

    thread_id = uuid.uuid4().hex[:8]
    print(f"LangGraph Threads ready! Active thread: {thread_id}")
    print("Commands: /new, /threads, /switch <id>, /history, exit\n")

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

        if user_input == "/threads":
            threads = list_threads(conn)
            if not threads:
                print("No saved threads yet.\n")
            else:
                for tid in threads:
                    marker = " (active)" if tid == thread_id else ""
                    print(f"  - {tid}{marker}")
                print()
            continue

        if user_input.startswith("/switch "):
            thread_id = user_input.split(maxsplit=1)[1].strip()
            config = {"configurable": {"thread_id": thread_id}}
            snap = app.get_state(config)
            count = len(snap.values.get("messages", [])) if snap.values else 0
            print(f"Switched to {thread_id} ({count} messages in checkpoint).\n")
            continue

        if user_input == "/history":
            config = {"configurable": {"thread_id": thread_id}}
            print(f"Checkpoints for thread {thread_id}:")
            for i, snap in enumerate(app.get_state_history(config)):
                msgs = snap.values.get("messages", [])
                cid = snap.config["configurable"].get("checkpoint_id", "")[:8]
                print(f"  [{i}] id={cid} | msgs={len(msgs)} | next={snap.next}")
            print()
            continue

        # Normal chat turn: only pass the NEW message!
        config = {"configurable": {"thread_id": thread_id}}
        result = app.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )

        print(f"AI: {result['messages'][-1].content}")
        print(f"[debug] total msgs in thread = {len(result['messages'])}\n")

    conn.close()


if __name__ == "__main__":
    main()
