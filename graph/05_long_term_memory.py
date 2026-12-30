import hashlib
import sqlite3
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 1. Models & structured output schema (reused from Step 4)
# ---------------------------------------------------------------------------
chat_llm = ChatOllama(
    model="qwen3.5:4b",
    num_ctx=8192,
    temperature=0.5,
    reasoning=False,
)
extractor_llm = ChatOllama(
    model="qwen3.5:4b",
    num_ctx=8192,
    temperature=0.0,
    reasoning=False,
)


class UserFacts(BaseModel):
    facts: list[str] = Field(
        default_factory=list,
        description="Durable facts about the user (name, location, preferences, goals, tools).",
    )


chat_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a concise, helpful assistant.\n\n"
            "Long-term facts you know about this user:\n{memories}",
        ),
        MessagesPlaceholder("messages"),
    ]
)
chat_chain = chat_prompt | chat_llm

extractor_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Extract only durable, long-term facts about the user from the transcript below. "
            "Ignore small talk, greetings, and AI suggestions unless the user confirmed them. "
            "Return an empty list if none are present.",
        ),
        ("human", "{transcript}"),
    ]
)
extractor_chain = extractor_prompt | extractor_llm.with_structured_output(
    UserFacts, method="json_schema"
)


def make_memory_key(fact: str) -> str:
    """Deterministic key so identical facts deduplicate cleanly in SqliteStore."""
    normalized = fact.strip().lower()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12]


def memory_namespace(config: RunnableConfig) -> tuple[str, ...]:
    user_id = config.get("configurable", {}).get("user_id", "default_user")
    return ("users", user_id, "memories")


# ---------------------------------------------------------------------------
# 2. Graph Nodes (LangGraph injects `config` and `store` automatically!)
# ---------------------------------------------------------------------------
def chatbot_node(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
    ns = memory_namespace(config)
    items = store.search(ns, limit=20)
    memory_lines = [f"- {item.value['fact']}" for item in items if "fact" in item.value]
    memory_text = "\n".join(memory_lines) if memory_lines else "None yet."

    response = chat_chain.invoke(
        {
            "memories": memory_text,
            "messages": state["messages"],
        }
    )
    return {"messages": [response]}


def extract_memory_node(
    state: MessagesState, config: RunnableConfig, *, store: BaseStore
):
    """Automatic post-turn extraction of durable user facts into SqliteStore."""
    recent = state["messages"][-2:]
    if len(recent) < 2:
        return {}

    user_msg, ai_msg = recent[0], recent[1]
    if not isinstance(user_msg, HumanMessage) or not isinstance(ai_msg, AIMessage):
        return {}

    transcript = f"User: {user_msg.content}\nAI: {ai_msg.content}"
    try:
        extracted = extractor_chain.invoke({"transcript": transcript})
    except Exception as e:
        print(f"  [debug] Memory extraction skipped: {e}")
        return {}

    if not isinstance(extracted, UserFacts) or not extracted.facts:
        return {}

    ns = memory_namespace(config)
    saved = []
    for fact in extracted.facts:
        clean = fact.strip()
        if not clean:
            continue
        key = make_memory_key(clean)
        if store.get(ns, key) is None:
            store.put(ns, key, {"fact": clean})
            saved.append(clean)

    if saved:
        print(f"  [store] Saved {len(saved)} new fact(s): {saved}")
    return {}


# ---------------------------------------------------------------------------
# 3. Build graph: START -> chatbot -> extract_memory -> END
# ---------------------------------------------------------------------------
builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot_node)
builder.add_node("extract_memory", extract_memory_node)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", "extract_memory")
builder.add_edge("extract_memory", END)

BASE_DIR = Path(__file__).parent.resolve()
CHECKPOINT_DB = BASE_DIR / "langgraph_checkpoints.db"
STORE_DB = BASE_DIR / "langgraph_store.db"


def main():
    checkpoint_conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    store_conn = sqlite3.connect(
        STORE_DB, check_same_thread=False, isolation_level=None
    )
    checkpointer = SqliteSaver(checkpoint_conn)
    checkpointer.setup()
    store = SqliteStore(store_conn)
    store.setup()  # Creates the store table if it doesn't exist yet

    # Compile with BOTH checkpointer (short-term) AND store (long-term)
    app = builder.compile(checkpointer=checkpointer, store=store)

    print("--- Graph Mermaid Diagram ---")
    print(app.get_graph().draw_mermaid())
    print("-----------------------------\n")

    user_id = "default_user"
    thread_id = uuid.uuid4().hex[:8]
    print(f"Long-term memory graph ready! User: {user_id} | Thread: {thread_id}")
    print("Commands: /new, /memories, /forget <key>, exit\n")

    while True:
        user_input = input(f"[{thread_id}] You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        ns = ("users", user_id, "memories")

        if user_input == "/new":
            thread_id = uuid.uuid4().hex[:8]
            print(f"Started new thread: {thread_id}\n")
            continue

        if user_input == "/memories":
            items = store.search(ns, limit=50)
            if not items:
                print("No long-term memories stored yet.\n")
            else:
                for item in items:
                    print(f"  [{item.key}] {item.value['fact']}")
                print()
            continue

        if user_input.startswith("/forget "):
            key = user_input.split(maxsplit=1)[1].strip()
            store.delete(ns, key)
            print(f"Deleted memory [{key}] (if it existed).\n")
            continue

        config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
        result = app.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )
        print(f"AI: {result['messages'][-1].content}\n")

    checkpoint_conn.close()
    store_conn.close()


if __name__ == "__main__":
    main()
