import hashlib
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    trim_messages,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 1. Sandboxed directories & helpers
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.resolve()
NOTES_DIR = BASE_DIR / "notes"
NOTES_DIR.mkdir(exist_ok=True)

CHECKPOINT_DB = BASE_DIR / "langgraph_checkpoints.db"
STORE_DB = BASE_DIR / "langgraph_store.db"


def safe_path(base: Path, filename: str) -> Path:
    target = (base / filename).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Access denied: '{filename}' is outside {base.name}/")
    return target


def approx_token_counter(messages) -> int:
    return max(1, sum(len(str(m.content)) for m in messages) // 4)


def make_memory_key(fact: str) -> str:
    return hashlib.sha1(fact.strip().lower().encode("utf-8")).hexdigest()[:12]


def memory_namespace(config: RunnableConfig) -> tuple[str, ...]:
    user_id = config.get("configurable", {}).get("user_id", "default_user")
    return ("users", user_id, "memories")


# ---------------------------------------------------------------------------
# 2. Tools (including Human-in-the-Loop interrupt() on delete_note)
# ---------------------------------------------------------------------------
@tool
def get_current_time() -> str:
    """Return the current local date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def save_note(filename: str, content: str) -> str:
    """Save text content to a file inside the local notes/ folder."""
    path = safe_path(NOTES_DIR, filename)
    path.write_text(content, encoding="utf-8")
    return f"Saved note to notes/{path.name}"


@tool
def read_note(filename: str) -> str:
    """Read a text file from the local notes/ folder."""
    path = safe_path(NOTES_DIR, filename)
    if not path.exists():
        return f"Note 'notes/{filename}' does not exist."
    return path.read_text(encoding="utf-8")


@tool
def delete_note(filename: str) -> str:
    """Permanently delete a note from notes/. Requires human approval."""
    path = safe_path(NOTES_DIR, filename)
    if not path.exists():
        return f"Note 'notes/{filename}' does not exist."

    # Pause graph execution and ask the user for confirmation!
    approved = interrupt(
        {
            "action": "delete_note",
            "filename": path.name,
            "question": f"Delete notes/{path.name}? (y/n): ",
        }
    )

    if str(approved).strip().lower() in {"y", "yes"}:
        path.unlink()
        return f"Deleted notes/{path.name}"
    return f"Cancelled deletion of notes/{path.name}"


tools = [get_current_time, save_note, read_note, delete_note]

# ---------------------------------------------------------------------------
# 3. Models & LCEL chains
# ---------------------------------------------------------------------------
chat_llm = ChatOllama(
    model="qwen3.5:4b",
    num_ctx=8192,
    temperature=0.3,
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


agent_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a concise, helpful local assistant with tools for time and notes.\n\n"
            "Long-term facts about this user:\n{memories}",
        ),
        MessagesPlaceholder("messages"),
    ]
)
agent_chain = agent_prompt | chat_llm.bind_tools(tools)

extractor_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Extract only durable, long-term facts about the user from the transcript below. "
            "Return an empty list if none are present.",
        ),
        ("human", "{transcript}"),
    ]
)
extractor_chain = extractor_prompt | extractor_llm.with_structured_output(
    UserFacts, method="json_schema"
)


# ---------------------------------------------------------------------------
# 4. Graph Nodes
# ---------------------------------------------------------------------------
def agent_node(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
    ns = memory_namespace(config)
    items = store.search(ns, limit=20)
    memory_text = "\n".join(f"- {it.value['fact']}" for it in items) or "None yet."

    trimmed = trim_messages(
        state["messages"],
        strategy="last",
        max_tokens=3000,
        token_counter=approx_token_counter,
        include_system=False,
        start_on="human",
        allow_partial=False,
    )

    response = agent_chain.invoke(
        {
            "memories": memory_text,
            "messages": trimmed,
        }
    )
    return {"messages": [response]}


def extract_memory_node(
    state: MessagesState, config: RunnableConfig, *, store: BaseStore
):
    """Lightweight post-turn memory extraction (runs only on final text replies)."""
    # Find the latest human/AI pair
    last_ai = state["messages"][-1] if state["messages"] else None
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    if not last_human or not isinstance(last_ai, AIMessage) or not last_ai.content:
        return {}

    transcript = f"User: {last_human.content}\nAI: {last_ai.content}"
    try:
        extracted = extractor_chain.invoke({"transcript": transcript})
    except Exception:
        return {}

    if not isinstance(extracted, UserFacts) or not extracted.facts:
        return {}

    ns = memory_namespace(config)
    for fact in extracted.facts:
        clean = fact.strip()
        if clean:
            key = make_memory_key(clean)
            if store.get(ns, key) is None:
                store.put(ns, key, {"fact": clean})
    return {}


def route_after_agent(state: MessagesState) -> str:
    """If the model asked for tools, go to ToolNode; otherwise extract memory and finish."""
    if tools_condition(state) == "tools":
        return "tools"
    return "extract_memory"


# ---------------------------------------------------------------------------
# 5. Build the complete graph
# ---------------------------------------------------------------------------
builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))
builder.add_node("extract_memory", extract_memory_node)

builder.add_edge(START, "agent")
builder.add_conditional_edges(
    "agent",
    route_after_agent,
    {"tools": "tools", "extract_memory": "extract_memory"},
)
builder.add_edge("tools", "agent")
builder.add_edge("extract_memory", END)


# ---------------------------------------------------------------------------
# 6. Helper to stream one execution (or resume after HITL interrupt)
# ---------------------------------------------------------------------------
def run_with_streaming(app, graph_input, config: dict):
    """Stream tokens live, and handle Human-in-the-Loop interrupts cleanly."""
    current_input = graph_input

    while True:
        printed_header = False
        for chunk, metadata in app.stream(
            current_input,
            config=config,
            stream_mode="messages",
        ):
            # Only stream tokens emitted by the main 'agent' node (hide extractor JSON)
            if metadata.get("langgraph_node") == "agent" and isinstance(
                chunk, AIMessageChunk
            ):
                if chunk.content:
                    if not printed_header:
                        print("AI: ", end="", flush=True)
                        printed_header = True
                    print(chunk.content, end="", flush=True)
                if chunk.tool_calls:
                    for tc in chunk.tool_calls:
                        if tc.get("name"):
                            print(f"\n  [tool] {tc['name']}({tc.get('args', {})})")
        if printed_header:
            print()

        # Check if the graph paused at an interrupt()
        snap = app.get_state(config)
        if not snap.next:
            break

        # Grab the pending interrupt payload from tasks
        pending_interrupts = [
            intr for task in snap.tasks for intr in getattr(task, "interrupts", ())
        ]
        if not pending_interrupts:
            break

        payload = pending_interrupts[0].value
        question = payload.get("question", "Approve action? (y/n): ")
        answer = input(f"\n[APPROVAL REQUIRED] {question}").strip()

        # Resume the paused graph from the exact interrupt point!
        current_input = Command(resume=answer)


# ---------------------------------------------------------------------------
# 7. CLI Entrypoint
# ---------------------------------------------------------------------------
def main():
    ckpt_conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    store_conn = sqlite3.connect(STORE_DB, check_same_thread=False)

    checkpointer = SqliteSaver(ckpt_conn)
    store = SqliteStore(store_conn)
    store.setup()

    app = builder.compile(checkpointer=checkpointer, store=store)

    print("--- Final Graph Mermaid Diagram ---")
    print(app.get_graph().draw_mermaid())
    print("-----------------------------------\n")

    user_id = "default_user"
    thread_id = uuid.uuid4().hex[:8]
    print(f"Local Assistant ready! User: {user_id} | Thread: {thread_id}")
    print("Commands: /new, /memories, exit\n")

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

        if user_input == "/memories":
            items = store.search(("users", user_id, "memories"), limit=50)
            if not items:
                print("No long-term memories stored yet.\n")
            else:
                for it in items:
                    print(f"  [{it.key}] {it.value['fact']}")
                print()
            continue

        config = {
            "configurable": {"thread_id": thread_id, "user_id": user_id},
            "recursion_limit": 12,
        }
        run_with_streaming(
            app, {"messages": [HumanMessage(content=user_input)]}, config
        )
        print()

    ckpt_conn.close()
    store_conn.close()


if __name__ == "__main__":
    main()
