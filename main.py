import hashlib
import json
import sqlite3
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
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
# 1. Paths & helpers
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.resolve()
NOTES_DIR = BASE_DIR / "notes"
NOTES_DIR.mkdir(exist_ok=True)

INDEX_HTML = BASE_DIR / "index.html"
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


def memory_namespace(user_id: str) -> tuple[str, ...]:
    return ("users", user_id, "memories")


# ---------------------------------------------------------------------------
# 2. Tools (including HITL interrupt() on delete_note)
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
# 4. Graph Nodes & Compilation
# ---------------------------------------------------------------------------
def agent_node(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
    user_id = config.get("configurable", {}).get("user_id", "default_user")
    items = store.search(memory_namespace(user_id), limit=20)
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
    response = agent_chain.invoke({"memories": memory_text, "messages": trimmed})
    return {"messages": [response]}


def extract_memory_node(
    state: MessagesState, config: RunnableConfig, *, store: BaseStore
):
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

    user_id = config.get("configurable", {}).get("user_id", "default_user")
    ns = memory_namespace(user_id)
    for fact in extracted.facts:
        clean = fact.strip()
        if clean:
            key = make_memory_key(clean)
            if store.get(ns, key) is None:
                store.put(ns, key, {"fact": clean})
    return {}


def route_after_agent(state: MessagesState) -> str:
    if tools_condition(state) == "tools":
        return "tools"
    return "extract_memory"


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
# 5. FastAPI Lifespan, Router & Request Models
# ---------------------------------------------------------------------------
state_ctx: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    
    checkpoint_conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    store_conn = sqlite3.connect(
        STORE_DB, check_same_thread=False, isolation_level=None
    )

    checkpointer = SqliteSaver(checkpoint_conn)
    checkpointer.setup()

    store = SqliteStore(store_conn)
    store.setup()

    state_ctx["ckpt_conn"] = checkpoint_conn
    state_ctx["store_conn"] = store_conn
    state_ctx["store"] = store
    state_ctx["graph"] = builder.compile(checkpointer=checkpointer, store=store)
    
    try:
        yield
    finally:
        checkpoint_conn.close()
        store_conn.close()


app = FastAPI(title="Local LangGraph Assistant", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter(prefix="/api")


class ChatRequest(BaseModel):
    message: str
    thread_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    user_id: str = "default_user"


class ResumeRequest(BaseModel):
    thread_id: str
    approved: bool | str
    user_id: str = "default_user"


class MemoryRequest(BaseModel):
    fact: str
    user_id: str = "default_user"


def sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def stream_graph_events(graph_input, config: dict):
    graph = state_ctx["graph"]
    for chunk, metadata in graph.stream(
        graph_input,
        config=config,
        stream_mode="messages",
    ):
        node = metadata.get("langgraph_node")
        if node == "agent" and isinstance(chunk, AIMessageChunk):
            if chunk.content:
                yield sse_event("token", {"content": chunk.content})
            if chunk.tool_calls:
                for tc in chunk.tool_calls:
                    if tc.get("name"):
                        yield sse_event(
                            "tool_call",
                            {"name": tc["name"], "args": tc.get("args", {})},
                        )
        elif node == "tools" and chunk.content:
            yield sse_event("tool_result", {"content": str(chunk.content)})

    # Check if paused at HITL interrupt()
    snap = graph.get_state(config)
    pending = [intr for task in snap.tasks for intr in getattr(task, "interrupts", ())]
    if pending:
        yield sse_event("interrupt", pending[0].value)
    else:
        yield sse_event("done", {"thread_id": config["configurable"]["thread_id"]})


# --- API Routes ---
@router.post("/chat")
def chat(req: ChatRequest):
    config = {
        "configurable": {"thread_id": req.thread_id, "user_id": req.user_id},
        "recursion_limit": 12,
    }
    return StreamingResponse(
        stream_graph_events({"messages": [HumanMessage(content=req.message)]}, config),
        media_type="text/event-stream",
    )


@router.post("/resume")
def resume(req: ResumeRequest):
    config = {
        "configurable": {"thread_id": req.thread_id, "user_id": req.user_id},
        "recursion_limit": 12,
    }
    answer = "y" if req.approved in (True, "y", "yes", "Y") else "n"
    return StreamingResponse(
        stream_graph_events(Command(resume=answer), config),
        media_type="text/event-stream",
    )


@router.get("/threads")
def list_threads():
    cur = state_ctx["ckpt_conn"].execute(
        "SELECT DISTINCT thread_id FROM checkpoints ORDER BY thread_id"
    )
    return {"threads": [row[0] for row in cur.fetchall()]}


@router.get("/memories")
def list_memories(user_id: str = "default_user"):
    store: BaseStore = state_ctx["store"]
    items = store.search(memory_namespace(user_id), limit=50)
    return {
        "memories": [{"key": it.key, "fact": it.value.get("fact", "")} for it in items]
    }


@router.post("/memories")
def add_memory(req: MemoryRequest):
    clean = req.fact.strip()
    if not clean:
        raise HTTPException(status_code=400, detail="fact cannot be empty")
    store: BaseStore = state_ctx["store"]
    key = make_memory_key(clean)
    store.put(memory_namespace(req.user_id), key, {"fact": clean})
    return {"key": key, "fact": clean}


@router.delete("/memories/{key}")
def delete_memory(key: str, user_id: str = "default_user"):
    store: BaseStore = state_ctx["store"]
    store.delete(memory_namespace(user_id), key)
    return {"deleted": key}


app.include_router(router)


# --- Host single-file index.html ---
@app.get("/")
def serve_index():
    if not INDEX_HTML.exists():
        raise HTTPException(
            status_code=404, detail="index.html not found next to 06_app.py"
        )
    return FileResponse(INDEX_HTML)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
