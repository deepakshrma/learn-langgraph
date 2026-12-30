import ast
import operator
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 1. Paths & SQLite setup
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.resolve()
DB_PATH = BASE_DIR / "chat_app.db"
NOTES_DIR = BASE_DIR / "notes"
NOTES_DIR.mkdir(exist_ok=True)

USER_ID = "default_user"


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            fact TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(user_id, fact)
        )
    """)
    conn.commit()
    return conn


def save_message(conn: sqlite3.Connection, thread_id: str, role: str, content: str):
    conn.execute(
        "INSERT INTO messages (thread_id, role, content, created_at) VALUES (?, ?, ?, ?)",
        (thread_id, role, content, datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit()


def load_thread_messages(conn: sqlite3.Connection, thread_id: str) -> list:
    rows = conn.execute(
        "SELECT role, content FROM messages WHERE thread_id = ? ORDER BY id ASC",
        (thread_id,),
    ).fetchall()
    result = []
    for role, content in rows:
        if role == "human":
            result.append(HumanMessage(content=content))
        elif role == "ai":
            result.append(AIMessage(content=content))
    return result


def list_threads(conn: sqlite3.Connection) -> list[tuple]:
    return conn.execute("""
        SELECT thread_id, COUNT(*), MAX(created_at)
        FROM messages
        GROUP BY thread_id
        ORDER BY MAX(created_at) DESC
    """).fetchall()


def load_memories(conn: sqlite3.Connection, user_id: str) -> list[tuple[int, str]]:
    return conn.execute(
        "SELECT id, fact FROM memories WHERE user_id = ? ORDER BY id ASC",
        (user_id,),
    ).fetchall()


def save_memories(conn: sqlite3.Connection, user_id: str, facts: list[str]) -> int:
    added = 0
    now = datetime.now().isoformat(timespec="seconds")
    for fact in facts:
        clean = fact.strip()
        if not clean:
            continue
        cur = conn.execute(
            "INSERT OR IGNORE INTO memories (user_id, fact, created_at) VALUES (?, ?, ?)",
            (user_id, clean, now),
        )
        added += cur.rowcount
    conn.commit()
    return added


def forget_memory(conn: sqlite3.Connection, user_id: str, memory_id: int) -> bool:
    cur = conn.execute(
        "DELETE FROM memories WHERE user_id = ? AND id = ?",
        (user_id, memory_id),
    )
    conn.commit()
    return cur.rowcount > 0


# ---------------------------------------------------------------------------
# 2. Local tools (reused from Step 5)
# ---------------------------------------------------------------------------
def safe_path(base: Path, filename: str) -> Path:
    target = (base / filename).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Access denied: '{filename}' is outside {base.name}/")
    return target


@tool
def get_current_time() -> str:
    """Return the current local date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def calculate(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression (e.g. '12 * (5 + 3)')."""
    allowed_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in allowed_ops:
            return allowed_ops[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_ops:
            return allowed_ops[type(node.op)](_eval(node.operand))
        raise ValueError("Unsupported math expression")

    return str(_eval(ast.parse(expression, mode="eval").body))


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


tools = [get_current_time, calculate, save_note, read_note]
tool_map = {t.name: t for t in tools}

# ---------------------------------------------------------------------------
# 3. Models & LCEL chains (using |)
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


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a concise, helpful assistant with local tools.\n\n"
            "Long-term facts you know about the user:\n{memories}",
        ),
        MessagesPlaceholder("history"),
    ]
)

# LCEL chains using |
agent_chain = prompt | chat_llm.bind_tools(tools)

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


def approx_token_counter(messages) -> int:
    return max(1, sum(len(str(m.content)) for m in messages) // 4)


def extract_facts(user_text: str, ai_text: str) -> list[str]:
    transcript = f"User: {user_text}\nAI: {ai_text}"
    try:
        res = extractor_chain.invoke({"transcript": transcript})
        return res.facts if isinstance(res, UserFacts) else []
    except Exception as e:
        print(f"  [debug] Memory extraction skipped: {e}")
        return []


# ---------------------------------------------------------------------------
# 4. Run one turn (trim context -> manual tool loop)
# ---------------------------------------------------------------------------
def run_turn(history: list, memory_text: str, max_steps: int = 5) -> str:
    trimmed = trim_messages(
        history,
        strategy="last",
        max_tokens=3000,
        token_counter=approx_token_counter,
        include_system=True,
        start_on="human",
        allow_partial=False,
    )
    working_messages = list(trimmed)

    ai_msg = agent_chain.invoke(
        {
            "memories": memory_text,
            "history": working_messages,
        }
    )
    working_messages.append(ai_msg)

    steps = 0
    while ai_msg.tool_calls and steps < max_steps:
        steps += 1
        for tc in ai_msg.tool_calls:
            name, args = tc["name"], tc["args"]
            print(f"  [tool] {name}({args})")
            tool_fn = tool_map.get(name)
            try:
                result = tool_fn.invoke(args) if tool_fn else f"Unknown tool: {name}"
            except Exception as e:
                result = f"Error executing '{name}': {e}"
            print(f"  [result] {result}")
            working_messages.append(
                ToolMessage(content=str(result), tool_call_id=tc["id"])
            )

        ai_msg = agent_chain.invoke(
            {
                "memories": memory_text,
                "history": working_messages,
            }
        )
        working_messages.append(ai_msg)

    return ai_msg.content


# ---------------------------------------------------------------------------
# 5. CLI loop with slash commands
# ---------------------------------------------------------------------------
def main():
    conn = init_db()
    thread_id = uuid.uuid4().hex[:8]
    print(f"Local SQLite Chat ready! Thread: {thread_id}")
    print("Commands: /new, /threads, /switch <id>, /memories, /forget <id>, exit\n")

    while True:
        user_input = input(f"[{thread_id}] You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        # Slash commands
        if user_input == "/new":
            thread_id = uuid.uuid4().hex[:8]
            print(f"Started new thread: {thread_id}\n")
            continue

        if user_input == "/threads":
            rows = list_threads(conn)
            if not rows:
                print("No saved threads yet.\n")
            else:
                for tid, count, last_ts in rows:
                    marker = " (active)" if tid == thread_id else ""
                    print(f"  - {tid}{marker}: {count} msgs, last {last_ts}")
                print()
            continue

        if user_input.startswith("/switch "):
            target = user_input.split(maxsplit=1)[1].strip()
            thread_id = target
            msgs = load_thread_messages(conn, thread_id)
            print(f"Switched to thread {thread_id} ({len(msgs)} messages loaded).\n")
            continue

        if user_input == "/memories":
            mems = load_memories(conn, USER_ID)
            if not mems:
                print("No long-term memories stored yet.\n")
            else:
                for mid, fact in mems:
                    print(f"  [{mid}] {fact}")
                print()
            continue

        if user_input.startswith("/forget "):
            raw_id = user_input.split(maxsplit=1)[1].strip()
            if raw_id.isdigit() and forget_memory(conn, USER_ID, int(raw_id)):
                print(f"Forgot memory [{raw_id}].\n")
            else:
                print(f"Memory [{raw_id}] not found.\n")
            continue

        # Normal chat turn
        save_message(conn, thread_id, "human", user_input)
        history = load_thread_messages(conn, thread_id)

        mems = load_memories(conn, USER_ID)
        memory_text = "\n".join(f"- {fact}" for _, fact in mems) or "None yet."

        reply = run_turn(history, memory_text)
        save_message(conn, thread_id, "ai", reply)
        print(f"AI: {reply}")

        # Extract & save durable facts after the turn
        new_facts = extract_facts(user_input, reply)
        if new_facts:
            added = save_memories(conn, USER_ID, new_facts)
            if added:
                print(f"  [memory] Saved {added} new fact(s): {new_facts}")
        print()

    conn.close()


if __name__ == "__main__":
    main()
