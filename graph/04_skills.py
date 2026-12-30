import ast
import operator
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

# ---------------------------------------------------------------------------
# 1. Sandboxed directories & sample skill (reused from Step 5)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.resolve()
NOTES_DIR = BASE_DIR / "notes"
SKILLS_DIR = BASE_DIR / "skills"
NOTES_DIR.mkdir(exist_ok=True)
SKILLS_DIR.mkdir(exist_ok=True)

sample_skill = SKILLS_DIR / "code_review.md"
if not sample_skill.exists():
    sample_skill.write_text(
        "# Code Review Skill\n"
        "When reviewing code:\n"
        "1. Check for bugs or edge cases first.\n"
        "2. Suggest one readability improvement.\n"
        "3. Keep feedback concise and actionable.\n",
        encoding="utf-8",
    )


def safe_path(base: Path, filename: str) -> Path:
    target = (base / filename).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Access denied: '{filename}' is outside {base.name}/")
    return target


# ---------------------------------------------------------------------------
# 2. Exact same @tool functions from Step 5
# ---------------------------------------------------------------------------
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


@tool
def load_skill(name: str) -> str:
    """Load specialized instructions from skills/<name>.md into context."""
    filename = name if name.endswith(".md") else f"{name}.md"
    path = safe_path(SKILLS_DIR, filename)
    if not path.exists():
        available = [p.stem for p in SKILLS_DIR.glob("*.md")]
        return f"Skill '{name}' not found. Available skills: {available}"
    return path.read_text(encoding="utf-8")


tools = [get_current_time, calculate, save_note, read_note, load_skill]

# ---------------------------------------------------------------------------
# 3. Model & LCEL chain (using |)
# ---------------------------------------------------------------------------
llm = ChatOllama(
    model="qwen3.5:4b",
    num_ctx=8192,
    temperature=0.0,
    reasoning=False,
)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            ("You are a concise, helpful assistant with access to local tools. "
            "Use tools when needed for time, math, notes, or loading skills."),
        ),
        MessagesPlaceholder("messages"),
    ]
)

# No StrOutputParser() so AIMessage keeps .tool_calls
agent_chain = prompt | llm.bind_tools(tools)


# ---------------------------------------------------------------------------
# 4. Graph nodes & cyclic wiring
# ---------------------------------------------------------------------------
def agent_node(state: MessagesState):
    response = agent_chain.invoke({"messages": state["messages"]})
    return {"messages": [response]}


builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")  # <-- The cycle: loop back after tool execution

DB_PATH = BASE_DIR / "langgraph_skills.db"


def main():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    app = builder.compile(checkpointer=SqliteSaver(conn))

    print("--- Graph Mermaid Diagram ---")
    print(app.get_graph().draw_mermaid())
    print("-----------------------------\n")

    thread_id = uuid.uuid4().hex[:8]
    print(f"Cyclic Tool Graph ready! Thread: {thread_id}")
    print("Commands: /new, exit\n")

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

        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 12,  # Guard against runaway 4B model tool loops
        }

        # Stream node-by-node updates so you can watch agent -> tools -> agent live
        for event in app.stream(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
            stream_mode="updates",
        ):
            for node_name, update in event.items():
                last_msg = update["messages"][-1]
                if node_name == "agent" and getattr(last_msg, "tool_calls", None):
                    for tc in last_msg.tool_calls:
                        print(f"  [agent -> tool] {tc['name']}({tc['args']})")
                elif node_name == "tools":
                    for tm in update["messages"]:
                        print(f"  [tool result] {tm.content}")
                elif node_name == "agent":
                    print(f"AI: {last_msg.content}")
        print()

    conn.close()


if __name__ == "__main__":
    main()
