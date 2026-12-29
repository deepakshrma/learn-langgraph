import ast
import operator
from datetime import datetime
from pathlib import Path

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

# 0. Setup local sandboxed directories
BASE_DIR = Path(__file__).parent.resolve()
NOTES_DIR = BASE_DIR / "notes"
SKILLS_DIR = BASE_DIR / "skills"
NOTES_DIR.mkdir(exist_ok=True)
SKILLS_DIR.mkdir(exist_ok=True)

# Create one sample skill file so you can test load_skill right away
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


# 1. Safe path helper to prevent escaping NOTES_DIR / SKILLS_DIR
def safe_path(base: Path, filename: str) -> Path:
    target = (base / filename).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Access denied: '{filename}' is outside {base.name}/")
    return target


# 2. Define local tools with @tool (docstrings + type hints become JSON schemas)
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

    tree = ast.parse(expression, mode="eval")
    return str(_eval(tree.body))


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
tool_map = {t.name: t for t in tools}

# 3. Initialize model and bind tools
llm = ChatOllama(
    model="qwen3.5:4b",
    num_ctx=8192,
    temperature=0.0,
    reasoning=False,
)
llm_with_tools = llm.bind_tools(tools)


# 4. Run the manual tool loop
def run_turn(messages: list, max_steps: int = 5) -> str:
    ai_msg = llm_with_tools.invoke(messages)
    messages.append(ai_msg)

    steps = 0
    while ai_msg.tool_calls and steps < max_steps:
        steps += 1
        for tc in ai_msg.tool_calls:
            name = tc["name"]
            args = tc["args"]
            print(f"  [tool] {name}({args})")

            tool_fn = tool_map.get(name)
            if tool_fn is None:
                result = f"Error: unknown tool '{name}'"
            else:
                try:
                    result = tool_fn.invoke(args)
                except Exception as e:
                    result = f"Error executing '{name}': {e}"

            print(f"  [result] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

        ai_msg = llm_with_tools.invoke(messages)
        messages.append(ai_msg)

    if steps >= max_steps and ai_msg.tool_calls:
        print("  [debug] Reached max_steps guard.")

    return ai_msg.content


# 5. CLI chat loop
messages = [
    SystemMessage(
        content=(
            "You are a concise, helpful assistant with access to local tools. "
            "Use tools when needed for time, math, notes, or loading skills."
        )
    )
]

print("Tool chat started! Type 'exit' or 'quit' to stop.\n")

while True:
    user_input = input("You: ").strip()
    if not user_input:
        continue
    if user_input.lower() in {"exit", "quit"}:
        print("Goodbye!")
        break

    messages.append(HumanMessage(content=user_input))
    reply = run_turn(messages)
    print(f"AI: {reply}\n")
