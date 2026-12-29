# Zero-to-Hero Plan: LangChain First → Then LangGraph (Local Ollama)

A step-by-step learning path to build a ChatGPT-like local assistant (**multi-turn chat, context window, skills/tools, and long-term user memory**) on your Mac using **Ollama**.

> **Why LangChain first, then LangGraph?**
> LangChain teaches the **building blocks** (models, messages, prompts, streaming, structured outputs, tools). Building a small chat app with plain Python + LangChain makes you _feel_ the friction of managing state, retries, tool loops, summarization, and memory by hand. Then, when you move to LangGraph, every concept (`State`, `Checkpointer`, `Conditional Edge`, `ToolNode`, `Store`) immediately clicks.

---

## Learning Map

```mermaid
flowchart LR
    subgraph P1["Part 1: LangChain Basics"]
        L0["0. Setup & Ollama"] --> L1["1. Messages & Streaming"]
        L1 --> L2["2. Prompts & LCEL"]
        L2 --> L3["3. History & trim_messages"]
        L3 --> L4["4. Structured Outputs"]
        L4 --> L5["5. Tools & Manual Loop"]
        L5 --> L6["6. Plain SQLite Memory & Skills"]
    end

    subgraph P2["Part 2: Graduate to LangGraph"]
        G1["7. StateGraph Basics"] --> G2["8. Checkpointer & Threads"]
        G2 --> G3["9. Context Summarization Node"]
        G3 --> G4["10. ToolNode & Cyclic Graph"]
        G4 --> G5["11. Store & Semantic LTM"]
        G5 --> G6["12. Streaming, HITL & UI"]
    end

    L6 --> G1
```

---

## Current Project Setup

Your workspace (`/Users/deepak/projects/learn-langgraph`) already has:

- **Python:** `>=3.12` managed with `uv`
- **Local model:** `qwen3.5:4b` via Ollama (`num_ctx=8192`, `reasoning=False`)
- **Packages installed in [pyproject.toml](file:///Users/deepak/projects/learn-langgraph/pyproject.toml):**
  - `langchain-core>=1.9.8`
  - `langchain-ollama>=1.2.0`
  - `langgraph>=1.3.6`
  - `langgraph-checkpoint-sqlite>=3.2.0`
- **Already created:**
  - [00_test_ollama.py](file:///Users/deepak/projects/learn-langgraph/00_test_ollama.py) — Ollama connectivity check
  - [01_basic_chat.py](file:///Users/deepak/projects/learn-langgraph/01_basic_chat.py) — Early peek at a 1-node LangGraph chat (you can revisit this in Step 7!)

Optional packages you may add later:

```bash
# For LangChain v1's high-level create_agent (Step 6b)
uv add langchain

# Optional: pull an embedding model for semantic memory search (Step 11)
ollama pull nomic-embed-text
```

> **Note on deprecated APIs (skip these!):**
> In LangChain v1.x, older tutorials still mention `LLMChain`, `ConversationBufferMemory`, `RunnableWithMessageHistory`, and `AgentExecutor`. Skip all of them — learn the modern primitives below instead.

---

# Part 1 — Learn LangChain First (Build the Chat App)

Goal: Build a clean, working local chat CLI using **only LangChain + plain Python** so you truly understand LLM calls, context management, structured data, and tool calling before introducing a graph framework.

### Step 0: Verify Local Ollama (`00_test_ollama.py` — Done)

**Concepts:** `ChatOllama`, `num_ctx`, `temperature`, `reasoning=False`, `.invoke()`

- Run `uv run 00_test_ollama.py` to confirm your local server replies quickly.
- Always set `num_ctx=8192` explicitly — Ollama's default context can be smaller than you expect.

---

### Step 1: Messages & Token Streaming (`lc_01_chat_streaming.py`)

**Concepts:** `SystemMessage`, `HumanMessage`, `AIMessage`, `.stream()`, message lists

- Build a simple `while True:` CLI loop.
- Maintain a plain Python list: `messages = [SystemMessage(content="You are a concise assistant.")]`.
- Append each `HumanMessage(content=user_input)`, call `llm.stream(messages)`, print tokens live as `chunk.content`, concatenate chunks, and append the final `AIMessage(content=full_text)`.
- **Checkpoint:** Start a conversation, ask a follow-up that refers to your previous turn, and print `len(messages)` after each turn.

---

### Step 2: Prompt Templates & LCEL Composition (`lc_02_prompts_lcel.py`)

**Concepts:** `ChatPromptTemplate`, `MessagesPlaceholder`, the pipe operator (`|`), `StrOutputParser`

- Replace raw string concatenation with a reusable prompt template:
  ```python
  prompt = ChatPromptTemplate.from_messages([
      ("system", "You are a helpful assistant. User profile:\n{profile}"),
      MessagesPlaceholder("history"),
      ("human", "{input}"),
  ])
  chain = prompt | llm | StrOutputParser()
  ```
- Pass `{"profile": ..., "history": ..., "input": ...}` into `chain.stream(...)`.
- **Why this matters:** Prompt templates let you cleanly inject **long-term memory** (`{profile}`) and **chat history** (`MessagesPlaceholder`) separately from the latest user message.

---

### Step 3: Context Window Management (`lc_03_context_window.py`)

**Concepts:** Token budgeting, `trim_messages`, rolling summary in plain Python

- Use `trim_messages` from `langchain_core.messages`:
  ```python
  trimmed = trim_messages(
      history,
      strategy="last",
      max_tokens=2000,
      token_counter=llm,      # or a rough char/token helper if slow on Ollama
      include_system=True,
      start_on="human",
      allow_partial=False,
  )
  ```
- Add a simple summary helper: when `len(history) > 12`, ask `llm` to summarize the oldest messages into a `summary: str` variable, drop those old messages from `history`, and pass `summary` into your system prompt.
- **Checkpoint:** Deliberately set a tiny limit (e.g., 4–6 messages) and verify the bot still remembers your name or goal from turn 1 via the summary.

---

### Step 4: Structured Outputs (`lc_04_structured_output.py`)

**Concepts:** Pydantic schemas, `llm.with_structured_output(...)`

- Define a small Pydantic model for extracting durable user facts from a message:
  ```python
  class UserFacts(BaseModel):
      facts: list[str]
  ```
- Run `extractor = llm.with_structured_output(UserFacts)` on a sentence like _"I live in Singapore and prefer TypeScript over Java."_
- **Why this matters:** Reliable JSON extraction is the backbone of **automatic long-term memory** (and also great for routing/classification).

---

### Step 5: Tools / "Skills" & Manual Tool Loop (`lc_05_tools_skills.py`)

**Concepts:** `@tool`, docstrings & type hints as schemas, `llm.bind_tools(tools)`, `ToolMessage`, `AIMessage.tool_calls`

- Define 3–4 local tools with `@tool`:
  1. `get_current_time()` — returns current date/time
  2. `calculate(expression: str)` — safe math evaluation
  3. `save_note(filename: str, content: str)` / `read_note(filename: str)` — sandboxed to a local `notes/` folder
- Bind them: `llm_with_tools = llm.bind_tools(tools)` and build a dict `tool_map = {t.name: t for t in tools}`.
- Write the **manual `while` loop** yourself:
  1. Call `ai_msg = llm_with_tools.invoke(messages)` and append it to `messages`.
  2. While `ai_msg.tool_calls` is non-empty:
     - Look up and execute each tool call.
     - Append `ToolMessage(content=str(result), tool_call_id=tc["id"])`.
     - Call `llm_with_tools.invoke(messages)` again.
- **Bonus — Modular Skills (`skills/*.md`):** Store detailed instructions for specialized tasks (e.g., `skills/code_review.md`, `skills/writing.md`) on disk and expose a `load_skill(name: str)` tool so the model pulls instructions into the context window only when needed.

---

### Step 6: Plain-Python Persistence + Long-Term Memory (`lc_06_sqlite_chat_app.py`)

**Concepts:** Putting Part 1 together — threads, summary, tools, and user memory without LangGraph

- Use Python's built-in `sqlite3` with two simple tables:
  - `messages(thread_id, role, content, created_at)` — short-term thread history
  - `memories(user_id, fact, created_at)` — cross-thread long-term user facts
- Add CLI commands: `/new`, `/threads`, `/switch <id>`, `/memories`, `/forget <id>`.
- After each turn, optionally run your Step 4 `UserFacts` extractor and insert new facts into `memories`.
- **Optional Step 6b (`lc_06b_create_agent.py`):** Install `langchain` and recreate Step 5 using the modern one-liner `from langchain.agents import create_agent` to see how LangChain v1 wraps tool loops under the hood (it actually runs on LangGraph!).

---

### The Bridge: Notice What Hurts in Plain LangChain?

Once you finish Step 6, look at the boilerplate you had to hand-write:

1. Manually saving/reloading `messages` and `summary` in SQLite per `thread_id`.
2. Manually writing `while ai_msg.tool_calls:` with max-step limits and error handling.
3. No clean way to **pause mid-execution** (e.g., ask user _"Delete this note? y/n"_) and resume later.
4. No built-in **state snapshots / time-travel** when a multi-step tool loop goes wrong.
5. Hard to visualize or compose branching flows (trim → summarize → route → tool loop → extract memory).

**That exact pain is why LangGraph exists.** Now you are ready to appreciate Part 2!

---

# Part 2 — Graduate to LangGraph (Upgrade the Same App)

Goal: Replace your hand-rolled orchestration, SQLite message plumbing, and `while` loops with LangGraph's primitives — reusing the exact same `ChatOllama`, prompts, `@tool` functions, and Pydantic schemas from Part 1.

### Step 7: Single-Node `StateGraph` (`01_basic_chat.py` — Already Created)

**Concepts:** `StateGraph`, `MessagesState`, `add_messages` reducer, `START`/`END`, `compile()`, `draw_mermaid()`

- Run and study [01_basic_chat.py](file:///Users/deepak/projects/learn-langgraph/01_basic_chat.py).
- Compare it directly to `lc_01_chat_streaming.py`: notice how `add_messages` appends replies automatically instead of you calling `messages.append(...)`.
- Print `app.get_graph().draw_mermaid()` to visualize your first graph.

---

### Step 8: Short-Term Memory & Threads (`02_threads.py`)

**Concepts:** Checkpointers (`InMemorySaver` → `SqliteSaver`), `configurable={"thread_id": ...}`, `get_state()`, `get_state_history()`

- Compile your graph with `SqliteSaver` so every turn is checkpointed automatically to disk.
- Compare with Step 6: your manual `messages` SQLite table disappears!
- Add `/new`, `/threads`, `/switch <id>` and inspect `app.get_state_history(config)` to see time-travel checkpoints.

---

### Step 9: Context Window as Graph Nodes (`03_context_window.py`)

**Concepts:** Custom state (`class State(MessagesState): summary: str`), conditional edges, `RemoveMessage`

- Reuse your Step 3 `trim_messages` logic inside `call_model`.
- Add a conditional edge after the reply: if `len(state["messages"]) > 12`, route to a `summarize` node that updates `state["summary"]` and returns `RemoveMessage(id=m.id)` for old messages.
- Inject `state["summary"]` into the system prompt on every turn.

---

### Step 10: Cyclic Tool/Skill Graph (`04_skills.py`)

**Concepts:** `ToolNode`, `tools_condition`, cyclic edges (`agent -> tools -> agent`)

- Drop in your **exact `@tool` functions and `load_skill` tool** from Step 5.
- Replace the manual `while ai_msg.tool_calls:` loop with:
  - `builder.add_node("tools", ToolNode(tools))`
  - `builder.add_conditional_edges("agent", tools_condition)`
  - `builder.add_edge("tools", "agent")`
- **Checkpoint:** Watch how LangGraph handles multi-step tool calls cleanly and visualizes the cycle in Mermaid.

---

### Step 11: Long-Term Memory with `Store` (`05_long_term_memory.py`)

**Concepts:** `InMemoryStore` → `SqliteStore`, namespaces `("users", user_id, "memories")`, background extraction node, semantic search

- Understand the key separation:
  - **Checkpointer (`thread_id`)** = _This conversation's_ history (short-term).
  - **Store (`("users", user_id, "memories")`)** = _This user's_ persistent facts (long-term across all threads).
- Replace your Step 6 `memories` SQLite table with `SqliteStore`.
- Support **both** write paths:
  1. **Active (tool-based):** `remember_fact` / `forget_fact` tools so the model saves/deletes memories when asked.
  2. **Automatic (post-turn node):** Reuse your Step 4 `UserFacts` structured-output extractor in an `extract_memory` node.
- **Semantic upgrade:** Pull `nomic-embed-text`, configure `OllamaEmbeddings(model="nomic-embed-text")` on the store, and use `store.search(namespace, query=last_user_msg, limit=5)` to fetch only relevant memories (saving local context tokens).

---

### Step 12: Polish — Streaming, Human-in-the-Loop & UI (`06_app.py`)

**Concepts:** `app.stream(..., stream_mode="messages")`, `interrupt()`, `Command(resume=...)`, clean app architecture

- Stream tokens live and show tool-execution status in real time.
- Add `interrupt()` inside destructive tools (e.g., deleting a note) so the graph pauses safely and waits for `y/n` approval before resuming.
- Refactor into modules: `src/tools.py`, `src/memory.py`, `src/graph.py`, `app.py`.
- Optional UI: FastAPI (SSE streaming) + minimal HTML/JS or React frontend, or a quick Python UI with Chainlit/Streamlit.

---

## Side-by-Side Comparison: What Replaces What

| Feature                   | Part 1: LangChain + Python                  | Part 2: LangGraph                                    |
| ------------------------- | ------------------------------------------- | ---------------------------------------------------- |
| LLM calls & streaming     | `ChatOllama`, `.invoke()` / `.stream()`     | Same (`ChatOllama`)                                  |
| Prompt formatting         | `ChatPromptTemplate`, `MessagesPlaceholder` | Same                                                 |
| Structured extraction     | `llm.with_structured_output(UserFacts)`     | Same (inside a node)                                 |
| Tools / Skills            | `@tool`, `bind_tools`, `skills/*.md`        | Same + `ToolNode` & `tools_condition`                |
| Tool execution loop       | Manual `while ai_msg.tool_calls:`           | Cyclic graph edge (`tools -> agent`)                 |
| Short-term history        | Python list + manual SQLite table           | `Checkpointer` (`SqliteSaver` + `thread_id`)         |
| Context window            | `trim_messages` + helper function           | `trim_messages` + `summarize` node + `RemoveMessage` |
| Long-term memory          | Manual SQLite `memories` table              | `Store` (`SqliteStore` + namespaces + embeddings)    |
| Pause for approval (HITL) | Awkward custom callbacks                    | Native `interrupt()` + `Command(resume=...)`         |
| Debugging                 | `print()` statements                        | `draw_mermaid()` + `get_state_history()`             |

---

## Master File Progression

| Step | Track     | File                                  | Core Concept                                         |
| ---- | --------- | ------------------------------------- | ---------------------------------------------------- | --- |
| 0    | Setup     | `00_test_ollama.py` _(done)_          | `ChatOllama`, `num_ctx`, `reasoning=False`           |
| 1    | LangChain | `lc_01_chat_streaming.py`             | Messages & `.stream()`                               |
| 2    | LangChain | `lc_02_prompts_lcel.py`               | `ChatPromptTemplate`, `MessagesPlaceholder`, `       | `   |
| 3    | LangChain | `lc_03_context_window.py`             | `trim_messages`, rolling summary                     |
| 4    | LangChain | `lc_04_structured_output.py`          | Pydantic + `with_structured_output`                  |
| 5    | LangChain | `lc_05_tools_skills.py`               | `@tool`, `bind_tools`, manual loop, `skills/*.md`    |
| 6    | LangChain | `lc_06_sqlite_chat_app.py`            | Full chat CLI with plain SQLite memory               |
| 6b   | LangChain | `lc_06b_create_agent.py` _(optional)_ | `langchain.agents.create_agent` preview              |
| 7    | LangGraph | `01_basic_chat.py` _(exists)_         | `StateGraph`, `MessagesState`, `START`/`END`         |
| 8    | LangGraph | `02_threads.py`                       | `SqliteSaver`, `thread_id`, `get_state_history`      |
| 9    | LangGraph | `03_context_window.py`                | Conditional edges, `summarize` node, `RemoveMessage` |
| 10   | LangGraph | `04_skills.py`                        | `ToolNode`, `tools_condition`, skill loader          |
| 11   | LangGraph | `05_long_term_memory.py`              | `SqliteStore`, namespaces, embeddings                |
| 12   | LangGraph | `06_app.py`                           | Streaming, `interrupt()`, HITL, optional UI          |
