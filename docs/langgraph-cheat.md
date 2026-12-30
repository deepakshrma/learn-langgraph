Here is a concise **LangGraph (Part 2) Cheat Sheet** covering every concept, primitive, and pattern from Steps 7–12 to pair with your Part 1 LangChain cheat sheet.

### 1. Core Graph Primitives

- **`StateGraph(State)`**: Blueprint for a stateful workflow. Nodes read from the shared `State` dictionary and return partial dict updates.
- **`MessagesState`**: Built-in state schema containing a `messages` list wired to the `add_messages` reducer (returning `{"messages": [msg]}` **appends** instead of overwriting).
- **Custom State**: Subclass `MessagesState` to persist extra fields alongside history (e.g., `class State(MessagesState): summary: str`).
- **`START` / `END`**: Sentinel nodes marking graph entry and exit points.
- **`builder.add_node(name, fn)`**: Registers a Python function `(state) -> dict` as a graph node.
- **`builder.add_edge(src, dst)`**: Always routes from `src` to `dst`.
- **`builder.add_conditional_edges(src, router_fn, mapping)`**: Calls `router_fn(state)` to decide the next node dynamically.
- **`builder.compile(checkpointer=..., store=...)`**: Turns the blueprint into a runnable `app`.
- **`app.get_graph().draw_mermaid()`**: Prints a Mermaid diagram of the graph topology.

### 2. Short-Term Memory (Checkpointer)

- **`SqliteSaver(conn)`**: Persists graph state snapshots to SQLite after every step. Replaces manual `messages` tables.

- **`thread_id`**: Passed via `config = {"configurable": {"thread_id": "..."}}`. Scopes conversation history to a single thread so you only pass the _newest_ `HumanMessage` on each turn.
- **`app.get_state(config)`**: Fetches the latest checkpoint snapshot (`values`, `next`, `tasks`).
- **`app.get_state_history(config)`**: Lists every past checkpoint for that thread (debugging and time-travel).

### 3. Context Window Inside the Graph

- **`trim_messages(...)`**: Pure Python (0 tokens). Slices older messages to fit your token budget (`strategy="last"`, `start_on="human"`, `allow_partial=False`, custom `token_counter`).
- **`RemoveMessage(id=m.id)`**: Tells the `add_messages` reducer to delete specific old messages from checkpointed state after summarizing them into `state["summary"]`.

- **Safe Slicing Rule**: Always slice at a `HumanMessage` boundary so an `AIMessage(tool_calls)` is never separated from its matching `ToolMessage`.

### 4. Cyclic Tools & Skills

- **`ToolNode(tools)`**: Prebuilt node that executes `ai_msg.tool_calls`, catches errors, and returns `ToolMessage` objects with matching `tool_call_id`s. Replaces your manual `tool_map` loop.
- **`tools_condition`**: Prebuilt router returning `"tools"` if the latest `AIMessage` has `.tool_calls`, otherwise `END`.
- **ReAct Cycle**: `builder.add_edge("tools", "agent")` loops tool outputs back to the LLM until it produces a final reply.
- **`recursion_limit`**: Set in `config` (e.g., `"recursion_limit": 12`) to stop runaway tool loops on small local models like `qwen3.5:4b`.

### 5. Long-Term Memory (`Store`)

- **`SqliteStore(conn)`**: Persists cross-thread user facts in tuple namespaces like `("users", user_id, "memories")`. Call `store.setup()` once at startup.
- **Separate Connections**: Give `SqliteSaver` and `SqliteStore` their own `sqlite3.connect(...)` handles to avoid `cannot start a transaction within a transaction` errors.
- **Automatic Injection**: Add `*, store: BaseStore` to any node signature and LangGraph injects the compiled store automatically.
- **Key Operations**: `store.put(ns, key, {"fact": ...})`, `store.get(ns, key)`, `store.search(ns, limit=20)`, `store.delete(ns, key)`.
- **Deduplication**: Use a deterministic key (e.g., `sha1(fact.strip().lower())[:12]`) before calling `store.put()`.

### 6. Streaming & Human-in-the-Loop (HITL)

- **`stream_mode="updates"`**: Yields `{node_name: state_update}` as each node finishes (great for tracing `agent -> tools -> agent`).
- **`stream_mode="messages"`**: Yields `(AIMessageChunk, metadata)` token by token. Filter on `metadata.get("langgraph_node") == "agent"` so background nodes (like `extract_memory`) don't leak raw JSON into the chat output.
- **`interrupt(payload)`**: Pauses execution _inside_ a node or tool, saves state to the checkpointer, and costs **0 tokens** while waiting.
- **`Command(resume=value)`**: Resumes a paused graph from the exact `interrupt()` point with the user's approval/input.

### 7. What Costs Tokens vs. 0 Tokens

| Component                            | Calls LLM / Costs Tokens?                    |
| ------------------------------------ | -------------------------------------------- |
| `trim_messages`, `RemoveMessage`     | **No** (pure Python / state reducer)         |
| `interrupt()`, `Command(resume=...)` | **No** (checkpoint pause/resume)             |
| `ToolNode` execution, `store.*`      | **No** (local Python / SQLite)               |
| `agent_node`                         | **Yes** (once per turn + once per tool hop)  |
| `extract_memory_node`                | **Yes** (1 structured call per final reply)  |
| `summarize_node`                     | **Yes** (only when message threshold is hit) |

### 8. Quick Reference: LangChain → LangGraph

| Need                | Part 1 (LangChain)                | Part 2 (LangGraph)                                |
| ------------------- | --------------------------------- | ------------------------------------------------- |
| History persistence | Manual SQLite `messages` table    | `SqliteSaver` + `thread_id`                       |
| Tool loop           | Manual `while ai_msg.tool_calls:` | `ToolNode` + `tools_condition` + `tools -> agent` |
| Long-term facts     | Manual SQLite `memories` table    | `SqliteStore` + `("users", id, "memories")`       |
| Pause for approval  | Custom callbacks                  | `interrupt()` + `Command(resume=...)`             |
| Debugging           | `print()` statements              | `draw_mermaid()` + `get_state_history()`          |

|
