Here is a concise **LangChain Part 1 Cheat Sheet** summarizing every concept, primitive, and pattern you just built before moving into LangGraph.

### 1. Models & Invocation

- **`ChatOllama`**: LangChain's wrapper for talking to a local Ollama server.
- `num_ctx=8192`: Explicitly sets the context window size (avoids Ollama falling back to smaller defaults).
- `temperature`: Controls randomness (`0.5–0.7` for chat; `0.0` for deterministic JSON extraction and tool calling).
- `reasoning=False`: Skips hidden thinking tokens on models like `qwen3.5:4b` for faster local replies.

- **`.invoke(input)`**: Blocking call that waits for the full response and returns a single object (e.g., `AIMessage` or Pydantic model).
- **`.stream(input)`**: Generator that yields `AIMessageChunk` tokens live as Ollama generates them.

### 2. Message Types

- **`SystemMessage`**: Pinned instructions, persona, or injected long-term memory/summary sent at the top of the prompt.
- **`HumanMessage`**: Input from the user.
- **`AIMessage`**: Reply from the model. May contain plain text (`.content`) and/or tool requests (`.tool_calls`).
- **`ToolMessage`**: Output of a Python tool sent back to the model. Requires `tool_call_id` matching the originating `AIMessage.tool_calls[i]["id"]`.

### 3. Prompts & LCEL (`|`)

- **`ChatPromptTemplate`**: Reusable template that formats system, history, and human slots into a list of typed messages.
- **`MessagesPlaceholder("history")`**: Reserves a slot inside a prompt template where a _list_ of message objects can be inserted dynamically.
- **LCEL (`|`, Pipe Operator)**: Connects LangChain `Runnable` components sequentially so the output of one feeds directly into the next:
- **For text streaming:** `chain = prompt | llm | StrOutputParser()`
- **For tool calling:** `agent_chain = prompt | llm.bind_tools(tools)` (omit `StrOutputParser()` so you keep the full `AIMessage` and `.tool_calls`).

- **`StrOutputParser`**: Extracts raw `str` content from an `AIMessage` or `AIMessageChunk`.

### 4. Context Window Management

- **`trim_messages`**: Drops older messages to stay within a token budget.
- `strategy="last"`: Keeps the most recent messages.
- `start_on="human"`: Ensures the trimmed list always starts with a user turn.
- `allow_partial=False`: Avoids slicing a message in half.
- `token_counter`: Custom function (e.g., `len(content) // 4`) to estimate tokens quickly without extra model overhead.

- **Rolling Summary**: When history exceeds a threshold, ask the LLM to fold old messages into a short running summary string and inject that string into the system prompt.

### 5. Structured Outputs

- **Pydantic (`BaseModel` + `Field`)**: Defines a strict schema with type validation and field descriptions that guide the model.
- **`llm.with_structured_output(Schema, method="json_schema")`**: Constrains Ollama to return valid JSON matching your Pydantic schema, then parses it directly into a Python object. Best wrapped in `try/except` with a safe empty fallback when using small local models.

### 6. Tools & Skills

- **`@tool`**: Decorator that converts a Python function's name, docstring, and type hints into a JSON schema the LLM can read.
- **`llm.bind_tools(tools)`**: Attaches those tool schemas to the model so it can emit `.tool_calls`.
- **`tool_map`**: Plain Python dict `{t.name: t for t in tools}` used to look up and execute whichever tool the model requested.
- **Manual Tool Loop (`while ai_msg.tool_calls:`)**: Executes requested tools, wraps outputs in `ToolMessage`, appends them to history, and re-invokes the model until it gives a final text reply (or hits `max_steps`).
- **Modular Skills (`skills/*.md`)**: Storing specialized instructions on disk and exposing a `load_skill(name)` tool so they only enter the context window when needed.

### 7. Memory Separation (Manual SQLite)

- **Short-Term Memory (`messages` table)**: Conversation history scoped to a single `thread_id`.
- **Long-Term Memory (`memories` table)**: Durable user facts scoped to a `user_id` across _all_ threads, populated via post-turn structured extraction.

### 8. Deprecated APIs to Skip

- `LLMChain` -> use `prompt | llm` or plain Python `.invoke()`.
- `ConversationBufferMemory` / `RunnableWithMessageHistory` -> use message lists + LangGraph `Checkpointer`.
- `AgentExecutor` -> use manual tool loop, LangChain's `create_agent`, or LangGraph `ToolNode`.

---

Whenever you're ready, we can jump into **Part 2 — Step 7 (`01_basic_chat.py`)** and see how LangGraph replaces the manual boilerplate.
