# AI Engineering Learning Roadmap (Using DeepSim as Your Lab)

A practical, step-by-step learning plan built around **DeepSim** itself. Every stage pairs **free courses, videos, and official docs** with a concrete hands-on exercise inside this repository so you learn by shipping real improvements.

> **Goal:** Master modern AI app engineering (LLMs, tool calling, cloud + local providers, context engineering, RAG, memory, evals, security, and LangGraph) by upgrading your own product step by step.

---

## Visual Roadmap

```mermaid
flowchart LR
    S1["Stage 1: LLM Foundations"] --> S2["Stage 2: APIs, Tool Calling & Structured Outputs"]
    S2 --> S3["Stage 3: Harnesses, Workflows & Streaming"]
    S3 --> S4["Stage 4: Context Engineering & Memory"]
    S4 --> S5["Stage 5: RAG (FTS5 -> Vectors)"]
    S5 --> S6["Stage 6: Evals, Security & Production"]
    S6 --> S7["Stage 7: LangGraph & Multi-Step Agents"]
```

Suggested pace: **8–10 weeks** at ~4–6 hours/week (reading/watching + coding one small DeepSim upgrade per stage).

---

## Stage 1 — LLM Foundations (Week 1)

**What to learn:**

- How LLMs actually work (tokenization, context windows, attention, temperature, pre-training vs. post-training, hallucinations).
- Why LLMs are bad at exact arithmetic (validating DeepSim's **NO LLM MATH** rule).
- Difference between local models (Ollama, quantized 3B–8B) and frontier cloud models (Claude, OpenAI, Gemini).

**Free resources & videos:**

- **Video (1 hr, start here):** Andrej Karpathy — [Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g)
- **Video (3.5 hrs, deeper dive):** Andrej Karpathy — [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI)

**Hands-on lab in DeepSim:**

- Read [CHAT_ARCHITECTURE.md](CHAT_ARCHITECTURE.md) Sections 1–5.
- Run one prompt through local Ollama (`quick` vs. `deep`) and note latency, output tokens, and where the small model drops nuance or guesses numbers.

---

## Stage 2 — Cloud APIs, Tool Calling & Structured Outputs (Weeks 2–3)

**What to learn:**

- System vs. user vs. assistant vs. tool messages across **Anthropic (Claude)** and **OpenAI** APIs.
- Tool/function calling schemas (OpenAI `function.parameters` vs. Anthropic `input_schema`).
- Structured outputs (guaranteed JSON matching a Pydantic schema).
- Prompt caching (how keeping static instructions first cuts cost and latency).
- Multi-model / tiered routing (cheap fast model vs. strong reasoning model).

**Free resources:**

- **Free course:** Anthropic Academy — [Building with the Claude API](https://academy.claude.com/courses/building-with-the-claude-api) _(covers multi-turn chat, system prompts, tool use, extended thinking, prompt caching, RAG, MCP)_
- **Docs:** OpenAI — [Function Calling Guide](https://platform.openai.com/docs/guides/function-calling)
- **Docs:** OpenAI — [Structured Outputs Guide](https://platform.openai.com/docs/guides/structured-outputs)
- **Docs:** OpenAI — [Prompt Caching Guide](https://platform.openai.com/docs/guides/prompt-caching)
- **Docs:** Anthropic — [Prompt Caching Guide](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- **Docs:** Anthropic — [Tool Use with Prompt Caching](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-use-with-prompt-caching)

**Hands-on lab in DeepSim:**

- Design a minimal `ChatProvider` interface inside `backend/ai/providers/` wrapping `OllamaProvider`, `AnthropicProvider`, and `OpenAIProvider`.
- Split `_build_system_message()` into a **static cacheable prefix** (`SYSTEM_PROMPT` + `TOOL_SCHEMAS`) and a **volatile suffix** (`active_ticker`, holdings/watchlist tickers).
- Fix the stale `SYSTEM_PROMPT` rule #3 and update `/thesis` to reuse `list_stock_notes()` (respecting `is_pinned`).

---

## Stage 3 — Agent Harnesses, Workflows & Streaming (Week 4)

**What to learn:**

- When to use a simple **workflow** (deterministic routing like `/score`, `/audit`) vs. an **autonomous agent loop**.
- Tool execution loops, error recovery, max rounds, parallel vs. sequential tool calls.
- Server-Sent Events (SSE), streaming tool calls, cancellation, and backpressure.

**Free resources:**

- **Must-read article:** Anthropic — [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)
- **Free course (Units 0–1 for fundamentals):** Hugging Face — [AI Agents Course](https://huggingface.co/learn/agents-course/en/unit0/introduction)

**Hands-on lab in DeepSim:**

- Upgrade Path B in `backend/ai/chat_runner.py` so the final narration call streams `delta` SSE events instead of waiting for `stream=False`.
- Enable **parallel tool execution** only when the provider supports it (cloud APIs), keeping **sequential** execution for local Ollama on a 16GB Mac.
- Add `request_id` and client-disconnect cancellation between tool rounds.

---

## Stage 4 — Context Engineering, Compression & Long-Term Memory (Week 5)

**What to learn:**

- Context engineering vs. prompt engineering (curating the smallest high-signal token window).
- Context compression (token budgets, rolling summaries, trimming stale tool outputs).
- The 3 types of long-term memory: **semantic** (facts/preferences), **episodic** (past theses/events), and **procedural** (learned rules).

**Free resources:**

- **Must-read article:** Anthropic — [Effective Context Engineering for AI Agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)
- **Free short course:** DeepLearning.AI — [Long-Term Agentic Memory With LangGraph](https://www.deeplearning.ai/short-courses/long-term-agentic-memory-with-langgraph/) _(even if you implement memory in plain SQLite first, the concepts are gold)_

**Hands-on lab in DeepSim:**

- Add `chat_threads` + `thread_id` so the backend owns conversation history instead of relying on the client to resend `messages`.
- Add a small `user_profile` / `investor_preferences` table (risk tolerance, preferred currency, excluded sectors, custom concentration thresholds).
- Implement a rolling summary helper that compresses older turns once history exceeds a token budget.

---

## Stage 5 — RAG: Keyword Search (FTS5) → Hybrid & Vector Retrieval (Week 6)

**What to learn:**

- When to use **tool calling** (live numbers, math, structured SQL) vs. **RAG** (long unstructured text: 10-Ks, earnings transcripts, PDFs, notes).
- Chunking, keyword/BM25 retrieval, embeddings, cosine similarity, hybrid search, and reranking.
- Retrieval evaluation (are the fetched chunks actually relevant?).

**Free resources:**

- **Official docs:** SQLite — [FTS5 Full-Text Search Extension](https://www.sqlite.org/fts5.html)
- **Free short course:** DeepLearning.AI — [Building and Evaluating Advanced RAG](https://www.deeplearning.ai/short-courses/building-evaluating-advanced-rag/)

**Hands-on lab in DeepSim:**

- Index `stock_notes` and `news_cache` with SQLite **FTS5** (zero extra RAM, great on local machines).
- Add a read-only `search_research_notes(query, ticker=None)` tool so chat can answer _"what did my notes and recent headlines say about margins?"_.
- Optional stretch: add embeddings + hybrid FTS5/vector search over uploaded broker PDFs or earnings transcripts.

---

## Stage 6 — Evals, Guardrails, Cost & Security (Weeks 7–8)

**What to learn:**

- Why "vibes-based testing" fails for AI apps—building a **golden dataset** and automated LLM/code graders.
- Grounding checks, citation verification, and verify-and-retry loops.
- Observability: latency breakdown (TTFT vs. tool time), token counts, estimated USD cost, error rates.
- AI security: **prompt injection** (untrusted news headlines / PDFs hijacking tool calls), **data egress/privacy redaction**, and API key isolation.

**Free resources:**

- **Must-read guide:** Hamel Husain — [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)
- **Free short course:** DeepLearning.AI — [Evaluating AI Agents](https://learn.deeplearning.ai/courses/evaluating-ai-agents)
- **Security checklist:** OWASP — [Top 10 for Large Language Model Applications](https://genai.owasp.org/llm-top-10/)

**Hands-on lab in DeepSim:**

- Build a curated eval file (e.g., 20–30 real questions covering `/score`, `/compare`, `/audit`, Financials exemptions, missing tickers, and trick math questions) and score:
  1. Correct tool selected?
  2. Red flags surfaced _before_ positives?
  3. Zero ungrounded numbers?
  4. Latency & estimated USD cost (Ollama vs. Claude vs. OpenAI)?
- Upgrade `backend/ai/grounding.py` to normalize `10B`/`5M`/`2K` suffixes and test a 1-shot grounding retry loop.
- Wrap untrusted news headlines in explicit data delimiters and add a **"Redact dollar balances for cloud models"** toggle.
- Add a `chat_metrics` table recording per-turn tokens, cache hits, cost, and timings.

---

## Stage 7 — LangGraph & Multi-Step Agent Architectures (Weeks 9–10)

**What to learn:**

- Modeling agents as explicit **state graphs** (nodes, conditional edges, cycles).
- Checkpointing (`SqliteSaver`), thread replay, and human-in-the-loop `interrupt()`.
- Comparing your hand-rolled Python harness against LangGraph (understanding _what_ frameworks actually solve and what overhead they add).

**Free resources:**

- **Free video course:** LangChain Academy — [Introduction to LangGraph (Python)](https://academy.langchain.com/courses/intro-to-langgraph)
- **Free short course:** DeepLearning.AI — [AI Agents in LangGraph](https://www.deeplearning.ai/short-courses/ai-agents-in-langgraph/)
- **Optional module:** Hugging Face — [AI Agents Course (LangGraph unit)](https://huggingface.co/learn/agents-course/en/unit0/introduction)

**Hands-on lab in DeepSim:**

- Rebuild **one** multi-step workflow in a side-by-side prototype using LangGraph:
  `audit_portfolio` → `find_sector_gaps` → `screen_replacements` → `check_news` → `narrate` → `verify_grounding` _(conditional retry if ungrounded)_ → `done`.
- Compare code clarity, streaming behavior, latency, and debugging ergonomics against your plain Python `chat_runner.py`.

---

## Master Topic Checklist

| Track                     | Key Concepts                                                     | DeepSim File to Practice On                 |
| ------------------------- | ---------------------------------------------------------------- | ------------------------------------------- |
| **LLM Basics**            | Tokens, context window, quantization, hallucinations             | `runtime_settings.py`                       |
| **Cloud + Local APIs**    | Tool schemas, structured outputs, prompt caching, tiered routing | `backend/ai/providers/` _(new)_             |
| **Harness & Streaming**   | Tool loop, parallel tools, SSE deltas, cancellation              | `backend/ai/chat_runner.py`                 |
| **Context & Memory**      | Token budgets, rolling summaries, semantic/episodic memory       | `backend/ai/chat_helpers.py`, `app_repo.py` |
| **RAG**                   | Tool calling vs. RAG, SQLite FTS5, chunking, embeddings          | `stock_notes`, `news_cache`                 |
| **Evals & Observability** | Golden datasets, code graders, TTFT, cost tracking               | `backend/ai/grounding.py`, `chat_metrics`   |
| **Security & Privacy**    | Prompt injection, balance redaction, per-session API keys        | `runtime_settings.py`, `news_service.py`    |
| **Orchestration**         | `StateGraph`, checkpointers, conditional retry, interrupts       | Side-by-side LangGraph prototype            |

## Study Tips

1. **Learn one concept → ship one tiny upgrade.** DeepSim gives you immediate real feedback instead of toy notebooks.
2. **Always compare 1 local model vs. 1 cloud model** (e.g., `qwen3.5:4b` vs. Claude/OpenAI) on the same eval prompts—you'll quickly learn _where_ cheap local models shine and _where_ frontier models earn their cost.
3. **Read the primary docs & engineering blogs first** (Anthropic's _Building Effective Agents_ and _Effective Context Engineering_, Hamel's _Evals_)—they stay relevant even as frameworks churn.
