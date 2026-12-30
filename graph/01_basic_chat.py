from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph

# 1. Reuse the exact same local Ollama model from Part 1
llm = ChatOllama(
    model="qwen3.5:4b",
    num_ctx=8192,
    temperature=0.7,
    reasoning=False,
)

SYSTEM_PROMPT = SystemMessage(content="You are a concise, helpful assistant.")


# 2. Define a node (just a Python function: state -> partial state update)
def chatbot_node(state: MessagesState):
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm.invoke(messages)
    # Returning a list appends to state["messages"] via the add_messages reducer
    return {"messages": [response]}


# 3. Build the graph
builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot_node)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# 4. Compile into a runnable app
app = builder.compile()

# 5. Visualize the graph structure
print("--- Graph Mermaid Diagram ---")
print(app.get_graph().draw_mermaid())
print("-----------------------------\n")

# 6. CLI loop (still holding history in a Python list until Step 8 adds Checkpointer)
print("LangGraph basic chat started! Type 'exit' or 'quit' to stop.\n")
messages = []

while True:
    user_input = input("You: ").strip()
    if not user_input:
        continue
    if user_input.lower() in {"exit", "quit"}:
        print("Goodbye!")
        break

    messages.append(HumanMessage(content=user_input))

    # Invoke the graph with the current messages
    result = app.invoke({"messages": messages})

    # The graph returns the updated state dictionary
    messages = result["messages"]
    print(f"AI: {messages[-1].content}")
    print(f"[debug] len(messages) = {len(messages)}\n")
