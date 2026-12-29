from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph

# 1. Initialize your local model
llm = ChatOllama(
    model="qwen3.5:4b",
    num_ctx=8192,
    temperature=0,
    reasoning=False,  # Keep replies fast; remove if your langchain-ollama version complains
)


# 2. Define the single node
def call_model(state: MessagesState):
    # state["messages"] contains the conversation history passed into this run
    response = llm.invoke(state["messages"])
    # Because MessagesState uses the `add_messages` reducer,
    # returning a list here APPENDS the AI reply rather than overwriting state.
    return {"messages": [response]}


# 3. Build and wire the graph
builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")
builder.add_edge("call_model", END)

app = builder.compile()


def main():
    # Print the graph structure as Mermaid syntax
    print("--- Graph Structure (Mermaid) ---")
    print(app.get_graph().draw_mermaid())
    print("---------------------------------\n")

    print("Single-Node Chat (type 'quit' to exit)")
    print("Note: Every turn starts a fresh state (no memory yet — that's Phase 2!).\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            break

        # Invoke the graph with the current user message
        result = app.invoke({"messages": [HumanMessage(content=user_input)]})

        # Print the latest message (the AI reply)
        ai_message = result["messages"][-1]
        # result = ", ".join(
        #   f"{k}={v}\n" for d in ai_message for k, v in (d.dict().items() if hasattr(d, "dict") else d.__dict__.items())
        #  )
        print(f"AI: {ai_message.content}\n")
        # print(f"AI: {result}\n")

        # Inspect the state so you can see both messages sitting in it
        print(f"[Debug] Messages in state this turn: {len(result['messages'])}\n")


if __name__ == "__main__":
    main()
