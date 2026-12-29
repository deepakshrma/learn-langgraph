from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# 1. Initialize the local Ollama model
llm = ChatOllama(
    model="qwen3.5:4b",
    num_ctx=8192,
    temperature=0.7,
    reasoning=False,
)

# 2. Initialize conversation history with a system prompt
messages = [SystemMessage(content="You are a concise, helpful assistant.")]

print("Chat started! Type 'exit' or 'quit' to stop.\n")

# 3. Main CLI loop
while True:
    user_input = input("You: ").strip()

    if not user_input:
        continue
    if user_input.lower() in {"exit", "quit"}:
        print("Goodbye!")
        break

    # Append the user's message to the history
    messages.append(HumanMessage(content=user_input))

    # Stream the assistant's reply token by token
    print("AI: ", end="", flush=True)
    full_response = ""
    for chunk in llm.stream(messages):
        token = chunk.content
        print(token, end="", flush=True)
        full_response += token
    print()  # Newline after streaming finishes

    # Append the completed AI reply back into history
    messages.append(AIMessage(content=full_response))

    # Checkpoint: verify history is growing
    print(f"[debug] len(messages) = {len(messages)}\n")
