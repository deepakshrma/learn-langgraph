from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

# 1. Initialize the local Ollama model
llm = ChatOllama(
    model="qwen3.5:4b",
    num_ctx=8192,
    temperature=0.7,
    reasoning=False,
)

# 2. Define a reusable prompt template with placeholders
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a concise, helpful assistant. User profile:\n{profile}"),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])

# 3. Compose the LCEL chain using the pipe operator (|)
chain = prompt | llm | StrOutputParser()

# Static user profile (in Step 6 / Step 11, this will come from SQLite / Store)
user_profile = (
    "- Name: Deepak\n"
    "- Location: Singapore\n"
    "- Goal: Learning LangChain and LangGraph using local Ollama models."
)

# 4. Separate history list (notice: no SystemMessage inside it anymore!)
history = []

print("Chat started! Type 'exit' or 'quit' to stop.\n")

while True:
    user_input = input("You: ").strip()

    if not user_input:
        continue
    if user_input.lower() in {"exit", "quit"}:
        print("Goodbye!")
        break

    # 5. Stream through the entire chain
    print("AI: ", end="", flush=True)
    full_response = ""
    for chunk in chain.stream({
        "profile": user_profile,
        "history": history,
        "input": user_input,
    }):
        print(chunk, end="", flush=True)
        full_response += chunk
    print()

    # 6. Update history after the turn finishes
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=full_response))

    print(f"[debug] len(history) = {len(history)}\n")