from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen3.5:4b",
    num_ctx=8192,
    temperature=0,
    reasoning=False,  # Flip to True later when testing complex tool chains
)

res = llm.invoke("Reply with exactly: Ollama is ready.")
print(res.content)
