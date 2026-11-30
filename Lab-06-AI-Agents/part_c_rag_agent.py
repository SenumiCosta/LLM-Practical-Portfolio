import os
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

CHROMA_DIR = os.path.abspath(os.path.join("..", "Lab-05-RAG-Pipeline", "chroma_db"))

embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
vectorstore = Chroma(
    collection_name="university_knowledge",
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR,
)


@tool
def search_university_knowledge(query: str) -> str:
    """Search the university handbook and lecture PDFs in ChromaDB for degree, module, or policy questions."""
    print(f"[EXECUTING] Searching university knowledge for: '{query}'...")
    docs = vectorstore.similarity_search(query, k=4)
    if not docs:
        return "No relevant university documents found."

    parts = []
    for d in docs:
        src = d.metadata.get("filename", d.metadata.get("source", "document"))
        page = d.metadata.get("page", 0) + 1
        parts.append(f"Source: {src}, Page: {page}\n{d.page_content[:500]}")
    return "\n\n---\n\n".join(parts)


llm = ChatOllama(model="llama3.2:3b", temperature=0)
tools = [search_university_knowledge]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

system_msg = SystemMessage(
    content=(
        "You are a University AI Agent. "
        "Always call search_university_knowledge for questions about courses, modules, or handbook rules. "
        "Never print raw JSON examples."
    )
)


def run_agent(user_input: str):
    messages = [system_msg, HumanMessage(content=user_input)]
    response = llm_with_tools.invoke(messages)
    messages.append(response)

    if response.tool_calls:
        for call in response.tool_calls:
            name = call["name"]
            args = call["args"]
            print(f"[TOOL SELECTED] {name} | args={args}")
            result = tool_map[name].invoke(args)
            print(f"[TOOL RESULT] {str(result)[:300]}...")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        return llm_with_tools.invoke(messages).content

    return response.content


if __name__ == "__main__":
    print(" RAG AGENT (PART C )")
    print(f"Connected ChromaDB: {CHROMA_DIR}\nType 'exit' to quit\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in ["exit", "quit"]:
            break
        if not q:
            continue
        print(f"\nAgent: {run_agent(q)}\n")