from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from part_b_memory_agent import (
    init_db,
    open_calculator,
    search_student_memory,
    extract_and_save_memory,
)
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
tools = [open_calculator, search_student_memory, search_university_knowledge]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

system_msg = SystemMessage(
    content=(
        "You are a University AI Agent with three tools: "
        "1) open_calculator for math, "
        "2) search_student_memory for user personal info, "
        "3) search_university_knowledge for university courses, modules, and handbook rules. "
        "Always call the right tool directly and never print raw JSON examples."
    )
)

chat_history = []


def run_agent(user_input: str):
    extract_and_save_memory(user_input)

    messages = [system_msg] + chat_history[-6:] + [HumanMessage(content=user_input)]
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
        final_text = llm_with_tools.invoke(messages).content
    else:
        final_text = response.content

    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=final_text))
    return final_text


if __name__ == "__main__":
    init_db()
    print("=== RAG-POWERED UNIVERSITY AI AGENT (PART C) ===")
    print(f"Connected ChromaDB: {CHROMA_DIR}\nType 'exit' to quit\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in ["exit", "quit"]:
            break
        if not q:
            continue
        print(f"\nAgent: {run_agent(q)}\n")