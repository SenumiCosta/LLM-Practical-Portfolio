import sqlite3
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
import subprocess
import time
import pyautogui
import pygetwindow as gw

DB_PATH = "student_memory.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS memories ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "fact TEXT UNIQUE, "
        "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
    )
    conn.commit()
    conn.close()


def save_memory(fact: str):
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("INSERT OR IGNORE INTO memories (fact) VALUES (?)", (fact.strip(),))
        conn.commit()
    finally:
        conn.close()


def get_all_memories():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT fact FROM memories ORDER BY id DESC").fetchall()
    conn.close()
    return [r[0] for r in rows]

@tool
def open_calculator(expression: str) -> str:
    """Open Windows Calculator and calculate a math expression like 12*8."""
    clean_expr = expression.replace("x", "*").replace("×", "*").replace(" ", "")
    subprocess.Popen("calc.exe")
    time.sleep(1.5)

    windows = gw.getWindowsWithTitle("Calculator")
    if windows:
        try:
            windows[0].activate()
            time.sleep(0.5)
        except Exception:
            pass

    pyautogui.press("escape")
    pyautogui.write(clean_expr, interval=0.1)
    pyautogui.press("enter")

    try:
        ans = eval(clean_expr, {"__builtins__": None}, {})
        return f"Entered {clean_expr} in Windows Calculator. Result = {ans}"
    except Exception:
        return f"Entered {clean_expr} in Windows Calculator."


@tool
def search_student_memory(query: str) -> str:
    """Search previously saved user facts (name, degree, preferences) from SQLite memory."""
    facts = get_all_memories()
    if not facts:
        return "No saved memories yet."

    words = [w.lower() for w in query.split() if len(w) > 2]
    matched = [f for f in facts if any(w in f.lower() for w in words)]
    return "\n".join(matched if matched else facts)


llm = ChatOllama(model="llama3.2:3b", temperature=0)
tools = [open_calculator, search_student_memory]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

system_msg = SystemMessage(
    content=(
        "You are a student AI assistant with short-term and long-term memory. "
        "Use open_calculator for math. Use search_student_memory when the user asks "
        "about themselves (name, degree, preferences). Never print raw JSON tool examples."
    )
)

chat_history = []


def extract_and_save_memory(user_text: str):
    prompt = (
        "If the user message shares a personal fact (name, degree, subject, interest), "
        "write that fact in one short sentence (e.g. 'User's name is Alex.'). "
        "If there is no personal fact to remember, reply only: NONE\n\n"
        f"User message: {user_text}"
    )
    res = llm.invoke(prompt).content.strip()
    if res.upper() != "NONE" and len(res) < 120:
        save_memory(res)
        print(f"[MEMORY SAVED] {res}")
    else:
        print("[MEMORY] No new info to save.")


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
            print(f"[TOOL RESULT] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        final_text = llm_with_tools.invoke(messages).content
    else:
        final_text = response.content

    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=final_text))
    print("[SHORT-TERM MEMORY] Conversation updated.")
    return final_text


if __name__ == "__main__":
    init_db()
    print("STUDENT AI AGENT ")
    print("Type 'c' to quit\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in ["c", "quit"]:
            break
        if not q:
            continue
        print(f"\nAgent: {run_agent(q)}\n")