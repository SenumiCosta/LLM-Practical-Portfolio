import time
import os
import subprocess
from datetime import datetime
import pyautogui
import pygetwindow as gw
import platform
import psutil
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage


@tool
def open_calculator(expression: str) -> str:
    """Open Windows Calculator and calculate a math expression like 25*4."""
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
        return f"Calculated {clean_expr} in Windows Calculator. Result = {ans}"
    except Exception:
        return f"Entered {clean_expr} in Windows Calculator."


@tool
def get_date_time() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")

@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and type the given text."""
    subprocess.Popen("notepad.exe")
    time.sleep(1.5)

    windows = gw.getWindowsWithTitle("Notepad")
    if windows:
        try:
            windows[0].activate()
            time.sleep(0.5)
        except Exception:
            pass

    pyautogui.write(text, interval=0.05)
    return f"Opened Notepad and wrote: {text}"


@tool
def get_system_info() -> str:
    """Get computer specifications: OS, processor, and RAM."""
    ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    return (
        f"OS: {platform.system()} {platform.release()} ({platform.version()})\n"
        f"Processor: {platform.processor()}\n"
        f"CPU Cores: {psutil.cpu_count(logical=True)}\n"
        f"Total RAM: {ram_gb} GB"
    )

@tool
def search_files(directory: str, keyword: str) -> str:
    """Search for files matching a name or extension (like .pdf) in a folder."""
    if not os.path.exists(directory):
        return f"Folder not found: {directory}"

    matches = []
    for root, _, files in os.walk(directory):
        for f in files:
            if keyword.lower() in f.lower():
                matches.append(os.path.join(root, f))
        if len(matches) >= 20:
            break

    if not matches:
        return f"No files matching '{keyword}' found in {directory}"
    return "\n".join(matches[:20])


@tool
def create_text_file(directory: str, filename: str, content: str) -> str:
    """Create a text file with the given filename and content inside a folder."""
    os.makedirs(directory, exist_ok=True)
    full_path = os.path.join(directory, filename)
    with open(full_path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Created file at {full_path}"


llm = ChatOllama(model="llama3.2:3b", temperature=0)
tools = [
    open_calculator,
    get_date_time,
    open_notepad,
    get_system_info,
    search_files,
    create_text_file,
]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

system_msg = SystemMessage(
    content=(
        "You are a Windows assistant. Directly invoke the matching tool for the user's request. "
        "Never print JSON examples or explain how to call a tool in text."
    )
)




def run_agent(user_input):
    messages = [system_msg, HumanMessage(content=user_input)]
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
        return llm_with_tools.invoke(messages).content

    return response.content


if __name__ == "__main__":
    print("Multi-Tool Agent ready (type 'exit' to quit)\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in ["exit", "quit"]:
            break
        if not q:
            continue
        print(f"\nAgent: {run_agent(q)}\n")