
import subprocess
import time
import pyautogui
import pygetwindow as gw
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage


@tool
def open_calculator(expression: str) -> str:
    """Open Windows Calculator and type a math expression like 7*4 or 25*4."""
    clean_expr = expression.replace("x", "*").replace("×", "*").replace(" ", "")
    print(f"[EXECUTING] Opening Windows Calculator for: {clean_expr}")

    subprocess.Popen("calc.exe")
    time.sleep(1.5)

    # bring calculator window to front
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
        return f"Entered {clean_expr} into Windows Calculator. Result = {ans}"
    except Exception:
        return f"Entered {clean_expr} into Windows Calculator."


llm = ChatOllama(model="llama3.2:3b", temperature=0)
tools = [open_calculator]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

system_msg = SystemMessage(
    content=(
        "You are a helpful assistant. "
        "Whenever the user asks to calculate anything, never calculate it yourself — "
        "always call the open_calculator tool with the math expression."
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
            print(f"[TOOL SELECTED] {name}")
            print(f"[TOOL ARGUMENTS] {args}")

            result = tool_map[name].invoke(args)
            print(f"[TOOL RESULT] {result}")

            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

        final = llm_with_tools.invoke(messages)
        return final.content

    return response.content


if __name__ == "__main__":
    print("Calculator Agent ready (type 'exit' to quit)\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in ["exit", "quit"]:
            break
        if not q:
            continue
        ans = run_agent(q)
        print(f"\nAgent: {ans}\n")