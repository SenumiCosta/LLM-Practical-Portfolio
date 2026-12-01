# Lab 06: Building a Tool-Using AI Agent with Ollama

## Group Activity (Group 3 – Corrective RAG)
The Corrective RAG (CRAG) extension (`crag/`, `app_crag.py`) and evaluation were started as a group activity and completed outside lecture hours:

| Name | Student ID |
|---|---|
| MERINAGE STC | 10967058 |
| EDIRISINGHE EMPC | 10967059 |
| MAPATUNA DS | 10965095 |

## Objective

In this lab I built local tool-using AI agents with Ollama (`llama3.2:3b`) and LangChain across four progressive stages (Parts A–D): Windows desktop automation tools, short-term and SQLite long-term memory, integration with the Lab 05 ChromaDB RAG knowledge base, and Google Calendar API tools using OAuth 2.0.

## Tools Used

* **Local LLM & Embeddings:** Ollama (`llama3.2:3b`, `qwen3-embedding:0.6b`)

* **Agent & RAG Frameworks:** LangChain (`langchain`, `langchain-ollama`, `langchain-chroma`)

* **Desktop & System Tools:** `pyautogui`, `pygetwindow`, `psutil`

* **Memory & Storage:** SQLite (`student_memory.db`), ChromaDB (from Lab 05)

* **External API:** Google Calendar API (`google-api-python-client`, `google-auth-oauthlib`)

## Setup and Run Instructions

1. Activate the Python 3.12 virtual environment (shared with Lab 05) and install the extra packages:

```
.\Lab-05-RAG-Pipeline\rag_env\Scripts\Activate.ps1
pip install pyautogui pygetwindow psutil google-api-python-client google-auth-httplib2 google-auth-oauthlib

```

2. Run each part from the `Lab-06-AI-Agents` folder:

```
cd Lab-06-AI-Agents

# Part A: Calculator agent and multi-tool agent
python part_a_calculator.py
python part_a_multi_tools.py

# Part B: Agent with short-term + SQLite long-term memory
python part_b_memory_agent.py

# Part C: RAG-powered agent (uses Lab 05 ChromaDB)
python part_c_rag_agent.py

# Part D: Google Calendar agent
python part_d_calendar_agent.py

```

3. **Google Calendar setup for Part D (if testing on another machine):**
   `credentials.json` and `token.json` are excluded from Git via `.gitignore` for security. To test Part D with your own Google account, enable the **Google Calendar API** in Google Cloud Console, create an **OAuth Desktop App** client, download the JSON file as `Lab-06-AI-Agents/credentials.json`, and run `python part_d_calendar_agent.py` to complete the browser sign-in once.

## Tasks and Implementation

* **Part A – Calculator & Multi-Tool Agent (`part_a_calculator.py`, `part_a_multi_tools.py`):**
  Started with a single `open_calculator` tool that opens Windows Calculator and enters expressions via `pyautogui`, then expanded the agent with five more tools: `get_date_time`, `open_notepad`, `get_system_info`, `search_files`, and `create_text_file`.

* **Part B – AI Agent with Memory (`part_b_memory_agent.py`):**
  Added short-term conversation history (last 6 messages) plus a SQLite database (`student_memory.db`) that automatically extracts and saves personal facts (name, degree, preferences) and retrieves them across restarts using `search_student_memory`.

* **Part C – RAG-Powered AI Agent (`part_c_rag_agent.py`):**
  Connected the agent to the existing Lab 05 ChromaDB vector store (`../Lab-05-RAG-Pipeline/chroma_db`) via a `search_university_knowledge` tool alongside the calculator and SQLite memory tools.

* **Part D – Google Calendar Agent (`part_d_calendar_agent.py`):**
  Authenticated with Google Calendar API (OAuth 2.0) and added `check_today_schedule` and `create_calendar_event` tools (using `Asia/Colombo` timezone) so the agent can read today's schedule and create new calendar events.

## Results and Evidence

### Part A – Calculator & Multi-Tool Agent

<img src="screenshots/01_part_a_calculator.png" alt="Part A Calculator Agent" width="90%">

Additional tool screenshots in `screenshots/`: `date and time tool.png`, `Notepad tool.png`, `system info tool.png`, `search_files tool.png`, `create_text_file tool.png`.

### Part B – Short-Term & SQLite Long-Term Memory

<img src="screenshots/03_part_b_memory.png" alt="Part B SQLite Memory Agent" width="90%">

### Part C – RAG-Powered University Agent

<img src="screenshots/04_part_c_rag_agent.png" alt="Part C RAG Agent" width="90%">

### Part D – Google Calendar Agent

<img src="screenshots/Google Calender create event.png" alt="Part D Google Calendar Agent" width="90%">

## Observations

* **Tool-calling quirks on a 3B model:** When testing `search_files` with a folder path containing the word `"and"` (`C:\projects\LLM and Gen AI`), `llama3.2:3b` first printed a JSON example in plain text instead of invoking the tool. Tightening the system prompt and quoting the folder path fixed it.

* **Tool overuse when only one tool is bound:** During Part D Step 1 (before adding `create_calendar_event`), the agent kept calling `check_today_schedule` even on follow-up chat messages. Adding a clear rule in the system prompt ("use ONLY when asked about today's schedule") and binding the second tool stopped unnecessary calls.

* **Memory persistence works well across restarts:** Storing extracted facts in SQLite allowed the agent to recall student details in a fresh session, though fact extraction depends on the prompt being strict enough to reply `NONE` on normal questions.

## Learning Outcomes

* Learned how LangChain tool binding (`bind_tools`) and agent execution loops work with a local Ollama model.

* Combined short-term message history, SQLite long-term memory, ChromaDB RAG retrieval, and OAuth-authenticated Google Calendar APIs into working agents.

* Observed practical reliability limits of small (`3B`) models in tool selection and argument formatting.