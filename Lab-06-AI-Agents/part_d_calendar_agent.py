import os
from datetime import datetime, timezone, timedelta
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

SCOPES = ["https://www.googleapis.com/auth/calendar"]
SL_TZ = timezone(timedelta(hours=5, minutes=30))


def get_calendar_service():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)
        with open("token.json", "w") as token:
            token.write(creds.to_json())

    return build("calendar", "v3", credentials=creds)


@tool
def check_today_schedule() -> str:
    """Check all events scheduled for today on Google Calendar."""
    service = get_calendar_service()
    now = datetime.now(SL_TZ)
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    end_of_day = now.replace(hour=23, minute=59, second=59, microsecond=0).isoformat()

    events_result = (
        service.events()
        .list(
            calendarId="primary",
            timeMin=start_of_day,
            timeMax=end_of_day,
            singleEvents=True,
            orderBy="startTime",
        )
        .execute()
    )
    events = events_result.get("items", [])

    if not events:
        return f"No events scheduled for today ({now.strftime('%Y-%m-%d')})."

    lines = []
    for e in events:
        start = e["start"].get("dateTime", e["start"].get("date"))
        lines.append(f"- {e.get('summary', 'Untitled')} ({start})")
    return "\n".join(lines)


@tool
def create_calendar_event(
    title: str,
    date: str,
    start_time: str,
    duration_minutes: int = 60,
) -> str:
    """Create a new Google Calendar event.
    date must be YYYY-MM-DD (e.g. 2026-12-02).
    start_time must be 24-hour HH:MM (e.g. 10:00 or 14:30).
    """
    service = get_calendar_service()
    start_dt = datetime.strptime(f"{date} {start_time}", "%Y-%m-%d %H:%M").replace(tzinfo=SL_TZ)
    end_dt = start_dt + timedelta(minutes=duration_minutes)

    event_body = {
        "summary": title,
        "start": {"dateTime": start_dt.isoformat(), "timeZone": "Asia/Colombo"},
        "end": {"dateTime": end_dt.isoformat(), "timeZone": "Asia/Colombo"},
    }
    created = service.events().insert(calendarId="primary", body=event_body).execute()
    return f"Created event '{title}' on {date} at {start_time} (Link: {created.get('htmlLink')})"

llm = ChatOllama(model="llama3.2:3b", temperature=0)
tools = [check_today_schedule, create_calendar_event]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

today_str = datetime.now(SL_TZ).strftime("%Y-%m-%d (%A)")
system_msg = SystemMessage(
    content=(
        f"You are a University AI Assistant connected to Google Calendar. Today is {today_str}. "
        "Use check_today_schedule ONLY when asked about today's schedule. "
        "Use create_calendar_event when asked to add or schedule an event, converting dates to YYYY-MM-DD and 24-hour HH:MM. "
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
            print(f"[TOOL RESULT] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        return llm_with_tools.invoke(messages).content

    return response.content


if __name__ == "__main__":
    print(" GOOGLE CALENDAR AGENT (PART D ) ")
    print("Type 'exit' to quit\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in ["exit", "quit"]:
            break
        if not q:
            continue
        print(f"\nAgent: {run_agent(q)}\n")