import html
import os
import time
import uuid

import pandas as pd
import streamlit as st

from crag import config
from crag.baseline import answer_baseline
from crag.core import ingest_pdfs, list_sources, reset_index
from crag.corrective import answer_corrective

APP_NAME = "UniAssist"
SUGGESTIONS = [
    (":material/menu_book:", "Core modules", "What are the core subjects in the Computer Science degree?"),
    (":material/flag:", "Programme aims", "What is the aim of the Computer Science degree programme?"),
    (":material/tag:", "Module codes", "What is the module code for Cryptography?"),
    (":material/gavel:", "Exam rules", "What are the rules for repeating a failed module?"),
]

# Inline SVG icons (Lucide, ISC licence) for the custom HTML parts of the page
ICONS = {
    "cap": '<path d="M21.42 10.922a1 1 0 0 0-.019-1.838L12.83 5.18a2 2 0 0 0-1.66 0L2.6 9.08a1 1 0 0 0 0 1.832l8.57 3.908a2 2 0 0 0 1.66 0z"/><path d="M22 10v6"/><path d="M6 12.5V16a6 3 0 0 0 12 0v-3.5"/>',
    "file": '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M16 13H8"/><path d="M16 17H8"/><path d="M10 9H8"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "shield_x": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m14.5 9.5-5 5"/><path d="m9.5 9.5 5 5"/>',
    "ban": '<circle cx="12" cy="12" r="10"/><path d="m4.9 4.9 14.2 14.2"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "retry": '<path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/>',
    "layers": '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
}


def icon(name, size=14):
    return (f'<svg class="ic" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
            f'stroke-linejoin="round">{ICONS[name]}</svg>')

st.set_page_config(
    page_title=f"{APP_NAME} · University Assistant",
    page_icon=":material/school:",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------- styles
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, .stMarkdown, button, input, textarea {
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif !important;
}
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 780px; padding-top: 1.5rem; padding-bottom: 8rem; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: #171717; border-right: 1px solid #262626; }
.ic { flex-shrink: 0; vertical-align: -2px; }
.brand { display: flex; align-items: center; gap: .55rem; font-size: 1.15rem; font-weight: 700;
         padding: .25rem .5rem 1rem; color: #fff; }
.brand .logo { display: inline-flex; align-items: center; justify-content: center; width: 30px;
               height: 30px; border-radius: 8px; background: #10a37f; color: #fff; }
.brand .logo .ic { vertical-align: 0; }
.brand .accent { color: #10a37f; }
.side-label { font-size: .72rem; font-weight: 600; color: #8e8e8e; text-transform: uppercase;
              letter-spacing: .06em; margin: 1.1rem .5rem .35rem; }

[data-testid="stSidebar"] .stButton button {
    background: transparent; border: none; color: #ececec; border-radius: 10px;
    padding: .45rem .75rem; min-height: 0; font-size: .9rem; font-weight: 400;
    justify-content: flex-start;
}
[data-testid="stSidebar"] .stButton button > div { justify-content: flex-start; }
[data-testid="stSidebar"] .stButton button p {
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: left;
}
[data-testid="stSidebar"] .stButton button:hover { background: #262626; }
.st-key-new_chat button { border: 1px solid #333 !important; font-weight: 500 !important; }
.st-key-history [data-testid="stBaseButton-primary"] { background: #2f2f2f !important; }
.doc-item { display: flex; align-items: center; gap: .45rem; font-size: .85rem; color: #c5c5c5;
            padding: .2rem .5rem; }
.doc-item span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* ---------- welcome screen ---------- */
.hero { text-align: center; margin: 14vh 0 2rem; }
.hero h1 { font-size: 2rem; font-weight: 600; color: #fff; margin-bottom: .4rem; }
.hero p { color: #9b9b9b; font-size: .95rem; }
.st-key-suggestions .stButton button {
    background: transparent; border: 1px solid #383838; border-radius: 16px;
    color: #d6d6d6; padding: .9rem 1rem; min-height: 5.2rem; justify-content: flex-start;
}
.st-key-suggestions .stButton button > div { justify-content: flex-start; text-align: left; }
.st-key-suggestions .stButton button p { text-align: left; }
.st-key-suggestions .stButton button:hover { background: #2a2a2a; border-color: #4a4a4a; }

/* ---------- messages ---------- */
[data-testid="stChatMessage"] { background: transparent !important; padding: .6rem 0; gap: .9rem; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { flex-direction: row-reverse; }
[data-testid="stChatMessageAvatarUser"] { display: none !important; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    background: #303030; border-radius: 22px; padding: .65rem 1.15rem;
    max-width: 78%; flex: 0 1 auto; margin-left: auto;
}
[data-testid="stChatMessageContent"] p { line-height: 1.7; font-size: .97rem; }

.sources { display: flex; flex-wrap: wrap; gap: .4rem; margin: .6rem 0 .2rem; }
.chip { display: inline-flex; align-items: center; gap: .35rem; background: #2a2a2a;
        border: 1px solid #3a3a3a; border-radius: 999px; padding: .18rem .7rem;
        font-size: .76rem; color: #cfcfcf; }
.meta { display: flex; flex-wrap: wrap; align-items: center; gap: .9rem; font-size: .75rem;
        color: #8e8e8e; margin-top: .4rem; }
.meta > span { display: inline-flex; align-items: center; gap: .3rem; }
.abstain { display: flex; align-items: flex-start; gap: .6rem; border: 1px solid #5c4a1e;
           background: #2b2414; color: #f2d48a; border-radius: 12px; padding: .75rem 1rem;
           font-size: .93rem; }
.abstain .ic { margin-top: 2px; }
.badge { display: inline-flex !important; align-items: center; gap: .3rem; font-size: .7rem;
         font-weight: 600; padding: .15rem .5rem; border-radius: 6px; }
.chunk { background: #1b1b1b; border: 1px solid #2f2f2f; border-radius: 10px; padding: .7rem .9rem;
         margin: .5rem 0; font-size: .8rem; line-height: 1.55; color: #b8b8b8; }
.chunk-head { display: flex; align-items: center; gap: .35rem; font-weight: 600; color: #e0e0e0;
              margin-bottom: .35rem; }
.badge.ok { background: #12392e; color: #4fd1a5; }
.badge.warn { background: #3a2f12; color: #f2c14e; }
.badge.bad { background: #3d1a1a; color: #f48b8b; }

[data-testid="stExpander"] details { border: 1px solid #2f2f2f !important; border-radius: 12px !important; }
[data-testid="stExpander"] summary { font-size: .85rem; color: #b4b4b4; }

/* ---------- input box ---------- */
[data-testid="stBottom"] > div { background: #212121; }
[data-testid="stChatInput"] {
    background: #303030 !important; border: 1px solid #3c3c3c !important;
    border-radius: 26px !important;
}
[data-testid="stChatInput"] textarea { font-size: .97rem; }
.disclaimer { position: fixed; bottom: .35rem; left: 0; right: 0; text-align: center;
              font-size: .72rem; color: #7a7a7a; z-index: 100; pointer-events: none; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------- state
def new_chat():
    current = st.session_state.get("current")
    if current and not st.session_state.chats[current]["messages"]:
        return  # already on an empty chat
    cid = uuid.uuid4().hex[:8]
    st.session_state.chats[cid] = {"title": "New chat", "messages": []}
    st.session_state.current = cid


def select_chat(cid):
    st.session_state.current = cid


def ask(question):
    st.session_state.pending = question


if "chats" not in st.session_state:
    st.session_state.chats = {}
    new_chat()
st.session_state.setdefault("pending", None)
st.session_state.setdefault("mode", "Corrective RAG")
st.session_state.setdefault("max_retries", config.MAX_RETRIES)
st.session_state.setdefault("show_trace", True)


def save_and_ingest(files):
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    paths = []
    for f in files:
        path = os.path.join(config.UPLOAD_DIR, f.name)
        with open(path, "wb") as out:
            out.write(f.getbuffer())
        paths.append(path)
    return ingest_pdfs(paths), len(paths)


# ----------------------------------------------------------------- input (pinned to bottom)
prompt = st.chat_input(
    "Ask anything about your university documents",
    accept_file="multiple",
    file_type=["pdf"],
)
question = None
if prompt:
    if prompt.files:
        with st.spinner(f"Indexing {len(prompt.files)} PDF(s)…"):
            n_chunks, n_files = save_and_ingest(prompt.files)
        st.toast(f"Added {n_files} document(s) · {n_chunks} chunks", icon=":material/check_circle:")
    question = (prompt.text or "").strip() or None
if st.session_state.pending:
    question, st.session_state.pending = st.session_state.pending, None

chat = st.session_state.chats[st.session_state.current]
if question:
    chat["messages"].append({"role": "user", "content": question})
    if chat["title"] == "New chat":
        chat["title"] = question if len(question) <= 38 else question[:38] + "…"

st.markdown(
    '<div class="disclaimer">Answers are generated from your uploaded documents. '
    "Check important information.</div>",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f'<div class="brand"><span class="logo">{icon("cap", 18)}</span>'
                f'<span>Uni<span class="accent">Assist</span></span></div>', unsafe_allow_html=True)
    st.button("New chat", key="new_chat", icon=":material/edit_square:", on_click=new_chat,
              use_container_width=True)

    st.markdown('<div class="side-label">Chats</div>', unsafe_allow_html=True)
    with st.container(key="history"):
        for cid, c in reversed(list(st.session_state.chats.items())):
            if not c["messages"] and cid != st.session_state.current:
                continue
            st.button(
                c["title"], key=f"chat_{cid}", on_click=select_chat, args=(cid,),
                use_container_width=True,
                type="primary" if cid == st.session_state.current else "secondary",
            )

    st.markdown('<div class="side-label">Workspace</div>', unsafe_allow_html=True)
    try:
        sources = list_sources()
    except Exception:
        sources = []

    with st.expander(f"Knowledge base · {len(sources)}", icon=":material/library_books:"):
        files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True,
                                 label_visibility="collapsed")
        if files and st.button("Add to knowledge base", type="primary", use_container_width=True):
            with st.spinner("Indexing…"):
                n_chunks, n_files = save_and_ingest(files)
            st.toast(f"Added {n_files} document(s) · {n_chunks} chunks", icon=":material/check_circle:")
            st.rerun()
        for s in sources:
            st.markdown(f'<div class="doc-item">{icon("file")}<span>{html.escape(s)}</span></div>',
                        unsafe_allow_html=True)
        if sources and st.button("Clear knowledge base", icon=":material/delete:",
                                 use_container_width=True):
            reset_index()
            st.rerun()

    with st.expander("Settings", icon=":material/tune:"):
        st.selectbox("Pipeline", ["Corrective RAG", "Baseline RAG", "Compare both"], key="mode")
        st.slider("Max retries", 0, 4, key="max_retries")
        st.toggle("Show reasoning trace", key="show_trace")


# ----------------------------------------------------------------- rendering helpers
def stream_words(text):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.012)


def verification_badge(res):
    v = res["trace"].get("verification_after_regen") or res["trace"].get("verification")
    if res["abstained"]:
        return f'<span class="badge warn">{icon("ban", 12)}ABSTAINED</span>'
    if not v:
        if res["pipeline"] == "baseline":
            return f'<span class="badge bad">{icon("shield_x", 12)}NOT VERIFIED</span>'
        return ""
    if v["supported"]:
        return f'<span class="badge ok">{icon("shield", 12)}VERIFIED · {v["support_score"]:.0%}</span>'
    return f'<span class="badge bad">{icon("shield_x", 12)}LOW SUPPORT · {v["support_score"]:.0%}</span>'


def render_answer(res, stream=False):
    if res["abstained"]:
        st.markdown(f'<div class="abstain">{icon("alert", 18)}<span>{html.escape(res["answer"])}</span></div>',
                    unsafe_allow_html=True)
    elif stream:
        st.write_stream(stream_words(res["answer"]))
    else:
        st.markdown(res["answer"])

    seen, chips = set(), []
    for d in res["docs"]:
        label = f'{d.metadata.get("source")} · p.{d.metadata.get("page")}'
        if label not in seen:
            seen.add(label)
            chips.append(f'<span class="chip">{icon("file", 12)}{html.escape(label)}</span>')
    if chips and not res["abstained"]:
        st.markdown(f'<div class="sources">{"".join(chips)}</div>', unsafe_allow_html=True)

    retries = res["retries"]
    st.markdown(
        f'<div class="meta">{verification_badge(res)}'
        f'<span>{icon("layers", 12)}{res["pipeline"].title()} RAG</span>'
        f'<span>{icon("clock", 12)}{res["latency"]:.1f}s</span>'
        f'<span>{icon("retry", 12)}{retries} retr{"y" if retries == 1 else "ies"}</span></div>',
        unsafe_allow_html=True,
    )

    if st.session_state.show_trace and res["pipeline"] == "corrective":
        with st.expander("Show reasoning", icon=":material/account_tree:"):
            for a in res["trace"].get("attempts", []):
                st.markdown(f"**Attempt {a['attempt'] + 1}** · `{a['query']}` · k={a['k']} → **{a['verdict']}**")
                if a.get("grades"):
                    st.dataframe(pd.DataFrame(a["grades"]), use_container_width=True, hide_index=True)
            for key, title in [("verification", "Answer verification"),
                               ("verification_after_regen", "After regeneration")]:
                v = res["trace"].get(key)
                if v:
                    st.markdown(f"**{title}** · {v['support_score']:.0%} of sentences supported")
                    if v.get("checks"):
                        st.dataframe(pd.DataFrame(v["checks"]), use_container_width=True, hide_index=True)
            st.caption(f"Final action: {res['trace'].get('action')}")
            for i, d in enumerate(res["docs"], 1):
                preview = " ".join(d.page_content.split())  # PDF tables put every cell on its own line
                st.markdown(
                    f'<div class="chunk"><div class="chunk-head">{icon("file", 12)}'
                    f'[{i}] {html.escape(str(d.metadata.get("source")))} · page {d.metadata.get("page")}</div>'
                    f'{html.escape(preview[:600])}{"…" if len(preview) > 600 else ""}</div>',
                    unsafe_allow_html=True,
                )


def render_results(results, stream=False):
    if len(results) == 1:
        render_answer(results[0], stream)
        return
    tabs = st.tabs([f"{r['pipeline'].title()} RAG" for r in results])
    for tab, res in zip(tabs, results):
        with tab:
            render_answer(res, stream)


# ----------------------------------------------------------------- main area
if not chat["messages"]:
    st.markdown(
        '<div class="hero"><h1>What can I help you find?</h1>'
        "<p>Ask questions about handbooks, regulations and course documents. "
        "Every answer is checked against the source.</p></div>",
        unsafe_allow_html=True,
    )
    if not sources:
        st.info("Your knowledge base is empty. Attach PDFs with the + button below or from the sidebar.",
                icon=":material/info:")
    with st.container(key="suggestions"):
        cols = st.columns(2)
        for i, (ic, label, q) in enumerate(SUGGESTIONS):
            with cols[i % 2]:
                st.button(f"**{label}**  \n{q}", key=f"sugg_{i}", icon=ic, on_click=ask, args=(q,),
                          use_container_width=True)
else:
    for msg in chat["messages"]:
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(msg["content"])
        else:
            with st.chat_message("assistant", avatar=":material/school:"):
                render_results(msg["results"])

    # Generate a reply if the last message is an unanswered question
    if chat["messages"][-1]["role"] == "user":
        q = chat["messages"][-1]["content"]
        mode = st.session_state.mode
        with st.chat_message("assistant", avatar=":material/school:"):
            start = time.perf_counter()
            with st.status("Searching your documents…", expanded=False) as status:
                results = []
                if mode in ("Corrective RAG", "Compare both"):
                    status.update(label="Retrieving and grading evidence…")
                    results.append(answer_corrective(q, max_retries=st.session_state.max_retries))
                if mode in ("Baseline RAG", "Compare both"):
                    status.update(label="Running baseline retrieval…")
                    results.append(answer_baseline(q))
                status.update(label=f"Done in {time.perf_counter() - start:.1f}s",
                              state="complete", expanded=False)
            render_results(results, stream=True)
        chat["messages"].append({"role": "assistant", "results": results})
