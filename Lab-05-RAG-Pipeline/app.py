import html
import re

import streamlit as st

from ingest import ingest_pdf, list_documents
from rag_pipeline import ask_university
from advanced_rag import ask_advanced
from rag_pipeline import ask_university
from advanced_rag import ask_advanced

st.set_page_config(
    page_title="University AI Assistant",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded",
)

SUGGESTED_QUESTIONS = [
    "What are the requirements to graduate with honours?",
    "How is the final GPA calculated?",
    "What happens if I fail a module?",
    "How many credits are needed for the degree?",
]

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&display=swap');

        :root {
            --navy: #1E3A5F;
            --navy-deep: #13263F;
            --gold: #C08A2E;
            --ink: #1C2430;
            --muted: #6B7280;
            --line: #E4DFD4;
            --paper: #FFFFFF;
        }

        html, body, [class*="st-"], .stMarkdown, button, input, textarea {
            font-family: 'Inter', system-ui, sans-serif;
        }
        .material-symbols-rounded,
        [data-testid="stIconMaterial"],
        [data-testid="stSidebar"] .material-symbols-rounded {
            font-family: 'Material Symbols Rounded' !important;
            font-weight: normal;
            font-style: normal;
            line-height: 1;
            letter-spacing: normal;
            text-transform: none;
            white-space: nowrap;
            font-feature-settings: 'liga';
            -webkit-font-smoothing: antialiased;
        }
        h1, h2, h3, .serif {
            font-family: 'Source Serif 4', Georgia, serif !important;
            letter-spacing: -0.01em;
        }

        #MainMenu, footer, [data-testid="stDecoration"] { display: none; }
        [data-testid="stHeader"] { background: transparent; }

        .block-container {
            max-width: 920px;
            padding-top: 2.25rem;
            padding-bottom: 6rem;
        }

        /* ---------- Top bar ---------- */
        .topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1.75rem;
            border-radius: 14px;
            background: linear-gradient(120deg, var(--navy-deep), var(--navy) 70%, #2B4F7E);
            color: #fff;
            box-shadow: 0 8px 24px -12px rgba(19, 38, 63, 0.55);
        }
        .brand { display: flex; align-items: center; gap: 0.9rem; }
        .crest {
            display: grid;
            place-items: center;
            width: 44px;
            height: 44px;
            border-radius: 11px;
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.18);
            color: #F2C97D;
        }
        .crest .material-symbols-rounded { font-size: 26px; }
        .brand-title {
            font-family: 'Source Serif 4', Georgia, serif;
            font-size: 1.35rem;
            font-weight: 700;
            line-height: 1.15;
        }
        .brand-sub { font-size: 0.82rem; color: rgba(255, 255, 255, 0.68); }
        .status {
            display: flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.16);
            font-size: 0.78rem;
            white-space: nowrap;
        }
        .status .dot {
            width: 7px; height: 7px; border-radius: 50%;
            background: #5BD08A;
            box-shadow: 0 0 0 3px rgba(91, 208, 138, 0.22);
        }
        .status.off .dot { background: #F2C97D; box-shadow: 0 0 0 3px rgba(242, 201, 125, 0.22); }

        /* ---------- Welcome state ---------- */
        .welcome {
            text-align: center;
            padding: 2.5rem 1rem 1.25rem;
        }
        .welcome h2 {
            font-size: 2rem;
            margin: 0 0 0.5rem;
            color: var(--ink);
        }
        .welcome p {
            max-width: 520px;
            margin: 0 auto;
            color: var(--muted);
            font-size: 0.98rem;
        }
        .eyebrow {
            display: inline-block;
            margin-bottom: 0.85rem;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            background: rgba(192, 138, 46, 0.12);
            color: #8A5F17;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .suggest-label {
            margin: 1.5rem 0 0.6rem;
            color: var(--muted);
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        /* Suggested question cards */
        .st-key-suggestions button {
            justify-content: flex-start;
            min-height: 3.6rem;
            padding: 0.75rem 1rem;
            text-align: left;
            background: var(--paper);
            border: 1px solid var(--line);
            color: var(--ink);
            font-weight: 500;
            transition: border-color .15s, box-shadow .15s, transform .15s;
        }
        .st-key-suggestions button:hover {
            border-color: var(--navy);
            color: var(--navy);
            box-shadow: 0 6px 16px -10px rgba(30, 58, 95, 0.5);
            transform: translateY(-1px);
        }
        .st-key-suggestions button > div {
            justify-content: flex-start;
            width: 100%;
        }
        .st-key-suggestions button p { text-align: left; }

        /* ---------- Chat ---------- */
        [data-testid="stChatMessage"] {
            background: transparent;
            padding: 0.4rem 0;
            gap: 0.85rem;
        }
        [data-testid="stChatMessageContent"][aria-label*="assistant"] {
            padding: 1rem 1.2rem;
            border-radius: 4px 14px 14px 14px;
            background: var(--paper);
            border: 1px solid var(--line);
            box-shadow: 0 1px 2px rgba(28, 36, 48, 0.04);
        }
        [data-testid="stChatMessageContent"][aria-label*="user"] {
            padding: 0.7rem 1.1rem;
            border-radius: 14px 4px 14px 14px;
            background: #E7ECF3;
        }
        [data-testid="stChatMessageAvatarCustom"] {
            width: 2.1rem;
            height: 2.1rem;
            border-radius: 9px;
            background: #D9D2C3;
            color: var(--ink);
        }
        [data-testid="stChatMessage"]:has([aria-label*="assistant"]) [data-testid="stChatMessageAvatarCustom"] {
            background: var(--navy);
        }
        [data-testid="stChatMessage"]:has([aria-label*="assistant"]) [data-testid="stChatMessageAvatarCustom"] [data-testid="stIconMaterial"] {
            color: #F2C97D;
        }

        [data-testid="stBottomBlockContainer"] {
            max-width: 920px;
            padding-bottom: 1.5rem;
        }
        [data-testid="stChatInput"],
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] textarea {
            background: var(--paper);
        }
        [data-testid="stChatInput"] {
            border-radius: 14px;
            box-shadow: 0 8px 28px -14px rgba(28, 36, 48, 0.35);
        }

        /* Citations */
        .sources {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-top: 0.9rem;
            padding-top: 0.8rem;
            border-top: 1px dashed var(--line);
        }
        .sources-label {
            width: 100%;
            color: var(--muted);
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .chip {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            max-width: 100%;
            padding: 0.3rem 0.65rem;
            border-radius: 8px;
            background: #F4F1EA;
            border: 1px solid var(--line);
            font-size: 0.8rem;
            color: var(--ink);
        }
        .chip b {
            display: grid;
            place-items: center;
            min-width: 1.25rem;
            height: 1.25rem;
            border-radius: 5px;
            background: var(--navy);
            color: #fff;
            font-size: 0.68rem;
        }
        .chip .name {
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            max-width: 200px;
        }
        .chip .page { color: var(--muted); white-space: nowrap; }

        /* ---------- Sidebar ---------- */
        [data-testid="stSidebar"] { border-right: 1px solid var(--line); }
        [data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
        .side-title {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            margin: 0 0 0.2rem;
            font-family: 'Source Serif 4', Georgia, serif;
            font-size: 1.2rem;
            font-weight: 700;
            color: var(--ink);
        }
        .side-title .material-symbols-rounded { color: var(--gold); font-size: 22px; }
        .side-note { color: var(--muted); font-size: 0.82rem; margin-bottom: 1rem; }
        .side-section {
            margin: 1.4rem 0 0.6rem;
            color: var(--muted);
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .stats {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.5rem;
            margin-bottom: 0.25rem;
        }
        .stat {
            padding: 0.7rem 0.8rem;
            border-radius: 10px;
            background: #F7F5F0;
            border: 1px solid var(--line);
        }
        .stat .v { font-size: 1.25rem; font-weight: 700; color: var(--navy); line-height: 1.1; }
        .stat .k { font-size: 0.72rem; color: var(--muted); }
        .doc {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding: 0.55rem 0.65rem;
            margin-bottom: 0.4rem;
            border-radius: 10px;
            border: 1px solid var(--line);
            background: #FFFFFF;
        }
        .doc .icon {
            display: grid;
            place-items: center;
            flex: none;
            width: 30px; height: 30px;
            border-radius: 7px;
            background: #FBEFEF;
            color: #B4413C;
        }
        .doc .icon .material-symbols-rounded { font-size: 18px; }
        .doc .meta { min-width: 0; }
        .doc .title {
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            font-size: 0.84rem;
            font-weight: 500;
            color: var(--ink);
        }
        .doc .size { font-size: 0.72rem; color: var(--muted); }
        .empty-docs {
            padding: 1rem;
            border-radius: 10px;
            border: 1px dashed var(--line);
            color: var(--muted);
            font-size: 0.84rem;
            text-align: center;
        }
        [data-testid="stFileUploaderDropzone"] {
            background: #FAF8F4;
            border: 1.5px dashed #CFC7B6;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def display_name(path):
    """Strip the content-hash prefix that ingest adds to saved filenames."""
    name = re.sub(r"^[0-9a-f]{12}_", "", path.name)
    return name.rsplit(".", 1)[0].replace("_", " ").strip()


def format_size(num_bytes):
    for unit in ("B", "KB", "MB"):
        if num_bytes < 1024:
            return f"{num_bytes:.0f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} GB"


def render_sources(sources):
    """Render retrieved references as compact citation chips."""
    if not sources:
        return

    chips = "".join(
        f"<span class='chip'><b>{index}</b>"
        f"<span class='name'>{html.escape(source['document'])}</span>"
        f"<span class='page'>p. {source['page']}</span></span>"
        for index, source in enumerate(sources, start=1)
    )
    st.markdown(
        f"<div class='sources'><div class='sources-label'>Sources</div>{chips}</div>",
        unsafe_allow_html=True,
    )

def render_steps(steps):
    if steps:
        with st.expander("Retrieval steps"):
            for s in steps:
                st.markdown("- " + s)


if "messages" not in st.session_state:
    st.session_state.messages = []

documents = list_documents()


# Sidebar: Document management
with st.sidebar:
    st.markdown(
        "<div class='side-title'><span class='material-symbols-rounded'>"
        "library_books</span>Knowledge base</div>"
        "<div class='side-note'>Documents the assistant uses to answer.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='side-section'>Retrieval settings</div>", unsafe_allow_html=True)
    use_advanced = st.toggle("Advanced RAG (Lecture 5)", value=True)
    opt_hybrid = st.checkbox("Hybrid search (BM25 + dense)", value=True, disabled=not use_advanced)
    opt_expansion = st.checkbox("Query expansion", value=False, disabled=not use_advanced)
    opt_hyde = st.checkbox("HyDE", value=False, disabled=not use_advanced)
    opt_multihop = st.checkbox("Multi-hop retrieval", value=False, disabled=not use_advanced)
    opt_compression = st.checkbox("Contextual compression", value=True, disabled=not use_advanced)

    total_size = sum(doc.stat().st_size for doc in documents)
    st.markdown(
        f"<div class='stats'>"
        f"<div class='stat'><div class='v'>{len(documents)}</div>"
        f"<div class='k'>Documents</div></div>"
        f"<div class='stat'><div class='v'>{format_size(total_size)}</div>"
        f"<div class='k'>Indexed size</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='side-section'>Add documents</div>", unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Upload university PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if st.button(
        "Process documents",
        type="primary",
        icon=":material/upload_file:",
        use_container_width=True,
        disabled=not uploaded_files,
    ):
        progress = st.progress(0, text="Starting…")

        for i, uploaded_file in enumerate(uploaded_files):
            try:
                progress.progress(
                    i / len(uploaded_files),
                    text=f"Indexing {uploaded_file.name}",
                )
                message = ingest_pdf(uploaded_file)
                st.success(message, icon=":material/check_circle:")

            except Exception as e:
                st.error(
                    f"Failed: {uploaded_file.name} - {e}",
                    icon=":material/error:",
                )

        progress.progress(1.0, text="Done")
        documents = list_documents()

    st.markdown("<div class='side-section'>Stored documents</div>", unsafe_allow_html=True)

    if documents:
        st.markdown(
            "".join(
                f"<div class='doc' title='{html.escape(doc.name)}'>"
                f"<div class='icon'><span class='material-symbols-rounded'>"
                f"picture_as_pdf</span></div>"
                f"<div class='meta'><div class='title'>{html.escape(display_name(doc))}</div>"
                f"<div class='size'>{format_size(doc.stat().st_size)}</div></div>"
                f"</div>"
                for doc in documents
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='empty-docs'>No documents yet.<br>"
            "Upload a PDF above to get started.</div>",
            unsafe_allow_html=True,
        )

    if st.session_state.messages:
        st.markdown("<div class='side-section'>Conversation</div>", unsafe_allow_html=True)
        if st.button(
            "New conversation",
            icon=":material/add_comment:",
            use_container_width=True,
        ):
            st.session_state.messages = []
            st.rerun()


# Top bar
status_class = "" if documents else " off"
status_text = (
    f"{len(documents)} document{'s' if len(documents) != 1 else ''} ready"
    if documents
    else "No documents indexed"
)
st.markdown(
    f"""
    <div class="topbar">
        <div class="brand">
            <div class="crest"><span class="material-symbols-rounded">school</span></div>
            <div>
                <div class="brand-title">University AI Assistant</div>
                <div class="brand-sub">Answers grounded in official university documents</div>
            </div>
        </div>
        <div class="status{status_class}"><span class="dot"></span>{status_text}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

ASSISTANT_AVATAR = ":material/school:"
USER_AVATAR = ":material/person:"

# Welcome state with suggested questions
suggested = None
if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome">
            <span class="eyebrow">Knowledge search</span>
            <h2>How can I help you today?</h2>
            <p>Ask about programmes, regulations, grading or awards. Every answer
            cites the pages it came from.</p>
        </div>
        <div class="suggest-label">Try asking</div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="suggestions"):
        cols = st.columns(2)
        for i, prompt in enumerate(SUGGESTED_QUESTIONS):
            if cols[i % 2].button(
                prompt,
                key=f"suggest_{i}",
                icon=":material/arrow_outward:",
                use_container_width=True,
            ):
                suggested = prompt

# Display conversation history
for message in st.session_state.messages:
    avatar = ASSISTANT_AVATAR if message["role"] == "assistant" else USER_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        render_sources(message.get("sources", []))

        render_steps(message.get("steps", []))

question = st.chat_input(
    "Ask a question about the university..."
) or suggested

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Rerun so the new message renders in the history (and the welcome
    # panel disappears) before the answer is generated
    st.session_state.pending = True
    st.rerun()

if st.session_state.pop("pending", False):
    question = st.session_state.messages[-1]["content"]

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        with st.spinner("Searching university documents..."):
            try:
                if use_advanced:
                    result = ask_advanced(
                        question,
                        hybrid=opt_hybrid,
                        expansion=opt_expansion,
                        hyde=opt_hyde,
                        multihop=opt_multihop,
                        compression=opt_compression,
                    )
                else:
                    result = ask_university(question)

                st.markdown(result["answer"])
                render_sources(result["sources"])
                render_steps(result.get("steps", []))

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "steps": result.get("steps", []),
                })
            except Exception as exc:
                st.error(f"Sorry, I couldn't answer that question: {exc}")