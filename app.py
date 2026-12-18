"""Lumen, a pocket librarian for your notes. Run: streamlit run app.py"""
import html, os, time
from collections import Counter
from pathlib import Path
import streamlit as st
from rag.store import KnowledgeBase
from rag.llm import answer, cite, REFUSAL

st.set_page_config(
    page_title="Lumen | Personal Knowledge Assistant",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)
for key in ("GROQ_API_KEY", "LLM_MODEL", "APP_PASSWORD"):
    try:
        os.environ.setdefault(key, st.secrets[key])
    except Exception:
        pass  # not in secrets; an environment variable may exist

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --navy: #102746;
    --blue: #2563EB;
    --cyan: #38BDF8;
    --muted: #64748B;
    --border: #DCE8F5;
}

/* Main application background */
.stApp {
    background:
        radial-gradient(ellipse at 5% 0%, rgba(56,189,248,.13), transparent 35%),
        radial-gradient(ellipse at 95% 15%, rgba(37,99,235,.10), transparent 35%),
        linear-gradient(135deg, #F7FAFF 0%, #EFF6FF 55%, #F8FAFC 100%);
    font-family: 'DM Sans', sans-serif;
}

/* Main content */
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Headings */
h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: #102746;
    letter-spacing: -0.7px;
}

/* Hero section */
.hero {
    position: relative;
    overflow: hidden;
    padding: 2.5rem 2rem;
    margin-bottom: 2rem;
    border-radius: 26px;
    text-align: center;
    background: linear-gradient(120deg, #102746 0%, #174B83 48%, #2563EB 100%);
    box-shadow: 0 15px 40px rgba(30, 80, 150, .19);
}

.hero h1 {
    color: white !important;
    font-family: 'Manrope', sans-serif !important;
    font-size: clamp(2.2rem, 5vw, 3.4rem);
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #DCEBFF !important;
    font-size: 1.05rem;
    margin-top: .7rem;
}

.hero .eyebrow {
    color: #93D8FF;
    font-size: .75rem;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: .8rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #EAF3FF 0%, #F5F9FF 100%);
    border-right: 1px solid #D8E6F5;
}

section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #163B68;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: rgba(255,255,255,.90);
    border: 1px solid #DCE8F5;
    border-radius: 18px;
    padding: 1rem 1.1rem;
    box-shadow: 0 5px 18px rgba(30, 64, 110, .045);
}

/* Buttons */
.stButton > button {
    border-radius: 12px;
    border: 1px solid #CBDDF2;
    background: linear-gradient(135deg, #FFFFFF, #EDF5FF);
    color: #174477;
    font-weight: 600;
    transition: all .2s ease;
}

.stButton > button:hover {
    border-color: #2563EB;
    color: #1D4ED8;
    background: #E6F1FF;
    transform: translateY(-1px);
}

/* Primary buttons */
.stButton > button[kind="primary"] {
    background: linear-gradient(110deg, #174B83, #2563EB);
    color: white;
    border: none;
    box-shadow: 0 5px 14px rgba(37,99,235,.18);
}

/* Inputs */
.stTextInput input,
.stTextArea textarea,
[data-testid="stChatInput"] textarea {
    border: 1px solid #C9DDF2;
    border-radius: 13px;
    background: white;
}

/* Cards and expanders */
[data-testid="stExpander"] {
    border: 1px solid #DCE8F5;
    border-radius: 14px;
    background: rgba(255,255,255,.8);
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,.7);
    border: 1px dashed #9ABDE6;
    border-radius: 15px;
    padding: .5rem;
}

/* Metrics */
[data-testid="stMetric"] {
    background: white;
    padding: 1rem;
    border: 1px solid #DCE8F5;
    border-radius: 16px;
    box-shadow: 0 5px 15px rgba(30,64,110,.04);
}

/* Small labels */
.muted {
    color: #71849D;
    font-size: .8rem;
}

hr {
    border-color: #DCE8F5;
}

#MainMenu, footer {
    visibility: hidden;
}
</style>""", unsafe_allow_html=True)


if os.getenv("APP_PASSWORD") and st.sidebar.text_input("🔑 Password", type="password") != os.environ["APP_PASSWORD"]:
    st.info("Enter the password in the sidebar to come in.")
    st.stop()

kb = KnowledgeBase()
counts = Counter(c["filename"] for c in kb.chunks)
history = st.session_state.setdefault("history", [])

def load_samples():
    with st.spinner("Shelving the sample books..."):
        folder = Path("data/documents")

        if not folder.exists():
            st.warning("No sample documents available. Please upload your own documents.")
            return

        for path in sorted(folder.iterdir()):
            if path.is_file():
                kb.add(path.name, path.read_bytes())

    st.rerun()

with st.sidebar:
    st.markdown("### 🗂️ Your shelf")
    files = st.file_uploader("Drop notes here", ["pdf", "docx", "txt"],
                             accept_multiple_files=True, label_visibility="collapsed")
    if files and st.button("➕ Add to shelf", use_container_width=True, type="primary"):
        for f in files:
            if f.size > 5_000_000:
                st.toast(f"{f.name} is over 5 MB", icon="⚠️")
                continue
            try:
                n = kb.add(f.name, f.getvalue())
                st.toast(f"{f.name}: {n} passages" if n else f"{f.name} was already here", icon="✅")
            except Exception as e:
                st.toast(f"{f.name}: {e}", icon="❌")
        st.rerun()
    if st.button("✨ Load sample documents", use_container_width=True):
        load_samples()
    for name, n in counts.items():
        left, right = st.columns([5, 1])
        left.markdown(f"📄 **{html.escape(name)}**  \n<span class='muted'>{n} passages</span>",
                      unsafe_allow_html=True)
        if right.button("🗑", key=f"del-{name}", help="Remove from shelf"):
            kb.delete(name)
            st.rerun()
    with st.expander("⚙️ Tuning (advanced)"):
        mode = st.selectbox("Search style", ["hybrid", "rerank", "dense", "bm25"],
                            help="hybrid = combines semantic and keyword search")
        k = st.slider("Passages to read", 1, 10, 5)
        min_sim = st.slider("Pickiness", 0.0, 0.6, 0.15,
                            help="Higher = Lumen admits 'I don't know' more often")
    if history and st.button("🧹 Clear chat", use_container_width=True):
        history.clear()
        st.rerun()
    st.caption("Passages are sent to Groq to write answers. Keep private files out.")


st.markdown("""
<div class="hero">
    <div class="eyebrow">✦ YOUR PERSONAL AI KNOWLEDGE SYSTEM</div>
    <h1>✦ LUMEN</h1>
    <p style="font-size:1.25rem; font-weight:600;">
        Your knowledge, beautifully connected.
    </p>
    <p>
        Search your documents. Discover insights.
        Get intelligent answers backed by sources.
    </p>
</div>
""", unsafe_allow_html=True)


# Knowledge library overview
total_documents = len(counts)
total_passages = sum(counts.values())

st.markdown("### Your Knowledge Workspace")

m1, m2, m3 = st.columns(3)

with m1:
    st.metric("📚 Documents Indexed", total_documents)

with m2:
    st.metric("🧩 Passages Available", total_passages)

with m3:
    st.metric("💬 Questions Asked", len(history) // 2)
    
st.markdown("---")

if not counts:
    st.info("Your shelf is empty. Upload notes in the sidebar, or try the sample library.")
    if st.button("✨ Load sample documents", key="load-main", type="primary"):
        load_samples()

def show(msg):
    with st.chat_message(msg["role"], avatar="🦉" if msg["role"] == "assistant" else "🙂"):
        st.write(msg["content"])
        for label, text in msg.get("sources", []):
            with st.expander(f"📎 {label}"):
                st.write(text)
        if msg.get("secs"):
            st.caption(f"⏱ {msg['secs']:.1f} s")

for msg in history:
    show(msg)

if counts and not history:
    st.markdown("### ✨ Explore your knowledge")
    st.caption("Start with one of these suggested questions.")

    ideas = [
        "Which embedding model is selected?",
        "What are the weekly priorities?",
        "Explain the RAG architecture."
  ]
    for col, idea in zip(st.columns(len(ideas)), ideas):
        if col.button(idea, key=idea, use_container_width=True):
            st.session_state["pending"] = idea
            st.rerun()

question = st.chat_input("Ask your documents anything...", disabled=not counts)
question = question or st.session_state.pop("pending", None)
if question:
    history.append({"role": "user", "content": question})
    show(history[-1])
    try:
        with st.spinner("Digging through the shelf..."):
            start = time.time()
            chunks, best = kb.search(question, mode, k)
            if best is not None and best < min_sim:
                chunks = []  # evidence too weak: refuse without calling the LLM
            reply = answer(question, chunks)
        refused = reply.strip() == REFUSAL
        history.append({"role": "assistant", "secs": time.time() - start,
                        "content": ("🤷 " + REFUSAL + " Try rephrasing, or add the right file.") if refused else reply,
                        "sources": [] if refused else [(f"[{i}] {cite(c)}", c["text"]) for i, c in enumerate(chunks, 1)]})
    except Exception as e:
        history.append({"role": "assistant", "content": f"😵 Something went wrong: {e}"})
    show(history[-1])
