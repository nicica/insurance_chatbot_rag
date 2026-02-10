import time
import streamlit as st

from src.retriever import Retriever
from src.agent import Agent


st.set_page_config(page_title="Insurance RAG Chatbot", page_icon="💬", layout="centered")

st.title("💬 Insurance RAG Chatbot")
st.caption(
    "Answers strictly based on the provided documents. "
    "If the information is not explicitly present, it returns: "
    "'Not found in the provided documents.'"
)


@st.cache_resource
def init_agent():
    retriever = Retriever(store_dir="data/processed/vectorstore_sbert")
    return Agent(retriever=retriever)

agent = init_agent()

if "warmed_up" not in st.session_state:
    st.session_state.warmed_up = True

if "messages" not in st.session_state:
    st.session_state.messages = [] 
if "history_text" not in st.session_state:
    st.session_state.history_text = ""  

def format_sources(sources: list[dict]) -> str:
    if not sources:
        return ""
    lines = []
    for s in sources:
        ex_id = s.get("excerpt_id")
        src = s.get("source")
        sec = s.get("section")
        pages = s.get("pages")
        lines.append(f"- [{ex_id}] {src} | {sec} | pages={pages}")
    return "\n".join(lines)

def build_followup_question(user_q: str) -> str:
    history = st.session_state.history_text.strip()
    if not history:
        return user_q
    return f"{user_q}"


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["answer"])
        if m["role"] == "assistant" and m.get("sources"):
            with st.expander("Sources"):
                st.markdown(format_sources(m["sources"]))

user_input = st.chat_input("Type your question…")
if user_input:
    st.session_state.messages.append({"role": "user", "answer": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    q_for_agent = build_followup_question(user_input)
    t0 = time.time()

    try:
        result = agent.answer(q_for_agent, debug=True)
    except Exception as e:
        result = {
            "answer": f"Error: {e}",
            "sources": [],
            "reason": "exception",
            "retrieved": [],
        }

    elapsed = time.time() - t0

    retrieved = result.get("retrieved") or []

    assistant_text = (result.get("answer") or "").strip()
    sources = result.get("sources", [])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "answer": assistant_text + f"\n\n_(Latency: {elapsed:.2f}s, reason={result.get('reason')})_",
            "sources": sources,
        }
    )

    with st.chat_message("assistant"):
        st.markdown(assistant_text)
        st.caption(f"Latency: {elapsed:.2f}s • reason={result.get('reason')}")
        if sources:
            with st.expander("Sources"):
                st.markdown(format_sources(sources))

        
    def last_n_turns_text(n: int = 4) -> str:
        msgs = st.session_state.messages[-2 * n :] 
        lines = []
        for m in msgs:
            role = "U" if m["role"] == "user" else "A"
            content = m["answer"]
            content = content.split("\n\n_(Latency:", 1)[0]
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    st.session_state.history_text = last_n_turns_text(n=3)
    st.rerun()