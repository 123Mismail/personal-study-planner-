"""
main.py — Streamlit chat UI for the Student Helper Agent.
Powered by Google Gemini + LangGraph ReAct.
"""

import os
import uuid

from dotenv import load_dotenv

load_dotenv(override=True)  # must run before any langchain imports

import streamlit as st
from agent import build_agent, run_agent

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Student Helper Agent",
    page_icon="📚",
    layout="centered",
)

st.title("📚 Student Helper Agent")
st.caption("Powered by Google Gemini + LangGraph ReAct | Saylani Bootcamp")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Configuration")

    student_name = st.text_input(
        "Your Name",
        value="Student",
        placeholder="e.g. Ali",
    )

    st.divider()

    st.markdown("**Try asking:**")
    st.markdown("- *When is the LangChain class?*")
    st.markdown("- *What is an agent?*")
    st.markdown("- *I have 5 topics, 1.5 hours each. Total time?*")
    st.markdown("- *Give me a quiz question on Python*")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.agent = None
        st.rerun()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "agent" not in st.session_state:
    st.session_state.agent = None

# ---------------------------------------------------------------------------
# Render chat history
# ---------------------------------------------------------------------------

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------

prompt = st.chat_input(f"Ask me anything, {student_name}...")

if prompt:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        st.error("GOOGLE_API_KEY not found. Please add it to your .env file and restart the app.")
        st.stop()

    if st.session_state.agent is None:
        with st.spinner("Initialising agent..."):
            try:
                st.session_state.agent = build_agent(api_key)
            except Exception as exc:
                st.error(f"Failed to initialise agent: {exc}")
                st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = run_agent(
                    agent=st.session_state.agent,
                    user_message=prompt,
                    thread_id=st.session_state.thread_id,
                )
                answer = result["answer"]
            except Exception as exc:
                answer = f"Sorry, I encountered an error: {exc}"

        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
