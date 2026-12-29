"""
Local GPT AI Chatbot (Streamlit Web Application)
------------------------------------------------
Summary:
An interactive, 100% free and open-source conversational AI app built with Streamlit,
scikit-learn, and optional local Hugging Face GPT-2 (`distilgpt2`). Runs out of the
box without any paid API keys, featuring a TF-IDF RAG assistant mode, local neural
text generation mode, starter prompts, generation controls, and CSV chat export.
"""

import streamlit as st
from datetime import datetime

from chat_engine import (
    load_knowledge_base,
    load_sample_prompts,
    RAGFallbackEngine,
    generate_with_local_gpt2,
    history_to_csv_bytes,
)

# --- Page Config ---
st.set_page_config(
    page_title="Local GPT AI Chatbot",
    page_icon="🤖",
    layout="wide",
)

# --- Load Resources ---
kb = load_knowledge_base()
sample_prompts = load_sample_prompts()
rag_engine = RAGFallbackEngine(kb)

# --- Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I'm your **Local GPT AI Chatbot**. I run completely free with no API keys. "
                "Use the sidebar to switch between **Instant RAG Mode** (fast, grounded answers) "
                "and **Local DistilGPT-2** (open-source neural generation)."
            ),
            "mode": "System",
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }
    ]

# --- Sidebar Controls ---
with st.sidebar:
    st.header("⚙️ Settings")
    engine_mode = st.radio(
        "Response Engine",
        ["Instant RAG Mode (Fast)", "Local DistilGPT-2 (Neural)"],
        help="Instant RAG runs offline in milliseconds. Local DistilGPT-2 downloads free weights from Hugging Face on first run.",
    )

    temperature = 0.7
    max_tokens = 80
    if "DistilGPT-2" in engine_mode:
        temperature = st.slider("Temperature", 0.2, 1.2, 0.7, 0.1)
        max_tokens = st.slider("Max New Tokens", 30, 180, 80, 10)

    st.divider()
    st.subheader("Starter Prompts")
    for p in sample_prompts:
        if st.button(p, use_container_width=True):
            st.session_state["pending_prompt"] = p

    st.divider()
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with col_b2:
        if st.session_state.messages:
            csv_bytes = history_to_csv_bytes(st.session_state.messages)
            st.download_button(
                "Export CSV",
                data=csv_bytes,
                file_name="chat_history.csv",
                mime="text/csv",
                use_container_width=True,
            )

# --- Main Header ---
st.title("🤖 Local GPT AI Chatbot")
st.caption("Open-source conversational AI powered by Streamlit, scikit-learn, and Hugging Face DistilGPT-2.")

# Display existing chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("mode"):
            st.caption(f"{msg['mode']} • {msg.get('timestamp', '')}")

# Handle input from either chat box or sidebar starter prompt
user_input = st.chat_input("Ask me anything about AI, GPT, Python, or Data Science...")
if "pending_prompt" in st.session_state:
    user_input = st.session_state.pop("pending_prompt")

if user_input:
    now_ts = datetime.now().strftime("%H:%M:%S")
    st.session_state.messages.append({
        "role": "user",
        "content": user_input,
        "mode": "User",
        "timestamp": now_ts,
    })
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        if "DistilGPT-2" in engine_mode:
            with st.spinner("Generating with local DistilGPT-2..."):
                try:
                    reply_text = generate_with_local_gpt2(
                        prompt=user_input,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                    )
                    mode_label = "Local DistilGPT-2"
                except Exception as exc:
                    fallback_reply, topic = rag_engine.reply(user_input)
                    reply_text = (
                        f"⚠️ *Local GPT-2 unavailable ({exc}). Showing RAG fallback instead:*\n\n"
                        f"{fallback_reply}"
                    )
                    mode_label = f"RAG Fallback ({topic})"
        else:
            reply_text, topic = rag_engine.reply(user_input)
            mode_label = f"RAG • {topic}"

        st.markdown(reply_text)
        st.caption(f"{mode_label} • {datetime.now().strftime('%H:%M:%S')}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": reply_text,
        "mode": mode_label,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    })
