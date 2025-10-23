# ui.py
import streamlit as st
import json
import uuid
from typing import Any
from backend import chat_with_model, get_history, clear_history

st.set_page_config(page_title="Chatbot", page_icon="💬")
st.title("💬 Chatbot")

# -------------------------
# Sidebar / session controls
# -------------------------
st.sidebar.header("Session controls")
start_fresh = st.sidebar.checkbox("Start fresh (skip persisted history)", value=True)

if "session_id" not in st.session_state:
    st.session_state["session_id"] = f"session-{uuid.uuid4()}"
if "messages" not in st.session_state:
    st.session_state["messages"] = []

if st.sidebar.button("New session"):
    st.session_state["session_id"] = f"session-{uuid.uuid4()}"
    st.session_state["messages"] = []
    st.sidebar.success("Started a new session.")

if st.sidebar.button("Clear persisted history for current session"):
    clear_history(st.session_state["session_id"])
    st.session_state["messages"] = []
    st.sidebar.success("Cleared persisted history.")

SESSION_ID = st.session_state["session_id"]

# -------------------------
# Helpers: normalize and render
# -------------------------
def render_scrollable_block(content: str, language: str = "python", height: int = 300) -> None:
    """Render long code/JSON inside a scrollable box in assistant chat message."""
    safe_content = content.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    st.chat_message("assistant").markdown(
        f"""
        <div style="max-height:{height}px; overflow-y:auto; border:1px solid #ddd; border-radius:6px; padding:8px; background:#f9f9f9;">
            <pre style="margin:0;"><code class="{language}">{safe_content}</code></pre>
        </div>
        """,
        unsafe_allow_html=True,
    )

def normalize_to_text(resp: Any) -> tuple[str, str]:
    """
    Normalize response to (text, kind) where kind is one of: python,json,markdown,text.
    Accepts strings, dicts/lists, Document-like lists (duck-typing).
    """
    # Document-like lists (duck-typing)
    if isinstance(resp, list) and resp and hasattr(resp[0], "page_content"):
        text = "\n\n".join([getattr(d, "page_content", str(d)) for d in resp])
        return text, "text"

    # dict or list -> pretty JSON
    if isinstance(resp, (dict, list)):
        return json.dumps(resp, indent=2, ensure_ascii=False), "json"

    # string -> detect content
    if isinstance(resp, str):
        s = resp.strip()
        if s.startswith("```"):
            return resp, "markdown"
        if s.startswith("{") or s.startswith("["):
            return resp, "json"
        if s.startswith("def ") or "import " in s or s.startswith("class "):
            return resp, "python"
        return resp, "text"

    # fallback
    return str(resp), "text"

def render_message(role: str, content: Any) -> None:
    """Render a message (user or assistant). Ensure assistant content is normalized to text."""
    if role == "user":
        st.chat_message("user").markdown(str(content))
        return

    text, kind = normalize_to_text(content)
    if kind == "python":
        render_scrollable_block(text, "python")
    elif kind == "json":
        render_scrollable_block(text, "json")
    elif kind == "markdown":
        st.chat_message("assistant").markdown(text)
    else:
        st.chat_message("assistant").markdown(text)

# -------------------------
# Load persisted history when not starting fresh
# -------------------------
if not start_fresh and not st.session_state["messages"]:
    history = get_history(SESSION_ID)
    for msg in history.messages[-10:]:  # last 5 exchanges
        role = "assistant" if msg.type == "ai" else "user"
        # Normalize persisted content before storing to session_state to avoid objects
        text, _ = normalize_to_text(msg.content)
        st.session_state["messages"].append({"role": role, "content": text})

# -------------------------
# Display current chat messages
# -------------------------
for m in st.session_state["messages"]:
    render_message(m["role"], m["content"])

# -------------------------
# Chat input handling
# -------------------------
if prompt := st.chat_input("Type your message..."):
    # Store user message and render
    st.session_state["messages"].append({"role": "user", "content": prompt})
    render_message("user", prompt)

    # Call backend; ensure backend returns a string
    # If you want RAG, call chat_with_model(prompt, SESSION_ID, use_rag=True)
    response = chat_with_model(prompt, SESSION_ID, use_rag=False)

    # Normalize before storing in session state to prevent future [object Object]
    text, _kind = normalize_to_text(response)
    st.session_state["messages"].append({"role": "assistant", "content": text})
    render_message("assistant", text)
