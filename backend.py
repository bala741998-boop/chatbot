# backend.py
import urllib3
import httpx
import json
from typing import Any, List

# LangChain imports - adjust if your installed package paths differ
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
client = httpx.Client(verify=False)

API_KEY = "sk-TvQa1p2gvFugvGaU2nJNgA"  # set if required

llm = ChatOpenAI(
    base_url="https://genailab.tcs.in",
    model="azure_ai/genailab-maas-DeepSeek-V3-0324",
    api_key=API_KEY,
    http_client=client
)

embedding_model = OpenAIEmbeddings(
    base_url="https://genailab.tcs.in",
    model="azure_ai/genailab-maas-DeepSeek-V3-0324",
    api_key=API_KEY,
    http_client=client
)

def get_history(session_id: str) -> SQLChatMessageHistory:
    return SQLChatMessageHistory(
        session_id=session_id,
        connection_string="sqlite:///chat_history.db",
        table_name="message_store"
    )

def clear_history(session_id: str) -> None:
    hist = get_history(session_id)
    hist.clear()

# Convert Document-like objects or dicts/lists to readable text
def _docs_to_text(docs: List[Any]) -> str:
    if not docs:
        return ""
    parts = []
    for d in docs:
        if hasattr(d, "page_content"):
            parts.append(getattr(d, "page_content"))
        elif isinstance(d, dict):
            # prefer common keys, otherwise pretty JSON
            if "page_content" in d:
                parts.append(d["page_content"])
            elif "content" in d:
                parts.append(d["content"])
            else:
                parts.append(json.dumps(d, indent=2, ensure_ascii=False))
        else:
            parts.append(str(d))
    return "\n\n".join(parts)

# Replace this with your real retriever; keep it returning docs/dicts if used
def retrieve_documents(query: str, top_k: int = 4) -> List[Any]:
    # placeholder: return empty list by default
    return []

def chat_with_model(user_input: str, session_id: str, use_rag: bool = False) -> str:
    """
    Always returns a string. Uses last 5 exchanges. Optionally injects retrieved docs.
    """
    history = get_history(session_id)

    # Persist incoming user message (string)
    history.add_user_message(user_input)

    # Reconstruct last 10 messages (5 exchanges)
    past = history.messages[-10:]

    formatted_messages = []
    for msg in past:
        if msg.type == "human":
            formatted_messages.append(HumanMessage(content=str(msg.content)))
        else:
            formatted_messages.append(AIMessage(content=str(msg.content)))

    # Optional RAG retrieval
    if use_rag:
        docs = retrieve_documents(user_input)
        retrieved_text = _docs_to_text(docs)
        if retrieved_text:
            # Insert retrieved_text as a context message at the front
            formatted_messages.insert(0, HumanMessage(content=f"Retrieved context:\n{retrieved_text}"))

    # Append latest user message as structured message
    formatted_messages.append(HumanMessage(content=user_input))

    try:
        resp = llm.invoke(formatted_messages)  # expect object with .content
        # Extract string content robustly
        if hasattr(resp, "content"):
            reply = resp.content
        else:
            reply = str(resp)
    except Exception as e:
        reply = f"⚠️ Error: {e}"

    # Ensure reply is a plain string
    reply_text = str(reply)

    # Debug: print type to server logs so you can inspect what was returned
    print("DEBUG backend: reply type:", type(reply), "reply_text length:", len(reply_text))

    # Persist assistant reply as string
    history.add_ai_message(reply_text)

    return reply_text
