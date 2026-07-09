"""
Streamlit UI for the runnables-based City Agent (Agent_runnables.py).

Run with:
    streamlit run Agent_app.py

The heavy lifting (LLM, tools, tool schemas) is imported straight from
Agent_runnables.py so there is a single source of truth. The agent loop is
re-implemented here as a small state machine so tool approval can happen with
buttons instead of the terminal `input()` prompt.
"""

import os
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# --- environment ------------------------------------------------------------
# Load the .env that actually holds the keys *before* importing the agent
# module, because that module reads the keys at import time.
HERE = Path(__file__).resolve().parent
for candidate in (HERE / ".env", HERE.parent / ".env", HERE.parent.parent / ".env"):
    if candidate.exists():
        load_dotenv(candidate)
        break

sys.path.insert(0, str(HERE))

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

# Everything below comes from the original, unmodified agent logic.
import Agent_runnables as agent  # noqa: E402

llm_with_tools = agent.llm_with_tools
tools_by_name = agent.tools_by_name
tools = agent.tools

SYSTEM_PROMPT = "you are a helpfull city assistant."

TOOL_META = {
    "get_weather": {"icon": "☀️", "label": "Weather", "color": "#f59e0b"},
    "get_news": {"icon": "📰", "label": "News", "color": "#6366f1"},
}


def tool_meta(name: str) -> dict:
    return TOOL_META.get(name, {"icon": "🔧", "label": name, "color": "#64748b"})


# --- page config + styling --------------------------------------------------

st.set_page_config(
    page_title="City Agent",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 2rem; max-width: 900px; }
      /* Gradient hero header */
      .hero {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
        padding: 1.6rem 1.8rem; border-radius: 18px; color: #fff;
        margin-bottom: 1.2rem; box-shadow: 0 10px 30px rgba(99,102,241,.25);
      }
      .hero h1 { margin: 0; font-size: 1.9rem; font-weight: 800; letter-spacing:-.5px; }
      .hero p  { margin: .35rem 0 0; opacity: .92; font-size: .98rem; }
      /* Metric pills */
      .pill-row { display:flex; gap:.6rem; margin:.2rem 0 1rem; flex-wrap:wrap; }
      .pill {
        background: rgba(120,120,140,.10); border:1px solid rgba(120,120,140,.18);
        border-radius: 999px; padding:.32rem .85rem; font-size:.82rem; font-weight:600;
      }
      /* Tool trace card */
      .tool-card {
        border-left: 4px solid var(--accent, #6366f1);
        background: rgba(120,120,140,.06); border-radius: 10px;
        padding:.6rem .85rem; margin:.4rem 0;
      }
      .tool-card .th { font-weight:700; font-size:.9rem; }
      .tool-card .args { font-family: ui-monospace, monospace; font-size:.78rem; opacity:.75; }
      .badge-ok  { color:#16a34a; font-weight:700; font-size:.75rem;}
      .badge-no  { color:#dc2626; font-weight:700; font-size:.75rem;}
      /* Example chips */
      div[data-testid="stButton"] > button {
        border-radius: 10px; font-weight:600;
      }
      .stChatMessage { border-radius: 14px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- session state ----------------------------------------------------------

def init_state():
    ss = st.session_state
    ss.setdefault("messages", [])          # display history: list of dicts
    ss.setdefault("agent_msgs", None)      # in-flight LangChain message list
    ss.setdefault("current_trace", [])     # tool events for the in-flight turn
    ss.setdefault("pending_calls", None)   # tool_calls waiting for approval
    ss.setdefault("phase", "idle")         # idle | awaiting_approval
    ss.setdefault("require_approval", True)
    ss.setdefault("queued_input", None)    # from example chips


init_state()


# --- agent engine (state machine) ------------------------------------------

def _run_calls(tool_calls, approve: bool):
    """Execute (or reject) tool calls, append ToolMessages, record the trace."""
    msgs = st.session_state.agent_msgs
    for call in tool_calls:
        if approve:
            try:
                result = tools_by_name[call["name"]].invoke(call["args"])
            except Exception as exc:  # keep the UI alive on tool failures
                result = f"⚠️ Error running {call['name']}: {exc}"
            status = "approved"
        else:
            result = f"Tool '{call['name']}' was rejected by the user."
            status = "rejected"

        msgs.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        st.session_state.current_trace.append(
            {
                "name": call["name"],
                "args": call["args"],
                "result": str(result),
                "status": status,
            }
        )


def _finish_turn(content: str):
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": content or "*(no answer)*",
            "trace": list(st.session_state.current_trace),
            "time": datetime.now().strftime("%H:%M"),
        }
    )
    st.session_state.phase = "idle"
    st.session_state.agent_msgs = None
    st.session_state.current_trace = []
    st.session_state.pending_calls = None


def _advance():
    """Loop LLM -> tools until a final answer or an approval pause."""
    msgs = st.session_state.agent_msgs
    while True:
        ai_message = llm_with_tools.invoke(msgs)
        msgs.append(ai_message)

        if not ai_message.tool_calls:
            _finish_turn(ai_message.content)
            return

        if st.session_state.require_approval:
            st.session_state.pending_calls = ai_message.tool_calls
            st.session_state.phase = "awaiting_approval"
            return

        _run_calls(ai_message.tool_calls, approve=True)


def start_turn(text: str):
    st.session_state.messages.append(
        {"role": "user", "content": text, "time": datetime.now().strftime("%H:%M")}
    )
    st.session_state.agent_msgs = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=text),
    ]
    st.session_state.current_trace = []
    st.session_state.phase = "running"
    with st.spinner("🧠 Thinking…"):
        _advance()


# --- rendering helpers ------------------------------------------------------

def render_trace(trace):
    if not trace:
        return
    used = ", ".join(sorted({tool_meta(t["name"])["label"] for t in trace}))
    with st.expander(f"🛠️ Tool activity · {used}", expanded=False):
        for t in trace:
            m = tool_meta(t["name"])
            badge = (
                '<span class="badge-ok">✔ approved</span>'
                if t["status"] == "approved"
                else '<span class="badge-no">✘ rejected</span>'
            )
            st.markdown(
                f'<div class="tool-card" style="--accent:{m["color"]}">'
                f'<div class="th">{m["icon"]} {m["label"]} &nbsp; {badge}</div>'
                f'<div class="args">{t["args"]}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown(t["result"])


def render_history():
    for msg in st.session_state.messages:
        avatar = "🧑‍💻" if msg["role"] == "user" else "🏙️"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["role"] == "assistant":
                render_trace(msg.get("trace"))
            st.markdown(msg["content"])
            if msg.get("time"):
                st.caption(msg["time"])


# --- sidebar ----------------------------------------------------------------

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.session_state.require_approval = st.toggle(
        "Require approval for tools",
        value=st.session_state.require_approval,
        help="When on, you approve or reject each tool call before it runs — "
        "the same human-in-the-loop check as the terminal version.",
    )

    st.divider()
    st.markdown("### 🧰 Available tools")
    for t in tools:
        m = tool_meta(t.name)
        st.markdown(f"**{m['icon']} {m['label']}**")
        st.caption((t.description or "").strip())

    st.divider()
    st.markdown("### 🤖 Model")
    st.caption("Mistral · `mistral-small-latest`")
    st.caption("LangChain Runnables (LCEL)")

    st.divider()
    n_msgs = len(st.session_state.messages)
    n_tools = sum(len(m.get("trace", [])) for m in st.session_state.messages)
    st.markdown(f"💬 **{n_msgs}** messages &nbsp;·&nbsp; 🛠️ **{n_tools}** tool runs")

    if st.button("🧹 Clear conversation", use_container_width=True):
        for k in ("messages", "agent_msgs", "current_trace", "pending_calls"):
            st.session_state[k] = [] if k in ("messages", "current_trace") else None
        st.session_state.phase = "idle"
        st.rerun()


# --- hero header ------------------------------------------------------------

st.markdown(
    """
    <div class="hero">
      <h1>🏙️ City Agent</h1>
      <p>Ask about the <b>weather</b> or the latest <b>news</b> anywhere.
         The agent reasons, calls tools, and answers — with you in the loop.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Quick-start example chips (only useful on an empty conversation)
if not st.session_state.messages and st.session_state.phase == "idle":
    st.caption("Try one of these 👇")
    examples = [
        "What's the weather in Tokyo right now?",
        "Give me the latest news about artificial intelligence.",
        "Weather in Paris and top news about the Olympics?",
    ]
    cols = st.columns(len(examples))
    for col, ex in zip(cols, examples):
        if col.button(ex, use_container_width=True):
            st.session_state.queued_input = ex
            st.rerun()

# --- main conversation area -------------------------------------------------

render_history()

# Approval panel (shown while a turn is paused waiting on the user)
if st.session_state.phase == "awaiting_approval" and st.session_state.pending_calls:
    with st.chat_message("assistant", avatar="🏙️"):
        st.markdown("**Approval needed** — the agent wants to run:")
        for call in st.session_state.pending_calls:
            m = tool_meta(call["name"])
            st.markdown(
                f'<div class="tool-card" style="--accent:{m["color"]}">'
                f'<div class="th">{m["icon"]} {m["label"]}</div>'
                f'<div class="args">{call["args"]}</div></div>',
                unsafe_allow_html=True,
            )
        c1, c2, _ = st.columns([1, 1, 3])
        if c1.button("✅ Approve & run", type="primary", use_container_width=True):
            calls = st.session_state.pending_calls
            st.session_state.pending_calls = None
            st.session_state.phase = "running"
            with st.spinner("Running tools…"):
                _run_calls(calls, approve=True)
                _advance()
            st.rerun()
        if c2.button("🚫 Reject", use_container_width=True):
            calls = st.session_state.pending_calls
            st.session_state.pending_calls = None
            st.session_state.phase = "running"
            with st.spinner("Skipping tools…"):
                _run_calls(calls, approve=False)
                _advance()
            st.rerun()

# --- input handling ---------------------------------------------------------

disabled = st.session_state.phase == "awaiting_approval"
typed = st.chat_input(
    "Ask about weather or news…" if not disabled else "Resolve the approval above first",
    disabled=disabled,
)

user_text = typed or st.session_state.queued_input
st.session_state.queued_input = None

if user_text and not disabled:
    start_turn(user_text)
    st.rerun()
