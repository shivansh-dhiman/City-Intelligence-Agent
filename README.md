A small **tool-using AI agent** that answers questions about the **weather** and the
**latest news** for any city or topic. It's built by hand out of LangChain
**Runnables (LCEL)** — no prebuilt `create_agent` — so you can see the whole agent
loop, and it ships with a polished **Streamlit** chat UI that keeps a human in the loop
for every tool call.

---

## ✨ Features

- **Weather tool** — live conditions via the OpenWeather API (temp, feels-like, humidity).
- **News tool** — latest headlines via the Tavily search API.
- **Hand-built agent loop** — `LLM → decides tool → tool runs → loops → final answer`,
  each stage a `Runnable` you can `.invoke()`.
- **Human-in-the-loop approval** — approve or reject each tool call before it runs.
- **Streamlit UI** — gradient header, chat bubbles, live tool-activity trace,
  example prompts, tool catalog, and conversation stats.
- **CLI mode** — the same agent also runs in the terminal.

---

## 📁 Project structure

```
Agent/
├── Agent_runnables.py   # Core agent: tools, LLM, and the runnables loop (CLI + importable)
├── Agent_app.py         # Streamlit web UI (imports the logic above)
├── Agent_1.py           # Earlier agent experiment
├── Agent_2.py           # Prebuilt create_agent version
└── README.md
```

---

## 🔧 Prerequisites

- Python 3.10+
- API keys for:
  - [Mistral AI](https://console.mistral.ai/) — the LLM
  - [OpenWeather](https://openweathermap.org/api) — weather data
  - [Tavily](https://tavily.com/) — news search

---

## ⚙️ Setup

1. **Install dependencies**

   ```bash
   pip install streamlit python-dotenv langchain langchain-core langchain-mistralai tavily-python requests rich
   ```

2. **Add your keys** to a `.env` file (in this folder or its parent):

   ```env
   MISTRAL_API_KEY=your_mistral_key
   OPENWEATHER_API_KEY=your_openweather_key
   TAVILY_API_KEY=your_tavily_key
   ```

---

## 🚀 Usage

### Web UI (recommended)

```bash
streamlit run Agent_app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

- Type a question, or click one of the example chips.
- When the agent wants to use a tool, **✅ Approve** or **🚫 Reject** it.
- Toggle **"Require approval for tools"** in the sidebar to auto-run tools instead.

### Command line

```bash
python Agent_runnables.py
```

Type your question at the `You :` prompt (`exit` to quit) and approve tools with `y`/`n`.

---

## 🧠 How it works

The agent is two `Runnables` wired into a loop:

1. **`llm_with_tools`** — the Mistral model with the tool schemas bound in
   (`llm.bind_tools(tools)`). Invoking it returns an `AIMessage` whose `.tool_calls`
   says which tool (if any) the model wants to run.
2. **`tool_runnable`** — a `RunnableLambda` that executes the requested tools and
   returns `ToolMessage`s appended back into the conversation.

```
user input → llm_with_tools → tool_calls? ──no──► final answer
                  ▲                    │
                  │                    yes
                  └──── tool results ◄─ run tools (with approval)
```

The loop repeats until the model returns an answer with no tool calls.

---

## 💡 Example prompts

- "What's the weather in Tokyo right now?"
- "Give me the latest news about artificial intelligence."
- "Weather in Paris and top news about the Olympics?"

---

## 🛠️ Tech stack

LangChain (Runnables / LCEL) · Mistral AI · OpenWeather · Tavily · Streamlit · Python
