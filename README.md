# 🤖 Agentic Research Team: a multi-agent AI workflow with LangGraph

Give it any topic and four cooperating AI agents produce a structured, cited research report:

| Agent | Job |
|---|---|
| 🧭 **Planner** | Breaks the topic into 3-5 focused sub-questions |
| 🔎 **Researcher** | A tool-calling agent that decides which web searches to run and which pages to read, then writes notes with source URLs |
| ✍️ **Writer** | Turns the notes into a markdown report with an executive summary and inline citations |
| 🧐 **Critic** | Reviews the draft, then approves it, sends it back for rewriting, or asks for more research |

**Stack:** Python · LangGraph · LangChain tool calling · OpenAI-compatible LLMs · Tavily / DuckDuckGo web search · Streamlit

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HASAAAN-STACK/agentic-research-team/blob/main/notebooks/colab_demo.ipynb) **Try it with no API keys:** the Colab notebook runs a local Ollama model (`qwen2.5:7b`, tool calling) on a free T4 GPU and searches with DuckDuckGo. Without `TAVILY_API_KEY` the project falls back to DuckDuckGo automatically.

## Architecture

```
START → Planner → Researcher ⇄ tools (web_search, read_page)
                      │
                      ▼
                   Writer ──► Critic ──approve──► END
                      ▲          │
                      └─revise───┤
        Researcher ◄─research_more┘   (loop capped at MAX_REVISIONS)
```

Key agentic patterns in this project:
- **Shared state graph** (`ResearchState`): agents communicate through typed state, and notes accumulate across research passes.
- **Autonomous tool use**: the researcher chooses its own queries and decides when it has enough evidence (bounded by `MAX_TOOL_ROUNDS`).
- **Self-correction loop**: the critic's verdict drives conditional routing back to the writer or researcher.
- **Guardrails**: capped revisions and tool rounds keep cost and latency predictable.
- **Observability**: every agent step is logged and streamed live to the UI.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your OpenAI and Tavily keys
streamlit run app.py        # web UI
# or
python main.py "How are hospitals using generative AI?"
```

## Tests

```bash
pytest -q
```

## Possible extensions
- Human-in-the-loop approval of the plan before research starts (LangGraph interrupts)
- Persistent memory and checkpoints so long runs can resume
- More tools: PDF reader, arXiv search, SQL database
- Cost and token tracking per agent
