"""A multi-agent research workflow built with LangGraph.

Planner -> Researcher (tool calling: web search) -> Writer -> Critic
The critic either approves the report or sends it back to the writer
(or to the researcher for more evidence), up to MAX_REVISIONS times.
"""

from __future__ import annotations

import json
import operator
import os
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from .tools import TOOLS, TOOLS_BY_NAME

MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "2"))
MAX_TOOL_ROUNDS = 4


class ResearchState(TypedDict, total=False):
    topic: str
    plan: list[str]
    notes: Annotated[list[str], operator.add]  # appended by each research pass
    draft: str
    feedback: str
    verdict: Literal["approve", "revise", "research_more"]
    revisions: int
    log: Annotated[list[str], operator.add]  # human-readable trace for the UI


def llm(temperature: float = 0.2) -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("CHAT_MODEL", "gpt-4o-mini"),
        temperature=temperature,
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )


def _json(text: str) -> dict:
    """Parse a JSON object from a model reply, tolerating ```json fences."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start : end + 1])


# ---------------------------------------------------------------- agents

def planner(state: ResearchState) -> ResearchState:
    prompt = (
        "You are a research planner. Break the topic into 3-5 focused, searchable "
        'sub-questions. Reply ONLY with JSON: {"plan": ["...", "..."]}\n\n'
        f"Topic: {state['topic']}"
    )
    plan = _json(llm(0).invoke(prompt).content)["plan"]
    return {"plan": plan, "revisions": 0, "log": [f"🧭 Planner: {len(plan)} sub-questions"]}


def researcher(state: ResearchState) -> ResearchState:
    """Tool-calling agent: decides which searches to run, then writes notes."""
    model = llm(0).bind_tools(TOOLS)
    focus = state.get("feedback") if state.get("verdict") == "research_more" else ""
    messages = [
        SystemMessage(
            "You are a meticulous researcher. Use the tools to gather evidence for each "
            "sub-question. When done, write concise bullet-point notes. Every bullet must "
            "end with its source URL in parentheses."
        ),
        HumanMessage(
            f"Topic: {state['topic']}\nSub-questions:\n- " + "\n- ".join(state["plan"])
            + (f"\n\nThe critic asked for more evidence on: {focus}" if focus else "")
        ),
    ]
    log = []
    for _ in range(MAX_TOOL_ROUNDS):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            break
        for call in reply.tool_calls:
            result = TOOLS_BY_NAME[call["name"]].invoke(call["args"])
            log.append(f"🔎 Researcher → {call['name']}({call['args'].get('query', '')!s})")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    else:
        reply = llm(0).invoke(messages + [HumanMessage("Now write the notes.")])
    return {"notes": [reply.content], "log": log + ["📝 Researcher: notes written"]}


def writer(state: ResearchState) -> ResearchState:
    feedback = state.get("feedback", "") if state.get("verdict") == "revise" else ""
    prompt = (
        "You are a senior analyst. Write a clear, well-structured markdown report on the topic "
        "using ONLY the research notes. Include: a 3-sentence executive summary, sections with "
        "headings, and a 'Sources' list. Cite sources inline as [n].\n\n"
        f"Topic: {state['topic']}\n\nNotes:\n" + "\n\n".join(state.get("notes", []))
        + (f"\n\nPrevious draft:\n{state.get('draft', '')}\n\nRevise it to address this feedback:\n{feedback}" if feedback else "")
    )
    draft = llm(0.4).invoke(prompt).content
    return {"draft": draft, "log": ["✍️ Writer: draft " + ("revised" if feedback else "written")]}


def critic(state: ResearchState) -> ResearchState:
    prompt = (
        "You are a strict reviewer. Check the report for unsupported claims, missing sub-questions, "
        "weak structure and missing citations.\n"
        'Reply ONLY with JSON: {"verdict": "approve" | "revise" | "research_more", "feedback": "..."}\n'
        "Use research_more only when evidence is missing, revise for writing problems.\n\n"
        "Sub-questions:\n- " + "\n- ".join(state["plan"]) + f"\n\nReport:\n{state['draft']}"
    )
    review = _json(llm(0).invoke(prompt).content)
    revisions = state.get("revisions", 0) + (0 if review["verdict"] == "approve" else 1)
    return {
        "verdict": review["verdict"],
        "feedback": review.get("feedback", ""),
        "revisions": revisions,
        "log": [f"🧐 Critic: {review['verdict']}" + (f" ({review.get('feedback', '')[:120]})" if review["verdict"] != "approve" else "")],
    }


# ---------------------------------------------------------------- routing

def route_after_critic(state: ResearchState) -> str:
    if state["verdict"] == "approve" or state.get("revisions", 0) > MAX_REVISIONS:
        return END
    return "researcher" if state["verdict"] == "research_more" else "writer"


def build_graph():
    g = StateGraph(ResearchState)
    g.add_node("planner", planner)
    g.add_node("researcher", researcher)
    g.add_node("writer", writer)
    g.add_node("critic", critic)
    g.add_edge(START, "planner")
    g.add_edge("planner", "researcher")
    g.add_edge("researcher", "writer")
    g.add_edge("writer", "critic")
    g.add_conditional_edges("critic", route_after_critic, ["researcher", "writer", END])
    return g.compile()
