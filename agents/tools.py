"""Tools the researcher agent can call."""

from __future__ import annotations

import os

from langchain_core.tools import tool
from tavily import TavilyClient

_client = None


def _tavily() -> TavilyClient:
    global _client
    if _client is None:
        _client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    return _client


@tool
def web_search(query: str) -> str:
    """Search the web and return the top results with title, URL and a short excerpt."""
    res = _tavily().search(query=query, max_results=5)
    lines = []
    for r in res.get("results", []):
        lines.append(f"- {r.get('title')}\n  URL: {r.get('url')}\n  {r.get('content', '')[:500]}")
    return "\n".join(lines) or "No results."


@tool
def read_page(url: str) -> str:
    """Fetch the main text of a web page (first 4000 characters)."""
    res = _tavily().extract(urls=[url])
    items = res.get("results", [])
    return (items[0].get("raw_content", "") if items else "")[:4000] or "Could not read the page."


TOOLS = [web_search, read_page]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
