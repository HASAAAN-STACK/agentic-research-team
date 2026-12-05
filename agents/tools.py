"""Tools the researcher agent can call.

Search backend:
- Tavily, when TAVILY_API_KEY is set (best quality, free tier available).
- DuckDuckGo otherwise (no key needed), so the project runs fully keyless,
  e.g. on Colab with a local Ollama model.
"""

from __future__ import annotations

import html
import os
import re

from langchain_core.tools import tool

_client = None


def _use_tavily() -> bool:
    return bool(os.getenv("TAVILY_API_KEY"))


def _tavily():
    global _client
    if _client is None:
        from tavily import TavilyClient

        _client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    return _client


def _search(query: str, k: int = 5) -> list[dict]:
    """Return results as dicts with title, url and content."""
    if _use_tavily():
        res = _tavily().search(query=query, max_results=k)
        return [
            {"title": r.get("title"), "url": r.get("url"), "content": r.get("content", "")}
            for r in res.get("results", [])
        ]
    from ddgs import DDGS

    return [
        {"title": r.get("title"), "url": r.get("href"), "content": r.get("body", "")}
        for r in DDGS().text(query, max_results=k)
    ]


def html_to_text(raw: str) -> str:
    """Very small HTML-to-text helper used by the keyless page reader."""
    raw = re.sub(r"(?is)<(script|style|noscript|svg|header|footer|nav).*?</\1>", " ", raw)
    text = re.sub(r"(?s)<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _read(url: str) -> str:
    if _use_tavily():
        res = _tavily().extract(urls=[url])
        items = res.get("results", [])
        return items[0].get("raw_content", "") if items else ""
    import httpx

    r = httpx.get(url, timeout=15, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0 research-agent"})
    r.raise_for_status()
    return html_to_text(r.text)


@tool
def web_search(query: str) -> str:
    """Search the web and return the top results with title, URL and a short excerpt."""
    try:
        results = _search(query)
    except Exception as e:  # network hiccups should not kill the whole run
        return f"Search failed: {e}"
    lines = [f"- {r['title']}\n  URL: {r['url']}\n  {(r['content'] or '')[:500]}" for r in results]
    return "\n".join(lines) or "No results."


@tool
def read_page(url: str) -> str:
    """Fetch the main text of a web page (first 4000 characters)."""
    try:
        return _read(url)[:4000] or "Could not read the page."
    except Exception as e:
        return f"Could not read the page: {e}"


TOOLS = [web_search, read_page]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
