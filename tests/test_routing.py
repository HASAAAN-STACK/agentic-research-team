from langgraph.graph import END

from agents.graph import MAX_REVISIONS, _json, route_after_critic


def test_approve_ends():
    assert route_after_critic({"verdict": "approve", "revisions": 0}) == END


def test_revise_goes_to_writer():
    assert route_after_critic({"verdict": "revise", "revisions": 1}) == "writer"


def test_research_more_goes_to_researcher():
    assert route_after_critic({"verdict": "research_more", "revisions": 1}) == "researcher"


def test_revision_cap_ends_loop():
    assert route_after_critic({"verdict": "revise", "revisions": MAX_REVISIONS + 1}) == END


def test_json_parsing_handles_fences():
    assert _json('```json\n{"plan": ["a", "b"]}\n```') == {"plan": ["a", "b"]}


def test_html_to_text_strips_markup_and_scripts():
    from agents.tools import html_to_text

    raw = "<html><script>var x=1;</script><body><h1>Title</h1><p>Hello &amp; welcome</p></body></html>"
    assert html_to_text(raw) == "Title Hello & welcome"
