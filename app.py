"""Streamlit UI: watch the agents plan, search, write and review in real time.

Run:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from agents.graph import build_graph

load_dotenv()

st.set_page_config(page_title="Agentic Research Team", page_icon="🤖", layout="wide")
st.title("🤖 Agentic Research Team")
st.caption("Four AI agents plan, research the web, write and critique a cited report on any topic.")

topic = st.text_input("Research topic", placeholder="e.g. How are hospitals using generative AI in 2026?")

if st.button("Run agents", type="primary", disabled=not topic):
    graph = build_graph()
    left, right = st.columns([1, 2])
    final = {}
    with left:
        st.subheader("Agent activity")
        with st.status("Agents working...", expanded=True) as status:
            for update in graph.stream({"topic": topic}, stream_mode="updates"):
                for node, out in update.items():
                    for line in out.get("log", []):
                        st.write(line)
                    if node == "planner":
                        st.write("Plan:\n- " + "\n- ".join(out["plan"]))
                    final.update(out)
            status.update(label="Done", state="complete")
    with right:
        st.subheader("Report")
        st.markdown(final.get("draft", "_No report produced._"))
        if final.get("draft"):
            st.download_button("Download report (.md)", final["draft"], file_name="report.md")
