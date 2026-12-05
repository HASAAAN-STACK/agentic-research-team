"""Command-line entry point.

Usage:  python main.py "Your research topic"
"""

import sys

from dotenv import load_dotenv

from agents.graph import build_graph

if __name__ == "__main__":
    load_dotenv()
    topic = " ".join(sys.argv[1:]) or input("Research topic: ")
    final = {}
    for update in build_graph().stream({"topic": topic}, stream_mode="updates"):
        for out in update.values():
            for line in out.get("log", []):
                print(line)
            final.update(out)
    print("\n" + "=" * 70 + "\n")
    print(final.get("draft", "No report produced."))
