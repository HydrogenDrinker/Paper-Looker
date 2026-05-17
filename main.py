"""
AI Research Agent — CLI Entry Point
Runs the LangGraph research workflow with an interactive REPL.
"""

import os
from dotenv import load_dotenv

# ─── Setup ────────────────────────────────────────────────────────────────────

load_dotenv()

from src.engine import run_research

# ─── Interactive REPL ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("🤖 AI Research Agent")
    print("=" * 60)
    print("   Model : Gemini 2.0 Flash (free)")
    print("   Tools : ArXiv · Semantic Scholar · DuckDuckGo")
    print("           PDF Parser · ChromaDB Memory · Report Gen")
    print("   Engine: LangGraph State Machine")
    print("-" * 60)
    print("   Type 'quit' to exit")
    print("=" * 60)
    print()

    while True:
        try:
            query = input("📝 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("👋 Goodbye!")
            break

        try:
            result = run_research(query)
            print(f"\n{'='*60}")
            print("📄 RESEARCH REPORT")
            print('='*60)
            print(result)
            print()
        except Exception as e:
            print(f"\n❌ Error: {e}\n")