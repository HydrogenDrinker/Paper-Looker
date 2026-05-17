"""
AI Research Agent — Gradio Web UI
Chat interface with Markdown rendering and memory sidebar.
"""

import os
from dotenv import load_dotenv

load_dotenv()

import gradio as gr
from pathlib import Path
from src.engine import run_research
from src.tools.memory import list_memory_sources
from src.tools.report_generator import list_reports


# ─── Chat Function ─────────────────────────────────────────────────────────────

def chat(message: str, history: list) -> str:
    """Process a user message through the research workflow."""
    if not message.strip():
        return "Please enter a research query."

    try:
        result = run_research(message)
        return result
    except Exception as e:
        return f"❌ An error occurred: {e}\n\nPlease try again or rephrase your query."


def get_memory_info() -> str:
    """Get current memory status for the sidebar."""
    try:
        return list_memory_sources.forward()
    except Exception:
        return "Memory not initialized yet."


def get_reports_info() -> str:
    """Get list of saved reports for the sidebar."""
    try:
        return list_reports.forward()
    except Exception:
        return "No reports yet."


# ─── Build the UI ──────────────────────────────────────────────────────────────

CUSTOM_CSS = """
.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
}
.chatbot .message {
    font-size: 14px;
    line-height: 1.6;
}
"""

with gr.Blocks(
    title="AI Research Agent",
) as app:

    gr.Markdown(
        """
        # 🔬 AI Research Agent
        **Search, read, and synthesize academic papers using AI.**
        Powered by Gemini Flash · LangGraph · ChromaDB
        """
    )

    with gr.Row():
        # Main chat area (left, wider)
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                label="Research Chat",
                height=500,
                show_label=False,
                render_markdown=True,
            )

            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Ask a research question... (e.g., 'Find recent papers on multi-agent systems')",
                    show_label=False,
                    scale=5,
                    container=False,
                )
                send_btn = gr.Button("🔍 Research", variant="primary", scale=1)

            with gr.Row():
                clear_btn = gr.ClearButton([msg, chatbot], value="🗑️ Clear Chat")

        # Sidebar (right, narrower)
        with gr.Column(scale=1):
            with gr.Accordion("🧠 Memory", open=True):
                memory_display = gr.Textbox(
                    label="Stored Knowledge",
                    value=get_memory_info,
                    lines=8,
                    interactive=False,
                    every=30,  # refresh every 30 seconds
                )
                refresh_memory_btn = gr.Button("🔄 Refresh", size="sm")

            with gr.Accordion("📄 Saved Reports", open=False):
                reports_display = gr.Textbox(
                    label="Reports",
                    value=get_reports_info,
                    lines=5,
                    interactive=False,
                )
                refresh_reports_btn = gr.Button("🔄 Refresh", size="sm")

            gr.Markdown(
                """
                ### 💡 Tips
                - Ask to **find papers** on any topic
                - Ask to **summarize** a specific paper
                - Ask **"What do you remember?"** to check memory
                - Papers are auto-saved to memory for future recall
                """
            )

    # ─── Event handlers ──────────────────────────────────────────────────

    def respond(message, chat_history):
        if not message.strip():
            return "", chat_history

        chat_history = chat_history or []
        chat_history.append({"role": "user", "content": message})

        response = chat(message, chat_history)
        chat_history.append({"role": "assistant", "content": response})

        return "", chat_history

    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    send_btn.click(respond, [msg, chatbot], [msg, chatbot])

    refresh_memory_btn.click(get_memory_info, outputs=[memory_display])
    refresh_reports_btn.click(get_reports_info, outputs=[reports_display])


# ─── Launch ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀 Launching AI Research Agent UI...")
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        css=CUSTOM_CSS,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
            font=gr.themes.GoogleFont("Inter"),
        ),
    )
