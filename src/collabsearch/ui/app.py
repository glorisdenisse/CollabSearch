"""Build the CollabSearch Gradio app (same layout as the notebook)."""

from __future__ import annotations

import logging

import gradio as gr

from collabsearch.config import Settings
from collabsearch.ui.handlers import CollabSearchHandlers
from collabsearch.ui.state import new_session_state

logger = logging.getLogger(__name__)


def build_app(handlers: CollabSearchHandlers) -> gr.Blocks:
    """Return a gr.Blocks with chat, option buttons, custom input, fact-check and stats."""
    with gr.Blocks(title="COLA Framework - Enhanced Collaborative Search") as demo:
        chatbot = gr.Chatbot(
            label="Enhanced Collaborative Search with Dual Intent Clarification",
            type="messages",
            height=500,
            show_label=True,
            container=True,
        )

        with gr.Row(visible=True) as main_input_row:
            with gr.Column():
                msg = gr.Textbox(
                    label="Your query",
                    placeholder="Ask me anything! (e.g., 'What is Python?', 'How to learn Java?')",
                    lines=2,
                    max_lines=5,
                )
                send_btn = gr.Button("🚀 Send Query", variant="primary", size="lg")

        with gr.Row(visible=False) as option_buttons_row:
            option_btns = [gr.Button(f"Option {i}", size="lg", variant="secondary") for i in (1, 2, 3)]
            other_btn = gr.Button("Other", size="lg", variant="secondary")

        with gr.Row(visible=False) as custom_input_row:
            with gr.Column():
                custom_input = gr.Textbox(
                    label="Your custom option",
                    placeholder="Type your preferred topic or answer type here...",
                    lines=2,
                )
                with gr.Row():
                    submit_custom_btn = gr.Button("✅ Submit Custom Option", variant="primary")
                    cancel_custom_btn = gr.Button("❌ Cancel", variant="secondary")

        fact_check_btn = gr.Button("🔄 Fact Check with Google", variant="secondary")

        with gr.Row():
            stats_btn = gr.Button("📊 View Database Stats")
            close_btn = gr.Button("🔴 Close App", variant="stop")

        stats_output = gr.Textbox(label="Database Information", lines=10, visible=False)
        state = gr.State(new_session_state())

        rows = [main_input_row, option_buttons_row, custom_input_row]
        query_outputs = [chatbot, state, msg, *rows]
        option_outputs = [chatbot, state, *rows]
        custom_outputs = [chatbot, state, *rows, custom_input]

        # Generator wrappers keep Gradio's streaming detection simple and explicit.
        def submit(message, history, st):
            yield from handlers.submit_query(message, history, st)

        def make_option_handler(index: int):
            def handler(history, st):
                yield from handlers.select_option(index, history, st)
            return handler

        def submit_custom(text, history, st):
            yield from handlers.submit_custom(text, history, st)

        def fact_check(history, st):
            yield from handlers.fact_check(history, st)

        send_btn.click(submit, inputs=[msg, chatbot, state], outputs=query_outputs)
        msg.submit(submit, inputs=[msg, chatbot, state], outputs=query_outputs)

        for i, btn in enumerate(option_btns):
            btn.click(make_option_handler(i), inputs=[chatbot, state], outputs=option_outputs)
        other_btn.click(handlers.other_option, inputs=[chatbot, state], outputs=custom_outputs)

        submit_custom_btn.click(submit_custom, inputs=[custom_input, chatbot, state], outputs=custom_outputs)
        cancel_custom_btn.click(handlers.cancel_custom, inputs=[chatbot, state], outputs=custom_outputs)

        fact_check_btn.click(fact_check, inputs=[chatbot, state], outputs=[chatbot, state, msg])
        stats_btn.click(handlers.show_stats, outputs=[stats_output])
        close_btn.click(
            lambda: gr.update(visible=True, value="✅ Application closed safely. You can close the browser tab now."),
            outputs=[stats_output],
        )

    return demo


def build_handlers(settings: Settings) -> CollabSearchHandlers:
    """Create LLM, database, pipeline and RAG from settings."""
    from collabsearch.llm import create_llm
    from collabsearch.pipeline import CollabSearchPipeline
    from collabsearch.rag import RAGEnhancer
    from collabsearch.rag.search import WebSearch
    from collabsearch.storage import QueryDatabase

    llm = create_llm(settings.llm)
    query_db = QueryDatabase(settings.storage.query_db_path)
    query_db.initialize()
    pipeline = CollabSearchPipeline(llm, query_db)
    rag = None
    if settings.rag.enabled:
        rag = RAGEnhancer(llm, WebSearch(settings.rag.num_results), settings.rag.max_previous_analysis_chars)
    return CollabSearchHandlers(pipeline, query_db, rag)


def launch(settings: Settings) -> None:
    """Build everything from settings and launch the app."""
    demo = build_app(build_handlers(settings))
    logger.info("Starting CollabSearch on http://%s:%d (share=%s)", settings.ui.host, settings.ui.port, settings.ui.share)
    demo.queue().launch(server_name=settings.ui.host, server_port=settings.ui.port, share=settings.ui.share)
