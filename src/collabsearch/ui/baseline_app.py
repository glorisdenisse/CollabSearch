"""Baseline single-turn chat app (from Baseline_UI.ipynb), used for comparison."""

from __future__ import annotations

import logging
import time

import gradio as gr

from collabsearch.config import Settings
from collabsearch.llm.base import LLMClient
from collabsearch.storage.interactions_db import InteractionsLog

logger = logging.getLogger(__name__)

EXAMPLES = [
    "Hello! How are you today?",
    "Can you explain quantum computing in simple terms?",
    "Write a short poem about programming",
    "What's the capital of France?",
    "Help me understand machine learning",
]


def get_llm_response(llm: LLMClient, prompt: str) -> str:
    """Reply to a single prompt, or a readable error message (never raises)."""
    try:
        return llm.ask(prompt)
    except Exception as exc:
        return f"Sorry, I'm having trouble connecting to the AI service. Error: {exc}"


def chat_with_llm(llm: LLMClient, log: InteractionsLog, user_input: str, history: list, session: dict):
    """Handle one chat turn: call the LLM, time it, log it."""
    history = list(history or [])
    if not user_input or not user_input.strip():
        return history, "", session

    session = dict(session or {})
    session.setdefault("session_id", None)
    if not session["session_id"]:
        session["session_id"] = f"session_{int(time.time())}"

    history.append({"role": "user", "content": user_input})
    start = time.time()
    reply = get_llm_response(llm, user_input)
    history.append({"role": "assistant", "content": reply})
    log.save(user_input, reply, time.time() - start, session["session_id"])
    return history, "", session


def test_connection(llm: LLMClient) -> str:
    reply = get_llm_response(llm, "Hello, can you confirm you're working?")
    if reply.startswith("Sorry, I'm having trouble"):
        return f"❌ Connection failed: {reply}"
    return f"✅ Connection successful! Response: {reply[:100]}..."


def build_baseline_app(llm: LLMClient, log: InteractionsLog) -> gr.Blocks:
    """Return a gr.Blocks chat with send/clear, connection test and stats."""
    with gr.Blocks(title="Basic LLM Chat Interface") as demo:
        gr.Markdown("# 🤖 Basic LLM Chat Interface")
        gr.Markdown("Simple chat interface using your local LLM with Excel logging")

        session = gr.State({"session_id": None})
        chatbot = gr.Chatbot(label="Chat with AI", type="messages", height=400, show_label=True)

        with gr.Row():
            with gr.Column(scale=4):
                msg = gr.Textbox(label="Your message", placeholder="Type your message here...", lines=2, max_lines=5)
            with gr.Column(scale=1):
                send_btn = gr.Button("🚀 Send", variant="primary", size="lg")
                clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")

        with gr.Row():
            test_btn = gr.Button("🔧 Test Connection")
            stats_btn = gr.Button("📊 View Excel Stats")

        with gr.Row():
            connection_status = gr.Textbox(label="Connection Status", interactive=False, lines=2)
            excel_stats = gr.Textbox(label="Excel Database Stats", interactive=False, lines=10, visible=False)

        def handle_submit(user_input, history, sess):
            return chat_with_llm(llm, log, user_input, history, sess)

        send_btn.click(handle_submit, inputs=[msg, chatbot, session], outputs=[chatbot, msg, session])
        msg.submit(handle_submit, inputs=[msg, chatbot, session], outputs=[chatbot, msg, session])
        clear_btn.click(lambda sess: ([], "", sess), inputs=[session], outputs=[chatbot, msg, session])
        test_btn.click(lambda: test_connection(llm), outputs=[connection_status])
        stats_btn.click(lambda: gr.update(visible=True, value=log.stats_report()), outputs=[excel_stats])

        gr.Examples(examples=[[e] for e in EXAMPLES], inputs=[msg])

    return demo


def launch_baseline(settings: Settings) -> None:
    from collabsearch.llm import create_llm

    llm = create_llm(settings.llm, temperature=settings.baseline.temperature, max_retries=settings.baseline.max_retries)
    log = InteractionsLog(settings.storage.interactions_path)
    log.initialize()

    status = test_connection(llm)
    logger.info(status)
    if status.startswith("❌"):
        raise SystemExit(f"LLM connection failed: {status}")

    demo = build_baseline_app(llm, log)
    logger.info("Starting baseline on http://%s:%d (share=%s)", settings.ui.host, settings.ui.port, settings.ui.share)
    demo.queue().launch(server_name=settings.ui.host, server_port=settings.ui.port, share=settings.ui.share)
