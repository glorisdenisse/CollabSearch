"""Command-line entry point.

Commands:
    collabsearch run        Launch the CollabSearch Gradio app.
    collabsearch baseline   Launch the baseline (single-turn) chat app.
    collabsearch check-gpu  Report CUDA / GPU / VRAM status.
    collabsearch ask QUERY  Run the pipeline headless with explicit choices.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence

from collabsearch.config import DEFAULT_CONFIG_PATH, Settings, load_settings

logger = logging.getLogger("collabsearch")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with the run/baseline/check-gpu/ask subcommands."""
    parser = argparse.ArgumentParser(prog="collabsearch", description="CollabSearch: collaborative LLM search.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="path to config.yaml")
    parser.add_argument("--env-file", default=".env", help="path to the .env file with secrets")
    parser.add_argument("--log-level", default=None, help="override logging level (DEBUG, INFO, ...)")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="launch the CollabSearch web app")
    baseline = sub.add_parser("baseline", help="launch the baseline chat web app")
    for p in (run, baseline):
        p.add_argument("--host", help="override ui.host")
        p.add_argument("--port", type=int, help="override ui.port")
        p.add_argument("--share", action="store_true", help="create a public gradio.live link")

    sub.add_parser("check-gpu", help="report CUDA, GPU and VRAM status")

    ask = sub.add_parser("ask", help="run the pipeline once from the terminal")
    ask.add_argument("query", help="the user query")
    ask.add_argument("--topic", help="topic/domain; default: first generated option")
    ask.add_argument("--answer-type", help="answer type; default: first generated option")
    ask.add_argument("--details", action="store_true", help="also print every intermediate stage")
    return parser


def configure_logging(level: str) -> None:
    """Set up root logging (replaces the notebook's print statements)."""
    logging.basicConfig(
        level=getattr(logging, str(level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "urllib3", "httpcore", "gradio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _apply_ui_overrides(settings: Settings, args: argparse.Namespace) -> None:
    if args.host:
        settings.ui.host = args.host
    if args.port:
        settings.ui.port = args.port
    if args.share:
        settings.ui.share = True


def cmd_run(settings: Settings, args: argparse.Namespace) -> int:
    """Build services from config and launch the CollabSearch UI."""
    from collabsearch.ui.app import launch

    _apply_ui_overrides(settings, args)
    launch(settings)
    return 0


def cmd_baseline(settings: Settings, args: argparse.Namespace) -> int:
    """Launch the baseline chat UI."""
    from collabsearch.ui.baseline_app import launch_baseline

    _apply_ui_overrides(settings, args)
    launch_baseline(settings)
    return 0


def cmd_check_gpu(settings: Settings, args: argparse.Namespace) -> int:
    """Print CUDA availability, GPU name, free VRAM and the configured model/quantization."""
    print(f"Backend:       {settings.llm.backend}")
    print(f"Model:         {settings.llm.model_id}")
    print(f"Quantization:  {settings.llm.transformers.quantization}")
    try:
        import torch
    except ImportError:
        print("PyTorch:       not installed (pip install -r requirements.txt)")
        return 1

    print(f"PyTorch:       {torch.__version__} (CUDA build: {torch.version.cuda or 'none'})")
    if not torch.cuda.is_available():
        print("CUDA:          NOT available - the transformers backend needs an NVIDIA GPU and the CUDA build of PyTorch")
        return 1

    free, total = torch.cuda.mem_get_info()
    print(f"GPU:           {torch.cuda.get_device_name(0)}")
    print(f"VRAM:          {free / 1e9:.1f} GB free of {total / 1e9:.1f} GB")
    needed = {"4bit": 6, "8bit": 9, "none": 17}.get(str(settings.llm.transformers.quantization).lower(), 6)
    verdict = "OK" if free / 1e9 >= needed else "probably NOT enough"
    print(f"Estimate:      ~{needed} GB needed for an 8B model at this quantization -> {verdict}")
    try:
        import bitsandbytes  # noqa: F401

        print("bitsandbytes:  installed")
    except ImportError:
        print("bitsandbytes:  NOT installed (needed for 4bit/8bit)")
    return 0


def cmd_ask(settings: Settings, args: argparse.Namespace) -> int:
    """Run the full pipeline once for a query, topic and answer type; print the answer."""
    from collabsearch.llm import create_llm
    from collabsearch.pipeline import CollabSearchPipeline
    from collabsearch.storage import QueryDatabase

    llm = create_llm(settings.llm)
    db = QueryDatabase(settings.storage.query_db_path)
    db.initialize()
    pipeline = CollabSearchPipeline(llm, db)

    topic = args.topic
    if not topic:
        options = pipeline.intent_options(args.query)
        print("Topic options:\n" + "\n".join(f"  {i}. {o}" for i, o in enumerate(options, 1)))
        topic = options[0]
    answer_type = args.answer_type
    if not answer_type:
        options = pipeline.answer_type_options(args.query, topic)
        print("Answer-type options:\n" + "\n".join(f"  {i}. {o}" for i, o in enumerate(options, 1)))
        answer_type = options[0]
    print(f"\nUsing topic: {topic}\nUsing answer type: {answer_type}\n")

    query_id = int(time.time() * 1_000_000)
    db.add_query(query_id, args.query)
    result = pipeline.run(args.query, topic, answer_type, query_id)

    if args.details:
        sections = [
            ("Rewritten query", result.working_query),
            ("Routing", f"{result.synthesis_method.value} via {result.routing.routing_type}/{result.routing.routing_method}"),
            ("Roles", ", ".join(result.roles.as_tuple())),
            (f"Analysis: {result.roles.local}", result.local_analysis),
            (f"Analysis: {result.roles.expert}", result.expert_analysis),
            (f"Analysis: {result.roles.user_analysis}", result.user_analysis),
            ("In favour", result.in_favor),
            ("Against", result.against),
        ]
        for title, body in sections:
            if body:
                print(f"=== {title} ===\n{body}\n")

    print(f"=== Answer ({result.processing_time_seconds:.1f}s) ===\n{result.final_answer}")
    return 0


COMMANDS = {"run": cmd_run, "baseline": cmd_baseline, "check-gpu": cmd_check_gpu, "ask": cmd_ask}


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, load settings and dispatch to a command."""
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config, args.env_file)
    configure_logging(args.log_level or settings.log_level)
    try:
        return COMMANDS[args.command](settings, args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        logger.error("%s", exc, exc_info=logger.isEnabledFor(logging.DEBUG))
        return 1


if __name__ == "__main__":
    sys.exit(main())
