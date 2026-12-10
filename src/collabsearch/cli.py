"""Command-line entry point.

Commands:
    collabsearch run        Launch the CollabSearch Gradio app.
    collabsearch baseline   Launch the baseline (single-turn) chat app.
    collabsearch check-gpu  Report CUDA / GPU / VRAM status.
    collabsearch ask QUERY  Run the pipeline headless with explicit choices.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with the run/baseline/check-gpu/ask subcommands."""
    raise NotImplementedError


def configure_logging(level: str) -> None:
    """Set up root logging (replaces the notebook's print statements)."""
    raise NotImplementedError


def cmd_run(args: argparse.Namespace) -> int:
    """Build services from config and launch the CollabSearch UI."""
    raise NotImplementedError


def cmd_baseline(args: argparse.Namespace) -> int:
    """Launch the baseline chat UI."""
    raise NotImplementedError


def cmd_check_gpu(args: argparse.Namespace) -> int:
    """Print CUDA availability, GPU name, free VRAM and the configured model/quantization."""
    raise NotImplementedError


def cmd_ask(args: argparse.Namespace) -> int:
    """Run the full pipeline once for a query, topic and answer type; print the answer."""
    raise NotImplementedError


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, load settings and dispatch to a command."""
    raise NotImplementedError
