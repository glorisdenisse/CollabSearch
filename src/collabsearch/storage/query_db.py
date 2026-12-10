"""CSV database of CollabSearch queries (cola_database.csv)."""

from __future__ import annotations

from pathlib import Path

from collabsearch.pipeline.models import PipelineResult

COLUMNS = [
    "ID", "Original_Query", "Rewritten_Query", "Selected_Topic_Intent", "Selected_Answer_Type",
    "Routing_Type", "Routing_Method", "Dictionary_Match", "Identified_Topic", "Assigned_Roles",
    "Linguist_Analysis", "Expert_Analysis", "User_Analysis", "In_Favor", "Against",
    "Final_Judgement", "Synthesis_Method", "After_RAG_Agent", "RAG_Source_URLs",
    "Processing_Time_Seconds", "Processing_Time_Seconds_RAG", "Timestamp", "Status",
]


class QueryDatabase:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def initialize(self) -> None:
        """Create the CSV (and its folder) with the schema if it doesn't exist."""
        raise NotImplementedError

    def add_query(self, query_id: int, query_text: str) -> None:
        """Insert a pending row."""
        raise NotImplementedError

    def save_result(self, query_id: int, result: PipelineResult) -> None:
        """Fill in a row from a pipeline result and mark it completed."""
        raise NotImplementedError

    def mark_error(self, query_id: int, message: str) -> None:
        raise NotImplementedError

    def log_rag(self, query_id: int, response: str, source_urls: list[str], seconds: float) -> None:
        """Write After_RAG_Agent / RAG_Source_URLs / Processing_Time_Seconds_RAG (fixed column names)."""
        raise NotImplementedError

    def stats_report(self) -> str:
        """Human-readable statistics for the UI's stats panel."""
        raise NotImplementedError
