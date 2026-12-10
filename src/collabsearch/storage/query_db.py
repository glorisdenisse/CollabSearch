"""CSV database of CollabSearch queries (cola_database.csv)."""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime
from pathlib import Path

import pandas as pd

from collabsearch.pipeline.models import PipelineResult

logger = logging.getLogger(__name__)

COLUMNS = [
    "ID", "Original_Query", "Rewritten_Query", "Selected_Topic_Intent", "Selected_Answer_Type",
    "Routing_Type", "Routing_Method", "Dictionary_Match", "Identified_Topic", "Assigned_Roles",
    "Linguist_Analysis", "Expert_Analysis", "User_Analysis", "In_Favor", "Against",
    "Final_Judgement", "Synthesis_Method", "After_RAG_Agent", "RAG_Source_URLs",
    "Processing_Time_Seconds", "Processing_Time_Seconds_RAG", "Timestamp", "Status",
]


class QueryDatabase:
    """Every cell is stored as text; numeric columns are converted only for statistics."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    # -- internal helpers --------------------------------------------------

    def _read(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=COLUMNS)
        df = pd.read_csv(self.path, dtype=str, keep_default_na=False)
        for col in COLUMNS:  # tolerate older files with fewer columns
            if col not in df.columns:
                df[col] = ""
        return df

    def _write(self, df: pd.DataFrame) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.path, index=False)

    def _update(self, query_id: int, values: dict[str, object]) -> bool:
        with self._lock:
            df = self._read()
            mask = df["ID"] == str(query_id)
            if not mask.any():
                logger.warning("Query ID %s not found in database", query_id)
                return False
            for col, value in values.items():
                df.loc[mask, col] = "" if value is None else str(value)
            self._write(df)
            return True

    # -- public API --------------------------------------------------------

    def initialize(self) -> None:
        """Create the CSV (and its folder) with the schema if it doesn't exist."""
        with self._lock:
            if self.path.exists():
                logger.info("Query database found at %s", self.path)
                return
            self._write(pd.DataFrame(columns=COLUMNS))
            logger.info("Created query database at %s", self.path)

    def add_query(self, query_id: int, query_text: str) -> None:
        """Insert a pending row."""
        row = {col: "" for col in COLUMNS}
        row.update(
            ID=str(int(query_id)),
            Original_Query=str(query_text),
            Timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            Status="pending",
        )
        with self._lock:
            df = self._read()
            df = pd.concat([df, pd.DataFrame([row], columns=df.columns)], ignore_index=True)
            self._write(df)
        logger.info("Added query %s to database", query_id)

    def save_result(self, query_id: int, result: PipelineResult) -> None:
        """Fill in a row from a pipeline result and mark it completed."""
        self._update(query_id, {
            "Original_Query": result.original_query,
            "Rewritten_Query": result.working_query,
            "Selected_Topic_Intent": result.selected_topic_intent,
            "Selected_Answer_Type": result.selected_answer_type,
            "Routing_Type": result.routing.routing_type,
            "Routing_Method": result.routing.routing_method,
            "Dictionary_Match": result.routing.dictionary_match,
            "Identified_Topic": result.roles.topic,
            "Assigned_Roles": json.dumps(list(result.roles.as_tuple())),
            "Linguist_Analysis": result.local_analysis,
            "Expert_Analysis": result.expert_analysis,
            "User_Analysis": result.user_analysis,
            "In_Favor": result.in_favor,
            "Against": result.against,
            "Final_Judgement": result.final_answer,
            "Synthesis_Method": result.synthesis_method.value,
            "Processing_Time_Seconds": result.processing_time_seconds,
            "Status": "completed",
        })

    def mark_error(self, query_id: int, message: str) -> None:
        self._update(query_id, {"Status": "error", "Final_Judgement": f"ERROR: {message}"})

    def log_rag(self, query_id: int, response: str, source_urls: list[str], seconds: float) -> None:
        """Write After_RAG_Agent / RAG_Source_URLs / Processing_Time_Seconds_RAG (fixed column names)."""
        self._update(query_id, {
            "After_RAG_Agent": response,
            "RAG_Source_URLs": json.dumps(source_urls),
            "Processing_Time_Seconds_RAG": round(seconds, 2),
        })

    def stats_report(self) -> str:
        """Human-readable statistics for the UI's stats panel."""
        try:
            df = self._read()
        except Exception as exc:
            return f"❌ ERROR READING DATABASE: {exc}\n\nCheck that {self.path} exists and is a valid CSV."

        total = len(df)
        status = df["Status"]
        completed_df = df[status == "completed"]
        completed = len(completed_df)

        def distribution(title: str, column: str, top: int | None = None) -> str:
            counts = completed_df[column][completed_df[column].str.strip() != ""].value_counts()
            if top:
                counts = counts.head(top)
            if counts.empty:
                return ""
            lines = "".join(f"\n   - {k}: {v}" for k, v in counts.items())
            return f"\n{title}{lines}"

        times = pd.to_numeric(completed_df["Processing_Time_Seconds"], errors="coerce").dropna()
        time_stats = ""
        latest = "n/a"
        if not times.empty:
            time_stats = (f"\n⏱️ Processing Times:\n   - Average: {times.mean():.2f}s"
                          f"\n   - Minimum: {times.min():.2f}s\n   - Maximum: {times.max():.2f}s")
            latest = f"{times.iloc[-1]:.2f}s"

        report = (
            "📈 COMPREHENSIVE DATABASE STATISTICS\n"
            "=====================================\n"
            "📊 Query Status:\n"
            f"  - Total Queries: {total}\n"
            f"  - Completed: {completed}\n"
            f"  - Pending: {int((status == 'pending').sum())}\n"
            f"  - Errors: {int((status == 'error').sum())}\n"
            f"{time_stats}"
            f"{distribution('📊 Routing Distribution:', 'Routing_Type')}"
            f"{distribution('🔍 Method Breakdown:', 'Routing_Method')}"
            f"{distribution('🔑 Dictionary Matches:', 'Dictionary_Match')}"
            f"{distribution('⚙️ Synthesis Methods:', 'Synthesis_Method')}"
            f"{distribution('🏷️ Topics Identified:', 'Identified_Topic', top=5)}"
            f"\n\n🗂️ Database file: {self.path}\n\n📋 Recent Queries (Last 5):\n"
        )

        if total:
            cols = ["ID", "Original_Query", "Routing_Type", "Synthesis_Method", "Identified_Topic", "Status", "Timestamp"]
            recent = df.tail(5)[cols].replace("", "Not Set")
            recent["Original_Query"] = recent["Original_Query"].map(lambda x: x[:50] + "..." if len(x) > 50 else x)
            report += recent.to_string(index=False, max_colwidth=50)
        else:
            report += "(no queries yet)"

        report += f"\n\n📊 SUMMARY: {completed} of {total} queries processed; latest processing time: {latest}"
        return report
