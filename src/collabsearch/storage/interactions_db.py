"""Excel log of baseline chat interactions (chat_interactions.xlsx)."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

COLUMNS = [
    "Timestamp", "Session_ID", "User_Query", "AI_Response",
    "Response_Time_Seconds", "Query_Length", "Response_Length",
]


class InteractionsLog:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def initialize(self) -> None:
        with self._lock:
            if self.path.exists():
                logger.info("Interactions log found at %s", self.path)
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(columns=COLUMNS).to_excel(self.path, index=False, engine="openpyxl")
            logger.info("Created interactions log at %s", self.path)

    def save(self, user_query: str, ai_response: str, response_time: float, session_id: str | None = None) -> None:
        """Append one interaction. Errors are logged, never raised, so chat keeps working."""
        row = {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Session_ID": session_id or f"session_{int(time.time())}",
            "User_Query": user_query,
            "AI_Response": ai_response,
            "Response_Time_Seconds": round(response_time, 2),
            "Query_Length": len(user_query),
            "Response_Length": len(ai_response),
        }
        try:
            with self._lock:
                if self.path.exists():
                    df = pd.read_excel(self.path, engine="openpyxl")
                    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
                else:
                    df = pd.DataFrame([row], columns=COLUMNS)
                self.path.parent.mkdir(parents=True, exist_ok=True)
                df.to_excel(self.path, index=False, engine="openpyxl")
            logger.info("Saved interaction to %s (total rows: %d)", self.path, len(df))
        except Exception as exc:
            logger.error("Could not save interaction to %s: %s", self.path, exc)

    def stats_report(self) -> str:
        try:
            if not self.path.exists():
                return "📊 No chat data found. Start chatting to see statistics!"
            df = pd.read_excel(self.path, engine="openpyxl")
            if df.empty:
                return "📊 No interactions recorded yet."

            recent = df.tail(5)[["Timestamp", "User_Query", "Response_Time_Seconds"]].copy()
            recent["User_Query"] = recent["User_Query"].astype(str).map(lambda x: x[:50] + "..." if len(x) > 50 else x)
            return (
                "📊 Chat Database Statistics\n\n"
                "Overall Stats:\n"
                f"- Total Interactions: {len(df)}\n"
                f"- Unique Sessions: {df['Session_ID'].nunique()}\n"
                f"- Average Response Time: {df['Response_Time_Seconds'].mean():.2f} seconds\n"
                f"- Average Query Length: {df['Query_Length'].mean():.0f} characters\n\n"
                f"Recent Interactions:\n{recent.to_string(index=False)}\n\n"
                f"File Location: {self.path.resolve()}"
            )
        except Exception as exc:
            return f"❌ Error reading Excel database: {exc}"
