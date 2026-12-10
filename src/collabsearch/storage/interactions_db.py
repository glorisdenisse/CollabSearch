"""Excel log of baseline chat interactions (chat_interactions.xlsx)."""

from __future__ import annotations

from pathlib import Path

COLUMNS = [
    "Timestamp", "Session_ID", "User_Query", "AI_Response",
    "Response_Time_Seconds", "Query_Length", "Response_Length",
]


class InteractionsLog:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def initialize(self) -> None:
        raise NotImplementedError

    def save(self, user_query: str, ai_response: str, response_time: float, session_id: str | None = None) -> None:
        raise NotImplementedError

    def stats_report(self) -> str:
        raise NotImplementedError
