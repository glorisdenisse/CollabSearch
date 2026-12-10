import json

import pandas as pd

from collabsearch.pipeline.models import PipelineResult, RoleMap, RoutingInfo, SynthesisMethod
from collabsearch.storage.query_db import COLUMNS


def _result() -> PipelineResult:
    return PipelineResult(
        original_query="what is java",
        working_query="What is the Java programming language?",
        selected_topic_intent="Java (programming language)",
        selected_answer_type="Informative (facts)",
        synthesis_method=SynthesisMethod.INFORMATIONAL,
        routing=RoutingInfo("DICTIONARY", "exact_match", "informative", True, "Informative (facts)"),
        roles=RoleMap("Java", "Developer", "Architect", "Teacher"),
        final_answer="Java is a language.",
        processing_time_seconds=1.5,
    )


def test_initialize_creates_schema(tmp_query_db):
    assert list(pd.read_csv(tmp_query_db.path).columns) == COLUMNS


def test_stats_with_no_completed_queries_does_not_crash(tmp_query_db):
    tmp_query_db.add_query(1, "pending query")
    report = tmp_query_db.stats_report()
    assert "Total Queries: 1" in report and "Pending: 1" in report and "ERROR" not in report


def test_save_result_and_log_rag(tmp_query_db):
    tmp_query_db.add_query(42, "what is java")
    tmp_query_db.save_result(42, _result())
    tmp_query_db.log_rag(42, "updated answer", ["https://example.com"], 2.346)

    df = pd.read_csv(tmp_query_db.path, dtype=str, keep_default_na=False)
    assert list(df.columns) == COLUMNS  # no stray "After RAG Agent" / "RAG_Timestamp" columns
    row = df.iloc[0]
    assert row["Status"] == "completed"
    assert row["Synthesis_Method"] == "informational"
    assert json.loads(row["Assigned_Roles"]) == ["Developer", "Architect", "Teacher"]
    assert row["After_RAG_Agent"] == "updated answer"
    assert json.loads(row["RAG_Source_URLs"]) == ["https://example.com"]
    assert row["Processing_Time_Seconds_RAG"] == "2.35"

    report = tmp_query_db.stats_report()
    assert "Completed: 1" in report and "informational: 1" in report


def test_mark_error(tmp_query_db):
    tmp_query_db.add_query(7, "q")
    tmp_query_db.mark_error(7, "model crashed")
    assert "Errors: 1" in tmp_query_db.stats_report()
