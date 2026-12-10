import pandas as pd
import pytest
from fakes import FakeLLM, scripted_pipeline_llm

from collabsearch.pipeline import CollabSearchPipeline, SynthesisMethod


def _run(llm, db, answer_type):
    db.add_query(1, "learn python")
    return CollabSearchPipeline(llm, db).run("learn python", "Python (programming language)", answer_type, 1)


def test_informational_path(tmp_query_db):
    llm = scripted_pipeline_llm()
    result = _run(llm, tmp_query_db, "Informative (facts)")
    assert result.synthesis_method is SynthesisMethod.INFORMATIONAL
    assert result.final_answer == "SUMMARY"
    assert result.working_query == "How do I start learning Python programming?"  # quotes stripped
    assert result.roles.expert == "Software Architect"
    assert (result.in_favor, result.against) == ("", "")


def test_decision_making_path_runs_both_stances(tmp_query_db):
    llm = scripted_pipeline_llm()
    result = _run(llm, tmp_query_db, "Comparison (pros and cons)")
    assert result.synthesis_method is SynthesisMethod.DECISION_MAKING
    assert (result.in_favor, result.against, result.final_answer) == ("STANCE", "STANCE", "FINAL JUDGEMENT")
    stance_prompts = [p for p in llm.prompts() if "stance detection" in p]
    assert len(stance_prompts) == 2


def test_solution_path_and_database_row(tmp_query_db):
    result = _run(scripted_pipeline_llm(), tmp_query_db, "Practical Tips (steps)")
    assert result.final_answer == "SOLUTION"
    row = pd.read_csv(tmp_query_db.path, dtype=str, keep_default_na=False).iloc[0]
    assert row["Status"] == "completed"
    assert row["Final_Judgement"] == "SOLUTION"
    assert row["Routing_Method"] == "exact_match"


def test_expert_prompts_use_roles_and_answer_type(tmp_query_db):
    llm = scripted_pipeline_llm()
    _run(llm, tmp_query_db, "Practical Tips (steps)")
    systems = [c[0]["content"] for c in llm.calls if c[0]["role"] == "system"]
    assert systems == [
        "You are a Senior Python Developer.",
        "You are a Software Architect.",
        "You are a Python Educator.",
    ]
    assert any("Format your response as PRACTICAL TIPS" in p for p in llm.prompts())


def test_failure_marks_row_as_error(tmp_query_db):
    llm = FakeLLM([RuntimeError("gpu on fire")])
    with pytest.raises(Exception):
        _run(llm, tmp_query_db, "Informative (facts)")
    assert pd.read_csv(tmp_query_db.path, dtype=str).iloc[0]["Status"] == "error"
