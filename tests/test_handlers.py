import pytest

pytest.importorskip("gradio")

from fakes import scripted_pipeline_llm  # noqa: E402

from collabsearch.pipeline import CollabSearchPipeline  # noqa: E402
from collabsearch.ui.handlers import CollabSearchHandlers  # noqa: E402
from collabsearch.ui.state import new_session_state  # noqa: E402


def _visible(update) -> bool:
    return update["visible"]


@pytest.fixture
def handlers(tmp_query_db):
    llm = scripted_pipeline_llm()
    return CollabSearchHandlers(CollabSearchPipeline(llm, tmp_query_db), tmp_query_db, rag=None)


def test_full_flow_topic_then_answer_type(handlers):
    *_, (history, state, msg, main, options, custom) = handlers.submit_query("learn python", [], new_session_state())
    assert _visible(options) and not _visible(custom)
    assert state["intent_options"][0] == "Python (programming language)"
    assert history[-1]["content"].startswith("🎯")

    (history, state, *_rows), = handlers.select_option(0, history, state)
    assert state["step"] == "answer_type_selection"
    assert state["selected_topic_intent"] == "Python (programming language)"
    assert history[-1]["content"].startswith("📝")
    assert len(history) == 2  # intent bubble replaced, user message kept

    updates = list(handlers.select_option(1, history, state))  # "Practical Tips (steps)"
    assert updates[0][0][-1]["content"].startswith("🔄")
    history, state, main, options, custom = updates[-1]
    assert history[-1]["content"] == "SOLUTION"
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert state["working_query"] and not state["processing"]
    assert not _visible(options)


def test_other_then_cancel_restores_options(handlers):
    *_, (history, state, *_rest) = handlers.submit_query("learn python", [], new_session_state())
    history, state, main, options, custom, text = handlers.other_option(history, state)
    assert state["waiting_for_custom"] and _visible(custom) and not _visible(main)

    history, state, main, options, custom, text = handlers.cancel_custom(history, state)
    assert _visible(options) and not state["waiting_for_custom"]
    assert history[-1]["content"].startswith("🎯")


def test_custom_topic_then_custom_answer_type(handlers):
    *_, (history, state, *_rest) = handlers.submit_query("learn phyton", [], new_session_state())
    history, state, *_ = handlers.other_option(history, state)
    *_, (history, state, *_rows, text) = handlers.submit_custom("phyton web apps", history, state)
    assert state["selected_topic_intent"] == "Python web apps"
    history, state, *_ = handlers.other_option(history, state)
    *_, (history, state, *_rows, text) = handlers.submit_custom("Historical timeline", history, state)
    assert history[-1]["content"] in {"SUMMARY", "SOLUTION", "FINAL JUDGEMENT"}


def test_fact_check_states(handlers):
    (history, state, msg), = handlers.fact_check([], new_session_state())
    assert "disabled" in history[-1]["content"]

    handlers.rag = object()  # any non-None value enables the checks below
    (history, state, msg), = handlers.fact_check([], new_session_state())
    assert "No query to enhance" in history[-1]["content"]
