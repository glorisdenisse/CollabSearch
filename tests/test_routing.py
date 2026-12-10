from fakes import FakeLLM

from collabsearch.pipeline import routing
from collabsearch.pipeline.models import SynthesisMethod


def test_exact_dictionary_match_skips_llm():
    llm = FakeLLM([])
    method, info = routing.route_synthesis(llm, "Practical Tips (steps)", "q")
    assert method is SynthesisMethod.SOLUTION_FOCUSED
    assert (info.routing_type, info.routing_method, info.dictionary_match) == ("DICTIONARY", "exact_match", "practical tips")
    assert llm.calls == []


def test_partial_dictionary_match():
    method, info = routing.route_synthesis(FakeLLM([]), "Comparison/Evaluation (pros/cons)", "q")
    assert method is SynthesisMethod.DECISION_MAKING
    assert info.routing_method == "partial_match"


def test_llm_routing_when_no_dictionary_match():
    llm = FakeLLM(["SOLUTION_FOCUSED"])
    method, info = routing.route_synthesis(llm, "Historical timeline", "history of rome")
    assert method is SynthesisMethod.SOLUTION_FOCUSED
    assert (info.routing_type, info.routing_method) == ("LLM", "dictionary_fallback")


def test_invalid_llm_reply_uses_keyword_fallback_and_can_reach_decision_making():
    # Regression: the notebook's fallback returned "DECISION_MAKING" (upper case),
    # which never matched, so these queries always got the informational path.
    llm = FakeLLM(["I think maybe decisions?"])
    method, _ = routing.route_synthesis(llm, "Historical timeline", "which laptop is better, should i compare")
    assert method is SynthesisMethod.DECISION_MAKING


def test_empty_answer_type_goes_to_llm():
    method, info = routing.route_synthesis(FakeLLM(["INFORMATIONAL"]), "", "q")
    assert method is SynthesisMethod.INFORMATIONAL
    assert info.routing_method == "no_answer_type_provided"


def test_keyword_fallback_default_is_informational():
    assert routing.keyword_fallback("the moon", None) is SynthesisMethod.INFORMATIONAL
