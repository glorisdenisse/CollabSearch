from fakes import FakeLLM

from collabsearch.pipeline import disambiguation as d


def test_parse_strips_markers_and_instruction_echoes():
    reply = "Here are the results:\n1. Java (programming language)\n- Java (island)\n* Java (coffee)\n"
    assert d.parse_option_lines(reply, d.INTENT_SKIP_PHRASES) == [
        "Java (programming language)", "Java (island)", "Java (coffee)",
    ]


def test_generate_intent_options_uses_llm():
    llm = FakeLLM(["A (one)\nB (two)\nC (three)\nD (four)"])
    assert d.generate_intent_options(llm, "anything") == ["A (one)", "B (two)", "C (three)"]


def test_generate_intent_options_falls_back_on_short_reply():
    llm = FakeLLM(["only one line"])
    assert d.generate_intent_options(llm, "learn java")[0] == "Java (programming language)"


def test_generate_intent_options_falls_back_on_llm_error():
    llm = FakeLLM([RuntimeError("down")])
    options = d.generate_intent_options(llm, "gardening")
    assert len(options) == 3 and all("gardening" in o for o in options)


def test_answer_type_fallback_for_how_to():
    llm = FakeLLM([RuntimeError("down")])
    assert d.generate_answer_type_options(llm, "how to bake bread", "Baking")[0].startswith("Practical Tips")


def test_clean_custom_input_whole_words_only():
    assert d.clean_custom_input("  phyton tutorail ") == "Python tutorial"
    assert d.clean_custom_input("json parsing") == "json parsing"
    assert d.clean_custom_input("javascript basics") == "JavaScript basics"
