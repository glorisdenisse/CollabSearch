from fakes import ROLES_REPLY, FakeLLM

from collabsearch.pipeline import roles


def test_parse_valid_list():
    assert roles.parse_roles(ROLES_REPLY)[1] == "Senior Python Developer"


def test_parse_list_with_surrounding_text():
    assert roles.parse_roles(f"Sure! Here it is:\n{ROLES_REPLY}\nHope that helps") is not None


def test_parse_rejects_code_and_short_lists():
    assert roles.parse_roles("[__import__('os').system('echo hi'), 'a', 'b', 'c']") is None
    assert roles.parse_roles('["only", "three", "items"]') is None
    assert roles.parse_roles("no list here") is None


def test_get_roles_retries_then_succeeds():
    llm = FakeLLM(["garbage", ROLES_REPLY])
    role_map = roles.get_roles(llm, "Python")
    assert role_map.topic == "Python (programming language)"
    assert role_map.as_tuple() == ("Senior Python Developer", "Software Architect", "Python Educator")


def test_get_roles_fallback():
    role_map = roles.get_roles(FakeLLM(["x", "y", "z"]), "Python", max_attempts=3)
    assert role_map.topic == "General Knowledge"
    assert role_map.user_analysis == "End User Analyst"
