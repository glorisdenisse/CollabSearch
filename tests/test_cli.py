import pytest

from collabsearch.cli import build_parser


def test_parser_commands():
    parser = build_parser()
    args = parser.parse_args(["ask", "what is java", "--topic", "Java (island)", "--details"])
    assert (args.command, args.query, args.topic, args.details) == ("ask", "what is java", "Java (island)", True)
    assert parser.parse_args(["run", "--port", "8000", "--share"]).share is True
    assert parser.parse_args(["check-gpu"]).command == "check-gpu"


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])
