from fakes import FakeLLM

from collabsearch.rag.enhancer import NO_RESULTS_MESSAGE, RAGEnhancer
from collabsearch.rag.search import SearchResult
from collabsearch.rag.sources import extract_source_urls, format_response_with_sources


class FakeSearch:
    def __init__(self, results):
        self.results = results
        self.queries = []

    def search(self, query):
        self.queries.append(query)
        return self.results


def test_format_and_extract_sources():
    text = format_response_with_sources("Answer", ["https://www.example.com/a", "https://docs.python.org/3/"])
    assert "1. [example.com](https://www.example.com/a)" in text
    assert "2. [docs.python.org](https://docs.python.org/3/)" in text
    assert extract_source_urls(text) == ["https://www.example.com/a", "https://docs.python.org/3/"]


def test_enhance_searches_rewritten_query_and_appends_sources():
    search = FakeSearch([SearchResult("Title", "Snippet", "https://example.com")])
    llm = FakeLLM(["Validated answer"])
    result = RAGEnhancer(llm, search, max_previous_analysis_chars=10).enhance("orig", "rewritten query", "x" * 50)

    assert search.queries == ["rewritten query"]
    assert result.source_urls == ["https://example.com"]
    assert result.response.startswith("Validated answer")
    assert "[example.com](https://example.com)" in result.response
    system, user = llm.calls[0]
    assert system["role"] == "system"
    assert "x" * 10 in user["content"] and "x" * 11 not in user["content"]  # previous answer truncated


def test_enhance_without_results():
    result = RAGEnhancer(FakeLLM([]), FakeSearch([])).enhance("orig", "", "previous")
    assert result.response == NO_RESULTS_MESSAGE
