"""Tests for the OpenAlex SDK (query building, parsing, retries, errors)."""

import httpx
import pytest

from core.config import Settings
from sdks.openalex import (
    OpenAlexAuthError,
    OpenAlexClient,
    OpenAlexError,
    OpenAlexRequestError,
    Work,
    rebuild_abstract,
)

WORKS_URL = "https://openalex.test/works"

WORK_PAYLOAD = {
    "id": "https://openalex.org/W1",
    "doi": "https://doi.org/10.1000/bean",
    "display_name": "Drought tolerance in common bean",
    "publication_year": 2019,
    "type": "article",
    "authorships": [
        {"author": {"display_name": "A. Perez"}},
        {"author": {"display_name": "B. Lopez"}},
        {"author": {"display_name": "C. Diaz"}},
        {"author": {"display_name": "D. Ruiz"}},
        {"author": None},
    ],
    "primary_location": {"source": {"display_name": "Field Crops Research"}},
    "cited_by_count": 42,
    "open_access": {"is_oa": True, "oa_url": "https://repo.test/bean.pdf"},
    "abstract_inverted_index": {"Common": [0], "bean": [1], "tolerates": [2], "drought.": [3]},
}

NO_EXTRAS_PAYLOAD = {"id": "https://openalex.org/W2", "display_name": "Untitled note"}


class Recorder:
    """Callable transport handler that records requests and replays responses."""

    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = responses
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses[min(len(self.requests), len(self.responses)) - 1]


def _ok(results: list[dict] | None = None, count: int = 2) -> httpx.Response:
    """A successful works page."""
    return httpx.Response(200, json={"meta": {"count": count}, "results": results or [WORK_PAYLOAD, NO_EXTRAS_PAYLOAD]})


def _client(responses: list[httpx.Response], **kwargs) -> tuple[OpenAlexClient, Recorder]:
    """Client wired to a recording mock transport (no retry pauses)."""
    recorder = Recorder(responses)
    kwargs.setdefault("api_key", "secret-key")
    client = OpenAlexClient(WORKS_URL, transport=httpx.MockTransport(recorder), **kwargs)
    client._sleep_backoff = lambda *_args, **_kw: None  # type: ignore[method-assign]
    return client, recorder


def test_rebuild_abstract_orders_words_and_handles_missing() -> None:
    """Words are placed by position, including repeated words."""
    assert rebuild_abstract({"b": [1, 3], "a": [0], "c": [2]}) == "a b c b"
    assert rebuild_abstract(None) is None
    assert rebuild_abstract({}) is None


def test_work_parsing_and_summary() -> None:
    """Raw works become typed Work objects with compact summaries."""
    work = Work.from_api(WORK_PAYLOAD)

    assert work.title == "Drought tolerance in common bean"
    assert work.authors == ["A. Perez", "B. Lopez", "C. Diaz", "D. Ruiz"]
    assert work.authors_short() == "A. Perez, B. Lopez, C. Diaz et al."
    assert work.venue == "Field Crops Research"
    assert work.is_oa and work.oa_url == "https://repo.test/bean.pdf"
    assert work.abstract == "Common bean tolerates drought."
    assert work.link == "https://doi.org/10.1000/bean"

    summary = work.summary(abstract_chars=12)
    assert summary["abstract"] == "Common bean..."
    assert summary["cited_by_count"] == 42
    assert work.summary(abstract_chars=0)["abstract"] is None

    bare = Work.from_api(NO_EXTRAS_PAYLOAD)
    assert bare.link == "https://openalex.org/W2"
    assert bare.authors == [] and bare.abstract is None and bare.cited_by_count == 0


def test_search_builds_query_and_sends_key_in_header() -> None:
    """Parameters map to OpenAlex syntax; the key never appears in the URL."""
    client, recorder = _client([_ok()], mailto="me@test.org")

    result = client.search_works(
        "Phaseolus drought",
        limit=500,
        from_year=2015,
        to_year=2020,
        open_access_only=True,
        work_type="Article",
        sort="citations",
        filters={"institutions.country_code": "CO"},
    )

    assert result.total == 2 and len(result.works) == 2
    request = recorder.requests[0]
    params = request.url.params

    assert request.headers["Authorization"] == "Bearer secret-key"
    assert "secret-key" not in str(request.url)
    assert params["search"] == "Phaseolus drought"
    assert params["per-page"] == "200"  # capped at the OpenAlex maximum
    assert params["sort"] == "cited_by_count:desc"
    assert params["mailto"] == "me@test.org"
    assert params["filter"] == (
        "from_publication_date:2015-01-01,to_publication_date:2020-12-31,"
        "open_access.is_oa:true,type:article,institutions.country_code:CO"
    )
    assert "abstract_inverted_index" in params["select"]


def test_scoped_search_uses_filter_and_minimal_params() -> None:
    """Title/abstract scope becomes a filter; optional params are omitted."""
    client, recorder = _client([_ok()], api_key=None)

    client.search_works("bean, drought | heat", scope="title_and_abstract", limit=0)

    request = recorder.requests[0]
    params = request.url.params
    assert "Authorization" not in request.headers
    assert "search" not in params and "mailto" not in params
    assert params["filter"] == "title_and_abstract.search:bean drought heat"
    assert params["per-page"] == "1"
    assert params["sort"] == "relevance_score:desc"


def test_invalid_arguments_raise_before_any_request() -> None:
    """Empty query, unknown sort/scope and inverted years are rejected locally."""
    client, recorder = _client([_ok()])

    for kwargs in ({"query": "  "}, {"query": "x", "sort": "best"}, {"query": "x", "scope": "body"},
                   {"query": "x", "from_year": 2020, "to_year": 2010}):
        with pytest.raises(OpenAlexError):
            client.search_works(**kwargs)

    assert recorder.requests == []


def test_rate_limit_is_retried_then_succeeds() -> None:
    """429 and 5xx answers are retried."""
    client, recorder = _client([httpx.Response(429, json={"message": "slow down"}), httpx.Response(503), _ok()])

    assert len(client.search_works("bean").works) == 2
    assert len(recorder.requests) == 3


def test_errors_are_mapped() -> None:
    """Rejected key, bad request and exhausted retries raise typed errors."""
    client, recorder = _client([httpx.Response(401, json={"error": "Invalid API key"})])
    with pytest.raises(OpenAlexAuthError, match="Invalid API key"):
        client.search_works("bean")
    assert len(recorder.requests) == 1  # not retried

    client, _ = _client([httpx.Response(400, json={"error": "Invalid query", "message": "bad filter"})])
    with pytest.raises(OpenAlexRequestError) as info:
        client.search_works("bean")
    assert info.value.status_code == 400 and "bad filter" in str(info.value)

    client, recorder = _client([httpx.Response(500, text="boom")])
    with pytest.raises(OpenAlexRequestError):
        client.search_works("bean")
    assert len(recorder.requests) == client.max_retries


def test_connection_error_is_mapped() -> None:
    """Network failures surface as OpenAlexConnectionError after the retries."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("unreachable", request=request)

    client = OpenAlexClient(WORKS_URL, transport=httpx.MockTransport(handler))
    client._sleep_backoff = lambda *_args, **_kw: None  # type: ignore[method-assign]

    with pytest.raises(OpenAlexError, match="Could not reach OpenAlex"):
        client.search_works("bean")


def test_from_settings() -> None:
    """Settings feed the URL, key, mailto and timeout; a blank URL is rejected."""
    settings = Settings(
        openalex_api_url=WORKS_URL + "/", openalex_api_key="k", openalex_mailto="me@test.org",
        openalex_timeout=5, _env_file=None,
    )
    client = OpenAlexClient.from_settings(settings)

    assert client.works_url == WORKS_URL
    assert client.has_api_key and client.mailto == "me@test.org"
    assert client._http.timeout.read == 5

    with pytest.raises(OpenAlexError):
        OpenAlexClient.from_settings(Settings(openalex_api_url="", _env_file=None))
