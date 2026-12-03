"""Tests for the literature_search skill (OpenAlex papers related to the request)."""

from typing import Any

import pandas as pd
import pytest

from agent.prompts import build_system_prompt
from agent.skill_registry import SkillRegistry
from core.session import SessionManager
from core.state import SessionState, SourceMode
from sdks.openalex import OpenAlexAuthError, OpenAlexConnectionError, Work, WorkSearchResult
from skills.literature_search.skill import (
    MAX_LIMIT,
    LiteratureSearchSkill,
    add_list_context,
    dominant_taxon,
)

WORK = Work(
    id="https://openalex.org/W1",
    doi="https://doi.org/10.1000/bean",
    title="Drought tolerance in common bean",
    year=2019,
    type="article",
    authors=["A. Perez", "B. Lopez", "C. Diaz", "D. Ruiz"],
    venue="Field Crops Research",
    cited_by_count=42,
    is_oa=True,
    oa_url="https://repo.test/bean.pdf",
    abstract="word " * 200,
)


class FakeClient:
    """Stand-in for OpenAlexClient that records calls and replays results or errors."""

    def __init__(self, results: list[WorkSearchResult | Exception]) -> None:
        self.results = results
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def search_works(self, query: str, **options: Any) -> WorkSearchResult:
        self.calls.append((query, options))
        outcome = self.results[min(len(self.calls), len(self.results)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _found(count: int = 1, total: int = 120) -> WorkSearchResult:
    return WorkSearchResult(total=total, works=[WORK] * count)


@pytest.fixture
def session(tmp_path):
    """A session with a bean list (Phaseolus vulgaris dominant)."""
    paths = SessionManager(tmp_path / "tmp").get_paths("s1")
    state = SessionState(session_id="s1")
    frame = pd.DataFrame({
        "ACCENUMB": ["G1", "G2", "G3", "G4"],
        "GENUS": ["Phaseolus", "phaseolus", "Phaseolus", "Vigna"],
        "SPECIES": ["vulgaris", "vulgaris", "lunatus", "unguiculata"],
    })
    state.set_original_list(frame, SourceMode.LOCAL)
    return state, paths


def _skill(results: list[WorkSearchResult | Exception]) -> tuple[LiteratureSearchSkill, FakeClient]:
    client = FakeClient(results)
    return LiteratureSearchSkill(client_factory=lambda: client), client


def test_dominant_taxon() -> None:
    """Genus (and species) are used only when they cover at least half of the list."""
    frame = pd.DataFrame({"GENUS": ["Phaseolus"] * 3 + ["Zea"], "SPECIES": ["vulgaris"] * 2 + ["sp.", "mays"]})
    assert dominant_taxon(frame) == "Phaseolus vulgaris"

    mixed_species = pd.DataFrame({"genus": ["Zea"] * 4, "species": ["mays", "perennis", "luxurians", "mays"]})
    assert dominant_taxon(mixed_species) == "Zea mays"  # exactly half

    no_species_majority = pd.DataFrame({"genus": ["Zea"] * 4, "species": ["mays", "perennis", "luxurians", None]})
    assert dominant_taxon(no_species_majority) == "Zea"

    assert dominant_taxon(pd.DataFrame({"GENUS": ["Zea", "Oryza", "Vigna"]})) is None
    assert dominant_taxon(pd.DataFrame({"ACCENUMB": ["x"]})) is None
    assert dominant_taxon(None) is None


def test_add_list_context() -> None:
    """The taxon is prefixed unless the query already names the genus."""
    assert add_list_context("drought tolerance", "Phaseolus vulgaris") == "Phaseolus vulgaris drought tolerance"
    assert add_list_context("phaseolus heat", "Phaseolus vulgaris") == "phaseolus heat"
    assert add_list_context("drought", None) == "drought"


def test_search_adds_list_taxon_and_caps_results(session) -> None:
    """The list taxon is added, arguments are normalised and abstracts shortened."""
    state, paths = session
    skill, client = _skill([_found(count=2)])

    result = skill.run(state, paths, query="  drought   tolerance ", limit="99", from_year="2015",
                       sort="CITATIONS", open_access_only="true")

    assert result["status"] == "ok"
    query, options = client.calls[0]
    assert query == "Phaseolus vulgaris drought tolerance"
    assert options == {"limit": MAX_LIMIT, "from_year": 2015, "to_year": None, "open_access_only": True,
                       "sort": "citations", "scope": "title_and_abstract",
                       # Only publications: the accession DOI registry and datasets are left out.
                       "filters": {"type": "article|review|preprint|book-chapter|book|dissertation|letter"}}
    assert result["list_taxon_added"] == "Phaseolus vulgaris"
    assert result["total_matches"] == 120 and result["returned"] == 2
    paper = result["papers"][0]
    assert paper["link"] == "https://doi.org/10.1000/bean"
    assert paper["authors"] == "A. Perez, B. Lopez, C. Diaz et al."
    assert len(paper["abstract"]) <= 303
    assert "output_files" not in result
    assert state.candidate_count == 4  # list untouched


def test_list_context_can_be_disabled_and_defaults_apply(session) -> None:
    """use_list_context=false keeps the query as given; bad sort/limit fall back to defaults."""
    state, paths = session
    skill, client = _skill([_found()])

    skill.run(state, paths, query="rice blast", use_list_context=False, sort="best", limit=None)

    query, options = client.calls[0]
    assert query == "rice blast"
    assert options["sort"] == "relevance" and options["limit"] == 10


def test_retries_without_taxon_when_nothing_matches(session) -> None:
    """Zero matches with the taxon -> a second search with the keywords alone."""
    state, paths = session
    skill, client = _skill([WorkSearchResult(total=0), _found()])

    result = skill.run(state, paths, query="aluminium toxicity")

    assert [call[0] for call in client.calls] == ["Phaseolus vulgaris aluminium toxicity", "aluminium toxicity"]
    assert result["query_used"] == "aluminium toxicity" and result["list_taxon_added"] is None
    assert result["returned"] == 1


def test_no_results_and_empty_query(session) -> None:
    """Empty queries are rejected; zero results return guidance."""
    state, paths = session
    skill, client = _skill([WorkSearchResult(total=0)])

    assert skill.run(state, paths, query="   ")["status"] == "error"
    assert client.calls == []

    result = skill.run(state, paths, query="Phaseolus xyz", export=True)
    assert result["status"] == "ok" and result["papers"] == []
    assert "broader" in result["message"] and "output_files" not in result
    assert len(client.calls) == 1  # query already names the genus: no retry


def test_export_writes_csv(session) -> None:
    """export=true writes a CSV with full abstracts and lists it in output_files."""
    state, paths = session
    skill, _ = _skill([_found(count=2)])

    result = skill.run(state, paths, query="drought", export="yes")

    csv_path = result["output_files"][0]
    frame = pd.read_csv(csv_path)
    assert len(frame) == 2
    assert frame.loc[0, "doi"] == "https://doi.org/10.1000/bean"
    assert frame.loc[0, "authors"] == "A. Perez; B. Lopez; C. Diaz; D. Ruiz"
    assert len(frame.loc[0, "abstract"]) > 300
    assert result["file_name"].startswith("literature_")


def test_works_without_a_loaded_list(tmp_path) -> None:
    """No list -> the query is sent unchanged."""
    paths = SessionManager(tmp_path / "tmp").get_paths("s2")
    skill, client = _skill([_found()])

    result = skill.run(SessionState(session_id="s2"), paths, query="cassava mosaic")

    assert result["status"] == "ok" and client.calls[0][0] == "cassava mosaic"


@pytest.mark.parametrize(
    ("error", "fragment"),
    [
        (OpenAlexAuthError("bad key"), "OPENALEX_API_KEY"),
        (OpenAlexConnectionError("down"), "could not be reached"),
    ],
)
def test_errors_become_tool_errors(session, error, fragment) -> None:
    """SDK errors are reported to the model instead of raising."""
    state, paths = session
    skill, _ = _skill([error])

    result = skill.run(state, paths, query="drought")

    assert result["status"] == "error" and fragment in result["message"]


def test_registered_and_described_in_prompt() -> None:
    """The registry discovers the skill and the prompt documents it."""
    registry = SkillRegistry().discover()

    assert registry.get("literature_search") is not None
    assert "literature_search" in registry.describe()
    prompt = build_system_prompt(registry.describe(), "No list loaded.")["content"]
    assert "## Research papers (tool: literature_search)" in prompt
