"""Tests for the ``accessions`` action of literature_search (papers naming given accessions)."""

from typing import Any

import pandas as pd
import pytest

from core.session import SessionManager
from core.state import SessionState, SourceMode
from sdks.openalex import Work, WorkSearchResult
from skills.literature_search.reported import (
    FOUND_IN_DOI_INDEX,
    FOUND_IN_INDEX,
    build_doi_query,
    build_query,
    find_reported,
    parse_target,
)
from skills.literature_search.skill import LiteratureSearchSkill


def work(number: int, abstract: str = "", title: str | None = None) -> Work:
    """A work with an id derived from ``number``."""
    return Work(id=f"https://openalex.org/W{number}", title=title or f"Paper {number}", year=2020,
                doi=f"https://doi.org/10.1/{number}", abstract=abstract)


class FakeOpenAlex:
    """OpenAlex stand-in replaying one result per search (the last one repeats)."""

    def __init__(self, results: list[WorkSearchResult], budget: float | None = 0.9) -> None:
        self.results = results
        self.remaining_budget_usd = budget
        self.searches: list[tuple[str, dict[str, Any]]] = []

    def search_works(self, query: str, **options: Any) -> WorkSearchResult:
        self.searches.append((query, options))
        if self.remaining_budget_usd is not None:
            self.remaining_budget_usd -= 0.001
        return self.results[min(len(self.searches), len(self.results)) - 1]


@pytest.fixture
def paths(tmp_path):
    """Session folders for one test."""
    return SessionManager(tmp_path / "tmp").get_paths("s1")


def _bean_list(numbers: list[str]) -> SessionState:
    state = SessionState(session_id="s1")
    state.set_original_list(pd.DataFrame({"ACCENUMB": numbers, "GENUS": ["Phaseolus"] * len(numbers)}), SourceMode.GENESYS)
    return state


# ----------------------------------------------------------------- engine
def test_parse_target_spellings_and_unsearchable_numbers() -> None:
    """Every spelling is searched; numbers too short or without letters are skipped."""
    assert parse_target("G2333", "phaseolus vulgaris").variants == ["G2333", "G 2333"]
    assert parse_target("G2333", "phaseolus").genus == "Phaseolus"
    assert parse_target("PI 207262").variants == ["PI 207262", "PI207262"]
    assert parse_target("W6 10164").prefix == "W6"
    assert parse_target("TVu-1234").variants == ["TVu-1234", "TVu1234", "TVu 1234"]
    assert parse_target("G4595A").digits == "4595A"
    assert not parse_target("G12").searchable
    assert not parse_target("12345").searchable
    assert parse_target("CWI 1234/A").searchable


def test_regex_matches_every_spelling_but_not_longer_numbers() -> None:
    regex = parse_target("G2333").regex()
    assert regex.search("landrace G 2333 (Colorado)") and regex.search("G-2333") and regex.search("g2333")
    assert not regex.search("G23333") and not regex.search("AG2333")


def test_build_query_adds_crop_terms_and_keywords() -> None:
    query = build_query([parse_target("G2333"), parse_target("PI 207262")], "Phaseolus", 'drought "tolerance"')
    assert query.startswith('("G2333" OR "G 2333" OR "PI 207262" OR "PI207262") AND (Phaseolus OR ')
    assert "bean" in query and query.endswith("AND (drought tolerance)")
    assert build_query([parse_target("G2333")], None) == '("G2333" OR "G 2333")'


def test_find_reported_attributes_papers_and_ignores_entry_labels() -> None:
    """Each paper goes to the accessions its title/abstract names; G1, G2, G3... are labels."""
    works = [
        work(1, "Landrace G 2333 and PI 207262 were resistant."),
        work(2, "Entries G1, G2, G3 and G122 were sown."),
        work(3, "", title="Inheritance of resistance in accession G2333"),
    ]
    client = FakeOpenAlex([WorkSearchResult(total=3, works=works)])
    targets = [parse_target(number, "Phaseolus") for number in ("G2333", "PI 207262", "G122", "G50001")]

    report = find_reported(targets, client)

    assert len(client.searches) == 1 and client.searches[0][1]["scope"] == "title_and_abstract"
    assert set(report.found["G2333"].papers) == {works[0].id, works[2].id}
    assert set(report.found["PI 207262"].papers) == {works[0].id}
    assert not report.found["G122"].papers and not report.found["G50001"].papers
    assert [item.target.number for item in report.reported] == ["G2333", "PI 207262"]
    assert "G 2333" in report.found["G2333"].papers[works[0].id].snippet


def test_find_reported_splits_overflowing_batches_and_groups_by_genus() -> None:
    """A batch with more matches than a page is halved; genera never share a query."""
    overflow = WorkSearchResult(total=500, works=[work(1, "G 2333")])
    fits = WorkSearchResult(total=1, works=[work(2, "G 19833 and CIho 4196")])
    client = FakeOpenAlex([overflow, fits])
    targets = [parse_target("G2333", "Phaseolus"), parse_target("G19833", "Phaseolus"), parse_target("CIho 4196", "Hordeum")]

    report = find_reported(targets, client)

    queries = [query for query, _ in client.searches]
    assert "Phaseolus" in queries[0] and "G19833" in queries[0]
    # Bean batch halved into two queries, then the barley one.
    assert len(queries) == 4 and "Hordeum" in queries[-1] and "G2333" not in queries[-1]
    assert report.found["G19833"].papers and report.found["CIho 4196"].papers


def test_find_reported_deep_uses_fulltext_index_and_stops_on_budget() -> None:
    """Accessions not in abstracts are searched one by one in the full-text index (unverified)."""
    client = FakeOpenAlex([WorkSearchResult(total=0, works=[]), WorkSearchResult(total=1, works=[work(9, "No code here.")])])
    report = find_reported([parse_target("G50001", "Phaseolus")], client, deep=True)

    assert client.searches[-1][1]["scope"] == "all" and report.index_checked == 1
    assert report.found["G50001"].papers[work(9).id].found_in == {FOUND_IN_INDEX}
    assert report.found["G50001"].verified == []

    broke = FakeOpenAlex([WorkSearchResult(total=0, works=[])], budget=0.01)
    stopped = find_reported([parse_target("G2333", "Phaseolus")], broke)
    assert stopped.stopped_for_budget and broke.searches == []


# ------------------------------------------------------------------ skill
def test_accessions_action_annotates_the_candidate_list(paths) -> None:
    """cluster_research 1/0/empty, criteria_research and research_papers are filled; CSV attached."""
    state = _bean_list(["G2333", "G50001", "G12"])
    client = FakeOpenAlex([WorkSearchResult(total=1, works=[work(1, "Accession G 2333 resisted anthracnose.")])])

    result = LiteratureSearchSkill(client_factory=lambda: client).run(state, paths, action="accessions", export=True)

    assert result["status"] == "ok" and result["source"] == "candidate list"
    assert result["accessions_searched"] == 2 and result["accessions_reported"] == 1
    assert result["not_searchable"]["examples"] == ["G12"]
    assert result["reported"][0]["accession"] == "G2333" and result["candidate_list_annotated"]
    frame = state.candidate_list.set_index("ACCENUMB")
    assert frame.at["G2333", "cluster_research"] == 1 and frame.at["G50001", "cluster_research"] == 0
    assert pd.isna(frame.at["G12", "cluster_research"])
    assert frame.at["G2333", "research_papers"] == 1
    assert frame.at["G2333", "criteria_research"].startswith("reported in 1 paper(s): Paper 1 (2020)")
    assert "not found" in frame.at["G50001", "criteria_research"]
    assert state.original_count == 3 and "filtered" in state.turn_events
    exported = pd.read_csv(result["output_files"][0])
    assert list(exported["accession"]) == ["G2333"] and "snippet" in exported.columns


def test_accessions_action_keep_only_keywords_and_given_numbers(paths) -> None:
    """keep_only_reported narrows the list; keywords join the query; numbers work without a list."""
    state = _bean_list(["G2333", "G50001"])
    client = FakeOpenAlex([WorkSearchResult(total=1, works=[work(1, "G 2333 under drought.")])])
    skill = LiteratureSearchSkill(client_factory=lambda: client)

    narrowed = skill.run(state, paths, action="accessions", query="drought", keep_only_reported=True)
    assert narrowed["candidate_rows"] == 1 and list(state.candidate_list["ACCENUMB"]) == ["G2333"]
    assert client.searches[0][0].endswith("AND (drought)")

    empty = SessionState(session_id="s2")
    given = skill.run(empty, paths, action="accessions", accession_numbers=["G2333"], query="common bean drought")
    assert given["status"] == "ok" and given["source"] == "accession_numbers"
    assert given["genera"] == ["Phaseolus"] and not given["candidate_list_annotated"]
    assert empty.candidate_list is None


def test_accessions_action_errors(paths) -> None:
    """No list and no numbers, or only unsearchable numbers, are explained."""
    skill = LiteratureSearchSkill(client_factory=lambda: FakeOpenAlex([WorkSearchResult(total=0, works=[])]))

    nothing = skill.run(SessionState(session_id="s3"), paths, action="accessions")
    assert nothing["status"] == "error" and "accession_numbers" in nothing["message"]

    short = skill.run(SessionState(session_id="s3"), paths, action="accessions", accession_numbers=["G1", "12"])
    assert short["status"] == "error" and "can be searched" in short["message"]

    no_column = SessionState(session_id="s4")
    no_column.set_original_list(pd.DataFrame({"name": ["a"]}), SourceMode.LOCAL)
    assert "ACCENUMB" in skill.run(no_column, paths, action="accessions")["message"]


# ------------------------------------------------------------------- DOIs
def test_parse_target_keeps_dois_and_accepts_dois_as_numbers() -> None:
    target = parse_target("G2333", "Phaseolus", "10.18730/K0ZA~")
    assert target.doi == "10.18730/K0ZA~" and target.searches_code
    assert parse_target("G12", doi="10.18730/ABCD1").searchable  # number too short, DOI still searched

    only_doi = parse_target("https://doi.org/10.18730/k0za~")
    assert only_doi.doi == "10.18730/K0ZA~" and not only_doi.searches_code and only_doi.searchable
    assert parse_target("G2333", doi=float("nan")).doi is None
    assert build_doi_query([target, only_doi], "drought") == '("10.18730/K0ZA") AND (drought)'


def test_find_reported_searches_dois_in_fulltext_index_and_halves_batches() -> None:
    """DOIs go to the full-text index; a batch with matches is halved until one DOI is left."""
    citing = work(7, "Seeds: 10.18730/K0ZA~.")
    client = FakeOpenAlex([
        WorkSearchResult(total=0, works=[]),           # code batch (title/abstract)
        WorkSearchResult(total=2, works=[citing, work(8)]),  # DOI batch of 2 -> has matches
        WorkSearchResult(total=2, works=[citing, work(8)]),  # first half: K0ZA
        WorkSearchResult(total=0, works=[]),           # second half: 5ANEF
    ])
    targets = [parse_target("G2333", "Phaseolus", "10.18730/K0ZA~"), parse_target("PI 207262", "Phaseolus", "10.18730/5ANEF")]

    report = find_reported(targets, client)

    scopes = [options["scope"] for _, options in client.searches]
    assert scopes == ["title_and_abstract", "all", "all", "all"]
    assert "K0ZA" in client.searches[1][0] and "5ANEF" in client.searches[1][0]
    papers = report.found["G2333"].papers
    assert papers[citing.id].found_in == {"abstract"} and "10.18730/K0ZA~" in papers[citing.id].snippet
    assert papers[work(8).id].found_in == {FOUND_IN_DOI_INDEX}
    assert not report.found["PI 207262"].papers


def test_accessions_action_reads_the_doi_column(paths) -> None:
    """The Candidate list DOI column is searched; results annotate the row of the accession."""
    state = SessionState(session_id="d1")
    state.set_original_list(pd.DataFrame({
        "ACCENUMB": ["G2333", "G50001"], "GENUS": ["Phaseolus"] * 2, "DOI": ["10.18730/K0ZA~", None],
    }), SourceMode.GENESYS)
    client = FakeOpenAlex([
        WorkSearchResult(total=0, works=[]),
        WorkSearchResult(total=1, works=[work(5, "Germplasm 10.18730/K0ZA~ was sown.")]),
    ])

    result = LiteratureSearchSkill(client_factory=lambda: client).run(state, paths, action="accessions")

    assert result["dois_searched"] == 1 and result["accessions_reported"] == 1
    assert result["reported"][0]["doi"] == "10.18730/K0ZA~"
    frame = state.candidate_list.set_index("ACCENUMB")
    assert frame.at["G2333", "cluster_research"] == 1 and frame.at["G50001", "cluster_research"] == 0
