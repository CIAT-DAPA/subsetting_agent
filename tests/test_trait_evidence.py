"""Tests for the trait evidence of literature_search (does a paper state an accession tolerant/resistant?)."""

from typing import Any

import pandas as pd
import pytest

from core.session import SessionManager
from core.state import LITERATURE_ACCESSIONS_KEY, SessionState, SourceMode
from sdks.openalex import Work, WorkSearchResult
from skills.literature_search.discover import collect_codes
from skills.literature_search.skill import LiteratureSearchSkill
from skills.literature_search.trait_evidence import (
    MENTIONED,
    NOT_CLASSIFIED,
    STATED,
    STATED_OTHER_TRAIT,
    STATED_SUSCEPTIBLE,
    asks_for_trait,
    classify_mention,
    trait_terms,
)

ANTHRACNOSE = trait_terms("common bean anthracnose resistance")


def label(text: str, code: str, traits=ANTHRACNOSE, title: str = "Anthracnose in common bean") -> str:
    """Label of the first mention of ``code`` in ``text``."""
    start = text.index(code)
    return classify_mention(text, start, start + len(code), traits, title)[0]


# --------------------------------------------------------------- traits
def test_trait_terms_from_the_request() -> None:
    """Known traits bring their synonyms; unknown ones keep the request's own words."""
    assert ANTHRACNOSE.traits == ("anthracnose",) and "colletotrichum" in ANTHRACNOSE.terms
    drought = trait_terms("barley drought tolerance")
    assert drought.traits == ("drought",) and "water deficit" in drought.terms
    # Crops, scientific names and generic words are not traits.
    assert trait_terms("Phaseolus vulgaris zinc accessions").terms == ("zinc",)
    assert trait_terms("").terms == () and trait_terms("").found_in("anything")
    assert asks_for_trait("anthracnose resistance") and not asks_for_trait("germplasm used in heat studies")


# ------------------------------------------------------------- sentences
@pytest.mark.parametrize(("text", "code", "expected"), [
    ("The Andean landrace G 2333 was resistant to all races of C. lindemuthianum tested.", "G 2333", STATED),
    ("We used G 122 as susceptible check and G 2333 as resistant check.", "G 122", STATED_SUSCEPTIBLE),
    ("We used G 122 as susceptible check and G 2333 as resistant check.", "G 2333", STATED),
    ("Resistant genotypes included G 2333 and AND 277, whereas G 122 was highly susceptible.", "G 2333", STATED),
    ("Resistant genotypes included G 2333 and AND 277, whereas G 122 was highly susceptible.", "G 122", STATED_SUSCEPTIBLE),
    ("Seeds of G 2333 were obtained from CIAT, Colombia.", "G 2333", MENTIONED),
    ("Accessions G 2333 and G 19833 were screened for anthracnose resistance in the field.", "G 19833", MENTIONED),
    ("G 2333 (Colorado de Teopisca; Mexico) is not resistant to race 73.", "G 2333", STATED_SUSCEPTIBLE),
    ("G 2333 was the least affected genotype in the trial.", "G 2333", STATED),
    ("PI 207262 was less susceptible than the check.", "PI 207262", STATED),
    ("G 2333 showed tolerance to drought.", "G 2333", STATED_OTHER_TRAIT),
    ("Cultivar PI 207262 is an important source of resistance to anthracnose.", "PI 207262", STATED),
    ("The landrace G 2333 carries a three gene pyramid for anthracnose resistance.", "G 2333", STATED),
    ("Paloma (resistant) x PI 207262 (susceptible) was inoculated with race 3481.", "PI 207262", STATED_SUSCEPTIBLE),
    # The noun alone is the paper's topic, not a claim about the accession.
    ("A region associated with anthracnose resistance was compared with the genome of accession G19833.",
     "G19833", MENTIONED),
    # Yield of another line is not a trait of the parent.
    ("The highest yielding line came from the population involving a parent (G 1805).", "G 1805", MENTIONED),
])
def test_classify_mention(text: str, code: str, expected: str) -> None:
    assert label(text, code) == expected


def test_sentence_boundaries_and_trait_context() -> None:
    """Abbreviations do not end sentences; the trait may sit in the previous sentence or title."""
    text = "Anthracnose (C. lindemuthianum) was scored by Pastor et al. in 2019. G 2333 was resistant."
    start = text.index("G 2333")
    found, sentence = classify_mention(text, start, start + 6, ANTHRACNOSE, "Paper")
    assert found == STATED and sentence == "G 2333 was resistant."
    # A bare claim right after a sentence about another trait is about that trait.
    assert label("Plants were grown under drought stress. G 2333 was tolerant.", "G 2333") == STATED_OTHER_TRAIT
    # Cues of another sentence do not count.
    assert label("G 2333 was sown in 2019. Most lines were resistant.", "G 2333") == MENTIONED


# --------------------------------------------------------------- engine
def work(number: int, abstract: str = "", title: str | None = None) -> Work:
    return Work(id=f"https://openalex.org/W{number}", title=title or f"Bean anthracnose paper {number}",
                year=2020, doi=f"https://doi.org/10.1/{number}", abstract=abstract)


def test_collect_codes_keeps_the_strongest_evidence_per_paper() -> None:
    """A paper naming an accession twice gets the strongest label of its sentences."""
    works = [work(1, "Seeds of G 2333 came from CIAT. G 2333 was resistant to anthracnose."),
             work(2, "G 2333 was sown in Palmira.")]
    evidence = collect_codes(works, genus="Phaseolus", traits=ANTHRACNOSE)

    papers = evidence["G2333"].papers
    assert papers[works[0].id].evidence == STATED and papers[works[1].id].evidence == MENTIONED
    assert papers[works[0].id].evidence_sentence == "G 2333 was resistant to anthracnose."
    summary = evidence["G2333"].summary()
    assert summary["papers_stating_trait"] == 1 and summary["papers"][0]["evidence"] == STATED
    assert "evidence_sentence" not in summary["papers"][1]
    # Without trait words nothing is classified.
    assert collect_codes(works, genus="Phaseolus")["G2333"].papers[works[0].id].evidence == NOT_CLASSIFIED


# ---------------------------------------------------------------- skill
class FakeOpenAlex:
    def __init__(self, results: list[WorkSearchResult]) -> None:
        self.results = results
        self.remaining_budget_usd = 0.9
        self.searches: list[tuple[str, dict[str, Any]]] = []

    def search_works(self, query: str, **options: Any) -> WorkSearchResult:
        self.searches.append((query, options))
        return self.results[min(len(self.searches), len(self.results)) - 1]


class Record:
    def __init__(self, **fields: Any) -> None:
        self.fields = fields

    def flatten(self) -> dict[str, Any]:
        return self.fields


class FakeGenesys:
    CATALOGUE = [{"ACCENUMB": number, "INSTCODE": "COL003", "GENUS": "Phaseolus", "TAXONNAME": "Phaseolus vulgaris"}
                 for number in ("G2333", "G122", "G19833")]

    def iter_accessions(self, accession_filter: Any, max_records: int | None = None):
        numbers = set(accession_filter.accession_numbers or [])
        for fields in self.CATALOGUE:
            if fields["ACCENUMB"] in numbers:
                yield Record(**fields)


@pytest.fixture
def paths(tmp_path):
    return SessionManager(tmp_path / "tmp").get_paths("s1")


ABSTRACTS = [
    work(1, "G 2333 was resistant to all races of Colletotrichum lindemuthianum, whereas G 122 was susceptible."),
    work(2, "Seeds of G 19833 and G 2333 were provided by CIAT."),
]


def _skill(client: FakeOpenAlex) -> LiteratureSearchSkill:
    return LiteratureSearchSkill(client_factory=lambda: client, genesys_factory=FakeGenesys)


def test_discover_keeps_only_stated_accessions_when_the_query_asks_for_resistance(paths) -> None:
    state = SessionState(session_id="s1")
    result = _skill(FakeOpenAlex([WorkSearchResult(total=2, works=ABSTRACTS)])).run(
        state, paths, action="discover", query="common bean anthracnose resistance", genus="Phaseolus", export=True)

    trait = result["trait_evidence"]
    assert trait["only_trait_evidence"] is True and trait["only_trait_evidence_from"] == "query"
    assert trait["pairs_by_evidence"] == {STATED: 1, STATED_SUSCEPTIBLE: 1, MENTIONED: 2}
    assert trait["codes_dropped"] == 2 and trait["papers_dropped"] == 3
    assert [item["code"] for item in result["accessions"]] == ["G2333"]
    assert result["accessions"][0]["papers"][0]["evidence_sentence"].startswith("G 2333 was resistant")
    assert state.extras[LITERATURE_ACCESSIONS_KEY]["accession_numbers"] == ["G2333"]
    assert "evidence_sentence" in result["message"]
    assert set(pd.read_csv(result["output_files"][0])["evidence"]) == {STATED}


def test_discover_without_filter_labels_every_mention(paths) -> None:
    result = _skill(FakeOpenAlex([WorkSearchResult(total=2, works=ABSTRACTS)])).run(
        SessionState(session_id="s1"), paths, action="discover", query="common bean anthracnose resistance",
        genus="Phaseolus", only_trait_evidence=False)

    by_code = {item["code"]: item for item in result["accessions"]}
    assert set(by_code) == {"G2333", "G122", "G19833"}
    assert by_code["G2333"]["papers_stating_trait"] == 1
    assert by_code["G122"]["papers"][0]["evidence"] == STATED_SUSCEPTIBLE
    assert "only_trait_evidence=true" in result["message"]


def test_discover_says_when_no_paper_states_the_trait(paths) -> None:
    result = _skill(FakeOpenAlex([WorkSearchResult(total=1, works=[ABSTRACTS[1]])])).run(
        SessionState(session_id="s1"), paths, action="discover", query="bean anthracnose resistance", genus="Phaseolus")

    assert result["status"] == "ok" and result["accessions"] == [] and result["codes_found"] == 0
    assert "NO paper states" in result["message"] and "only_trait_evidence=false" in result["message"]


def test_accessions_annotates_with_evidence_and_filters_on_request(paths) -> None:
    state = SessionState(session_id="s1")
    state.set_original_list(pd.DataFrame({"ACCENUMB": ["G2333", "G122", "G19833"], "GENUS": ["Phaseolus"] * 3}),
                            SourceMode.GENESYS)
    client = FakeOpenAlex([WorkSearchResult(total=2, works=ABSTRACTS)])

    result = _skill(client).run(state, paths, action="accessions", query="anthracnose", only_trait_evidence=True)

    assert result["accessions_reported"] == 1 and result["reported"][0]["accession"] == "G2333"
    assert result["trait_evidence"]["accessions_dropped"] == 2
    frame = state.candidate_list.set_index("ACCENUMB")
    assert frame.at["G2333", "cluster_research"] == 1 and frame.at["G122", "cluster_research"] == 0
    assert f"[{STATED}]" in frame.at["G2333", "criteria_research"]
    assert frame.at["G122", "criteria_research"] == "no paper states it tolerant/resistant"


def test_accessions_default_reports_every_mention_with_labels(paths) -> None:
    state = SessionState(session_id="s1")
    state.set_original_list(pd.DataFrame({"ACCENUMB": ["G2333", "G122"], "GENUS": ["Phaseolus"] * 2}),
                            SourceMode.GENESYS)

    result = _skill(FakeOpenAlex([WorkSearchResult(total=2, works=ABSTRACTS)])).run(
        state, paths, action="accessions", export=True)

    assert result["trait_evidence"]["only_trait_evidence"] is False
    assert [item["accession"] for item in result["reported"]] == ["G2333", "G122"]  # stated first
    rows = pd.read_csv(result["output_files"][0])
    assert set(rows["evidence"]) == {STATED, STATED_SUSCEPTIBLE, MENTIONED}
    assert state.candidate_list.set_index("ACCENUMB").at["G122", "cluster_research"] == 1
