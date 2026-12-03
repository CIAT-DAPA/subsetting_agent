"""Tests for accession discovery in papers (codes, full texts, Genesys validation, skill)."""

from typing import Any

import httpx
import pandas as pd
import pytest

from core.session import SessionManager
from core.state import LITERATURE_ACCESSIONS_KEY, SessionState, SourceMode
from sdks.genesys import GenesysConnectionError
from sdks.openalex import (
    OpenAlexAuthError,
    OpenAlexClient,
    OpenAlexError,
    OpenAlexRequestError,
    PdfDownloader,
    Work,
    WorkSearchResult,
    grobid_to_text,
    pdf_to_text,
    strip_references,
)
from skills.literature_search.accession_codes import BREEDING_LINE, DOI_KIND, find_codes, normalise_key
from skills.literature_search.discover import (
    SOURCE_GROBID,
    SOURCE_OPENALEX_PDF,
    SOURCE_PUBLISHER_PDF,
    collect_codes,
    ranked_codes,
    read_fulltexts,
    validate_in_genesys,
)
from skills.export_list.skill import ExportListSkill
from skills.literature_search.crops import infer_genus
from skills.literature_search.skill import LiteratureSearchSkill

TEI = b"""<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <fileDesc><titleStmt><title>Header title PI 999999</title></titleStmt></fileDesc>
    <profileDesc><abstract><p>Accession G 2333 is resistant.</p></abstract></profileDesc>
  </teiHeader>
  <text>
    <body>
      <div><head>Materials</head><p>We used PI 207262 and BAT 93 as parents.</p></div>
      <figure type="table"><table><row><cell>IRGC 117268</cell><cell>tolerant</cell></row></table></figure>
    </body>
    <back><div><listBibl><biblStruct><title>Study of G 19833</title></biblStruct></listBibl></div></back>
  </text>
</TEI>"""


def make_pdf(text: str) -> bytes:
    """A minimal one-page PDF whose text layer is ``text``."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


def work(number: int, abstract: str = "", **kwargs: Any) -> Work:
    """A work with an id derived from ``number``."""
    return Work(id=f"https://openalex.org/W{number}", title=f"Paper {number}", year=2020,
                doi=f"https://doi.org/10.1/{number}", abstract=abstract, **kwargs)


# ----------------------------------------------------------------- codes
def test_find_codes_recognises_genebanks_and_ignores_decoys() -> None:
    """Every genebank family is found in its usual spellings; look-alikes are not."""
    text = (
        "Lines G 2333, G-19833 and G4595A; PI 207262, PI 527538; Ames 12345; W6 10164; IRGC117268; "
        "TVu 1234; ICC 4958; IG 12345; CIP 703671; MCOL 1505; CIAT 26110; SER 125, BAT-93. "
        "Not codes: G12, GA 2333, 2G1234, PIN 12345, Figure G, PI 12, CIP 12345."
    )
    found = {mention.code: mention for mention in find_codes(text)}

    assert set(found) == {
        "G2333", "G19833", "G4595A", "PI 207262", "PI 527538", "Ames 12345", "W6 10164", "IRGC 117268",
        "TVu-1234", "ICC 4958", "IG 12345", "CIP 703671", "MCOL 1505", "CIAT 26110", "SER 125", "BAT 93",
    }
    assert found["BAT 93"].kind == BREEDING_LINE and found["G2333"].kind == "genebank"
    assert found["G2333"].lookup_variants == ["G2333", "G 2333", "G-2333"]
    assert found["PI 207262"].lookup_variants == ["PI 207262", "PI207262", "PI-207262"]
    assert found["W6 10164"].lookup_variants[1] == "W610164"
    assert normalise_key("pi 207-262") == "PI207262"


def test_entry_labels_are_not_codes() -> None:
    """A paper numbering its entries G1, G2... keeps only the long CIAT numbers."""
    trial = "Genotypes G80, G13, G19, G6 and G100 yielded more; G103 was poor; the check was G 2333."
    assert [mention.code for mention in find_codes(trial)] == ["G2333"]

    single = "Cornell 605 and G122 had partial resistance."
    assert [mention.code for mention in find_codes(single)] == ["G122"]


def test_snippet_shows_context() -> None:
    """Snippets keep whole words around the code."""
    text = "word " * 60 + "the resistant accession G 2333 from Mexico " + "tail " * 60
    snippet = find_codes(text)[0].snippet

    assert snippet.startswith("...") and snippet.endswith("...")
    assert "accession G 2333 from Mexico" in snippet


# ------------------------------------------------------------- full text
def test_grobid_text_keeps_abstract_body_and_tables_but_not_references() -> None:
    """Header metadata and bibliography are dropped."""
    text = grobid_to_text(TEI)

    assert "G 2333" in text and "PI 207262" in text and "IRGC 117268" in text
    assert "G 19833" not in text and "PI 999999" not in text
    assert grobid_to_text(b"<not xml") == ""


def test_pdf_text_and_reference_stripping() -> None:
    """PDF text is extracted; a late references section is cut, an early one is not."""
    assert "G 2333" in pdf_to_text(make_pdf("Accession G 2333 was resistant"))
    assert pdf_to_text(b"%PDF-1.4 broken") == ""

    body = "Methods with PI 207262.\n" * 20
    assert strip_references(body + "\nReferences\nSmith G 19833\n") == body.rstrip("\n")
    early = "Intro\nReferences\nare discussed later.\n" + body
    assert strip_references(early) == early


def test_pdf_downloader_accepts_only_real_pdfs() -> None:
    """HTML landing pages, errors and oversized files give None; no auth header is sent."""
    pdf = make_pdf("x")
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/ok.pdf":
            return httpx.Response(200, content=pdf)
        if request.url.path == "/landing":
            return httpx.Response(200, content=b"<!doctype html>")
        return httpx.Response(403)

    with PdfDownloader(transport=httpx.MockTransport(handler), mailto="me@test.org") as downloader:
        assert downloader.download("https://pub.test/ok.pdf") == pdf
        assert downloader.download("https://pub.test/landing") is None
        assert downloader.download("https://pub.test/blocked") is None

    assert all("Authorization" not in request.headers for request in seen)
    assert "mailto:me@test.org" in seen[0].headers["User-Agent"]


# ---------------------------------------------------------- SDK content
def test_get_content_tracks_budget_and_maps_404() -> None:
    """Content URLs use the short id; 404 gives None; the budget header is kept."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("W1.grobid-xml"):
            return httpx.Response(200, content=TEI, headers={"X-RateLimit-Remaining-USD": "0.42"})
        return httpx.Response(404, json={"error": "not found"})

    client = OpenAlexClient("https://api.test/works", content_url="https://content.test/works",
                            api_key="k", transport=httpx.MockTransport(handler))

    assert client.get_content(work(1)) == TEI
    assert client.remaining_budget_usd == 0.42
    assert client.get_content("https://openalex.org/W2", "pdf") is None
    assert str(requests[0].url) == "https://content.test/works/W1.grobid-xml"
    assert requests[0].headers["Authorization"] == "Bearer k"

    with pytest.raises(OpenAlexError):
        client.get_content(work(1), "txt")
    with pytest.raises(OpenAlexError, match="API key"):
        OpenAlexClient(transport=httpx.MockTransport(handler)).get_content(work(1))


def test_work_parses_fulltext_availability() -> None:
    """has_content and best_oa_location become full-text flags."""
    parsed = Work.from_api({
        "id": "https://openalex.org/W7",
        "has_content": {"grobid_xml": True, "pdf": False},
        "best_oa_location": {"pdf_url": "https://pub.test/7.pdf"},
    })

    assert parsed.has_fulltext and not parsed.has_pdf and parsed.pdf_url == "https://pub.test/7.pdf"
    assert parsed.short_id == "W7" and parsed.can_read_fulltext
    assert not work(8).can_read_fulltext


# -------------------------------------------------------------- engine
class FakeOpenAlex:
    """OpenAlex stand-in: searches replay results; content per (work id, format)."""

    def __init__(self, results: list[WorkSearchResult], content: dict[tuple[str, str], Any] | None = None,
                 budget: float | None = 0.9) -> None:
        self.results = results
        self.content = content or {}
        self.remaining_budget_usd = budget
        self.searches: list[tuple[str, dict[str, Any]]] = []
        self.downloads: list[tuple[str, str]] = []

    def search_works(self, query: str, **options: Any) -> WorkSearchResult:
        self.searches.append((query, options))
        return self.results[min(len(self.searches), len(self.results)) - 1]

    def get_content(self, item: Work, fmt: str = "grobid-xml") -> bytes | None:
        self.downloads.append((item.short_id, fmt))
        outcome = self.content.get((item.short_id, fmt))
        if isinstance(outcome, Exception):
            raise outcome
        if self.remaining_budget_usd is not None:
            self.remaining_budget_usd -= 0.01
        return outcome


class FakeDownloader:
    """Publisher PDF stand-in."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.urls: list[str] = []

    def download(self, url: str) -> bytes | None:
        self.urls.append(url)
        return self.files.get(url)


class Record:
    """Genesys record stand-in exposing flatten()."""

    def __init__(self, **fields: Any) -> None:
        self.fields = fields

    def flatten(self) -> dict[str, Any]:
        return self.fields


class FakeGenesys:
    """Genesys stand-in that answers exact-number filters from a catalogue."""

    def __init__(self, catalogue: list[dict[str, Any]], error: Exception | None = None) -> None:
        self.catalogue = catalogue
        self.error = error
        self.filters: list[Any] = []

    def iter_accessions(self, accession_filter: Any, max_records: int | None = None):
        if self.error:
            raise self.error
        self.filters.append(accession_filter)
        numbers = set(accession_filter.accession_numbers or [])
        dois = set(accession_filter.doi or [])
        genus = accession_filter.taxonomy.genus if accession_filter.taxonomy else None
        for fields in self.catalogue:
            if dois and fields.get("DOI") in dois:
                yield Record(**fields)
            elif fields["ACCENUMB"] in numbers and (genus is None or fields["GENUS"] in genus):
                yield Record(**fields)


CATALOGUE = [
    {"ACCENUMB": "G2333", "INSTCODE": "COL003", "DOI": "10.18730/K0ZA~", "ACCENAME": "COLORADO",
     "GENUS": "Phaseolus", "TAXONNAME": "Phaseolus vulgaris", "ORIGCTYNAME": "Mexico"},
    {"ACCENUMB": "PI 207262", "INSTCODE": "USA022", "ACCENAME": "Tlalnepantla 64",
     "GENUS": "Phaseolus", "TAXONNAME": "Phaseolus vulgaris"},
    {"ACCENUMB": "IRGC 117268", "INSTCODE": "PHL001", "GENUS": "Oryza", "TAXONNAME": "Oryza sativa"},
]


def test_read_fulltexts_falls_back_and_respects_limits() -> None:
    """Sources are tried in order; works without full text are skipped; max_papers holds."""
    works = [
        work(1, has_fulltext=True),
        work(2),                                                 # nothing to read: skipped
        work(3, has_fulltext=True, has_pdf=True),                # GROBID 404 -> OpenAlex PDF
        work(4, pdf_url="https://pub.test/4.pdf"),               # publisher PDF
        work(5, has_fulltext=True),                              # beyond max_papers
    ]
    client = FakeOpenAlex([], content={
        ("W1", "grobid-xml"): TEI,
        ("W3", "grobid-xml"): None,
        ("W3", "pdf"): make_pdf("Line PI 527538"),
    })
    downloader = FakeDownloader({"https://pub.test/4.pdf": make_pdf("Line TVu 1234")})

    report = read_fulltexts(works, client, downloader, max_papers=3)

    assert [(item.short_id, source) for item, _, source in report.texts] == [
        ("W1", SOURCE_GROBID), ("W3", SOURCE_OPENALEX_PDF), ("W4", SOURCE_PUBLISHER_PDF),
    ]
    assert report.attempted == 3 and report.failed == []
    assert ("W5", "grobid-xml") not in client.downloads


def test_read_fulltexts_stops_on_low_budget_and_reraises_auth() -> None:
    """A spent budget stops reading; a rejected key is not swallowed; other errors count as failures."""
    low = FakeOpenAlex([], content={("W1", "grobid-xml"): TEI}, budget=0.01)
    assert read_fulltexts([work(1, has_fulltext=True)], low, None, 5).stopped_for_budget

    failing = FakeOpenAlex([], content={("W1", "grobid-xml"): OpenAlexRequestError("x", 500)})
    report = read_fulltexts([work(1, has_fulltext=True)], failing, None, 5)
    assert report.failed == ["Paper 1"] and report.texts == []

    rejected = FakeOpenAlex([], content={("W1", "grobid-xml"): OpenAlexAuthError("bad key")})
    with pytest.raises(OpenAlexAuthError):
        read_fulltexts([work(1, has_fulltext=True)], rejected, None, 5)


def test_collect_validate_and_rank() -> None:
    """Mentions merge across spellings and sources; Genesys matches respect the genus."""
    works = [work(1, "Resistant G 2333 and PI 207262."), work(2, "Check G2333 and line SER 125.")]
    evidence = collect_codes(works, [(works[1], "In the field, G-2333 and IRGC 117268.", SOURCE_GROBID)])

    assert set(evidence) == {"G2333", "PI207262", "SER125", "IRGC117268"}
    assert len(evidence["G2333"].papers) == 2
    assert evidence["G2333"].papers[works[1].id].found_in == {"abstract", "full text"}

    genesys = FakeGenesys(CATALOGUE)
    assert validate_in_genesys(evidence, genesys, "phaseolus") == 2

    sent = genesys.filters[0]
    assert {"G2333", "G 2333", "PI 207262", "PI207262"} <= set(sent.accession_numbers)
    assert sent.taxonomy.genus == ["Phaseolus"]
    assert not evidence["IRGC117268"].in_genesys  # a rice code is not a bean accession

    ranked = [item.mention.code for item in ranked_codes(evidence)]
    assert ranked == ["G2333", "PI 207262", "IRGC 117268", "SER 125"]
    summary = evidence["G2333"].summary()
    assert summary["genesys"][0]["name"] == "COLORADO" and summary["papers_count"] == 2


# --------------------------------------------------------------- skill
@pytest.fixture
def paths(tmp_path):
    return SessionManager(tmp_path / "tmp").get_paths("s1")


def _skill(openalex: FakeOpenAlex, genesys: FakeGenesys | None = None, downloader: FakeDownloader | None = None):
    return LiteratureSearchSkill(
        client_factory=lambda: openalex,
        genesys_factory=lambda: genesys or FakeGenesys(CATALOGUE),
        downloader_factory=lambda: downloader or FakeDownloader({}),
    )


def test_discover_abstracts_only(paths) -> None:
    """Abstract scan, Genesys validation, ready-made load arguments and CSV export."""
    works = [work(1, "Source of resistance G 2333 crossed with PI 207262."), work(2, "Lines BAT 93 and G 99999.")]
    openalex = FakeOpenAlex([WorkSearchResult(total=40, works=works)])

    state = SessionState(session_id="s1")
    result = _skill(openalex).run(state, paths, action="discover",
                                  query="bean anthracnose", genus="Phaseolus", export=True)

    assert result["status"] == "ok" and result["action"] == "discover"
    query, options = openalex.searches[0]
    assert options["limit"] == 200 and options["sort"] == "relevance" and options["open_access_only"] is False
    assert openalex.downloads == []
    assert result["accessions_in_genesys"] == 2 and result["codes_not_in_genesys"] == 1
    assert result["breeding_lines"] == ["BAT 93"]
    assert [item["code"] for item in result["accessions"]] == ["G2333", "PI 207262"]
    assert [item["code"] for item in result["unconfirmed_codes"]] == ["G99999"]
    assert result["unconfirmed_codes"][0]["paper"]["snippet"]
    assert result["load_with_list_accessions"] == {
        "source": "genesys", "from_literature": True, "accession_numbers_count": 2,
    }
    assert result["download_full_list_with"] == {"tool": "export_list", "which": "literature", "codes": 4}
    # Kept in the session for the next turn (tool results are not part of the chat memory).
    kept = state.extras[LITERATURE_ACCESSIONS_KEY]
    assert kept["accession_numbers"] == ["G2333", "PI 207262"] and kept["genus"] == ["Phaseolus"]
    # The full list keeps every code, in Genesys or not, breeding lines included.
    assert {row["code"]: row["in_genesys"] for row in kept["rows"]} == {
        "G2333": True, "PI 207262": True, "BAT 93": False, "G99999": False,
    }
    context = state.summary_context()
    assert "4 accession codes (2 in Genesys)" in context and "from_literature=true" in context

    # The full list is downloadable in a later turn, without a loaded list.
    exported = ExportListSkill().run(state, paths, which="literature")
    assert exported["status"] == "ok" and exported["rows"] == 4 and exported["in_genesys"] == 2
    full = pd.read_csv(exported["output_files"][0])
    assert set(full["code"]) == {"G2333", "PI 207262", "BAT 93", "G99999"}
    assert {"paper_links", "first_snippet", "genesys_name"} <= set(full.columns)
    assert "deep=true" in result["message"]
    frame = pd.read_csv(result["output_files"][0])
    assert set(frame["code"]) == {"G2333", "PI 207262", "BAT 93", "G99999"}
    assert "snippet" in frame.columns


def test_discover_deep_reads_open_access_fulltexts(paths) -> None:
    """deep=true restricts the search to open access and adds full-text codes."""
    works = [work(1, "No codes here.", has_fulltext=True), work(2, "Nothing.")]
    openalex = FakeOpenAlex([WorkSearchResult(total=2, works=works)], content={("W1", "grobid-xml"): TEI})

    result = _skill(openalex).run(SessionState(session_id="s1"), paths, action="discover",
                                  query="bean anthracnose", genus="Phaseolus", deep=True, max_papers=50)

    assert openalex.searches[0][1]["open_access_only"] is True
    assert result["fulltexts_read"] == 1 and result["fulltext_sources"] == {SOURCE_GROBID: 1}
    codes = {item["code"]: item for item in result["accessions"]}
    assert codes["G2333"]["papers"][0]["found_in"] == "full text"
    assert "G19833" not in codes  # bibliography skipped
    assert result["openalex_budget_remaining_usd"] == pytest.approx(0.89)


def test_discover_uses_list_genus_and_reports_validation_problems(paths) -> None:
    """Genus comes from the list; no genus or a Genesys outage produce notes, not errors."""
    state = SessionState(session_id="s1")
    state.set_original_list(pd.DataFrame({"GENUS": ["Phaseolus"] * 2, "SPECIES": ["vulgaris"] * 2}), SourceMode.LOCAL)
    found = [WorkSearchResult(total=1, works=[work(1, "G 2333 resisted.")])]

    with_list = _skill(FakeOpenAlex(found)).run(state, paths, action="discover", query="anthracnose")
    assert with_list["genus_used_for_validation"] == "Phaseolus" and with_list["accessions_in_genesys"] == 1
    assert with_list["query_used"] == "Phaseolus vulgaris anthracnose"

    no_genus = _skill(FakeOpenAlex(found)).run(SessionState(session_id="s2"), paths, action="discover", query="anthracnose")
    assert "No genus was given" in no_genus["validation_note"]

    outage = _skill(FakeOpenAlex(found), FakeGenesys([], error=GenesysConnectionError("down"))).run(
        state, paths, action="discover", query="anthracnose")
    assert outage["status"] == "ok" and "could not be checked" in outage["validation_note"]
    assert outage["accessions"] == [] and outage["unconfirmed_codes"][0]["code"] == "G2333"
    assert "load_with_list_accessions" not in outage and "NO accession was confirmed" in outage["message"]
    # Nothing in Genesys: nothing to load, but the full list is still kept for download.
    kept = state.extras[LITERATURE_ACCESSIONS_KEY]
    assert kept["accession_numbers"] == [] and kept["rows"]
    assert "export_list which='literature'" in state.summary_context()
    assert "from_literature" not in state.summary_context()


def test_discover_without_codes_and_unknown_action(paths) -> None:
    """No codes -> guidance; unknown actions are rejected."""
    skill = _skill(FakeOpenAlex([WorkSearchResult(total=3, works=[work(1, "Plain abstract.")])]))
    state = SessionState(session_id="s1")

    result = skill.run(state, paths, action="discover", query="bean drought", genus="Phaseolus")
    assert result["codes_found"] == 0 and "deep=true" in result["message"]

    assert skill.run(state, paths, action="summarise", query="x")["status"] == "error"


def test_codes_are_scoped_to_the_genus() -> None:
    """G-numbers are CIAT bean accessions, not barley genotypes; generic USDA codes stay."""
    text = "The barley genotypes G123, G214 and G255 and the landrace PI 614886 and CIho 4196 were tested."

    assert {mention.key for mention in find_codes(text)} >= {"G123", "G214", "PI614886"}
    barley = {mention.code for mention in find_codes(text, "Hordeum")}
    assert barley == {"PI 614886", "CIho 4196"}
    assert {mention.code for mention in find_codes("Line BAT 93 and G 2333.", "phaseolus vulgaris")} == {"BAT 93", "G2333"}


def test_infer_genus_from_query() -> None:
    """Scientific names win; common names map to one genus; several crops give none."""
    assert infer_genus("Hordeum vulgare drought tolerance") == "Hordeum"
    assert infer_genus("barley accessions drought") == "Hordeum"
    assert infer_genus("sweet potato weevil resistance") == "Ipomoea"
    assert infer_genus("common bean anthracnose") == "Phaseolus"
    assert infer_genus("drought tolerance in wheat and barley") is None
    assert infer_genus("heat stress germplasm") is None


def test_discover_infers_genus_and_ignores_genotype_labels(paths) -> None:
    """A barley paper labelling genotypes G123... yields no bean accessions even without genus."""
    works = [work(1, "Genotypes G123, G126, G144 and G214 were tolerant; PI 614886 was susceptible.")]
    genesys = FakeGenesys([{"ACCENUMB": n, "GENUS": "Phaseolus"} for n in ("G123", "G214")])

    result = _skill(FakeOpenAlex([WorkSearchResult(total=1, works=works)]), genesys).run(
        SessionState(session_id="b1"), paths, action="discover", query="barley accessions drought")

    assert result["genus_used_for_validation"] == "Hordeum" and result["genus_from"] == "query"
    assert result["codes_found"] == 1 and result["accessions"] == []
    assert [item["code"] for item in result["unconfirmed_codes"]] == ["PI 614886"]
    assert "NO accession was confirmed" in result["message"]


def test_accession_dois_are_found_for_any_crop() -> None:
    """10.18730/ DOIs are detected with or without check symbol, also inside links."""
    text = ("Seeds of G 2333 (https://doi.org/10.18730/K0ZA~) and doi:10.18730/5anef were used; "
            "see 10.18730/1EQ8Y* and 10.187301/XXXX.")
    dois = [mention for mention in find_codes(text, "Hordeum") if mention.kind == DOI_KIND]

    assert [mention.code for mention in dois] == ["10.18730/K0ZA~", "10.18730/5ANEF", "10.18730/1EQ8Y*"]
    assert dois[0].key == "DOI:10.18730/K0ZA" and dois[0].key != normalise_key("G2333")
    assert dois[1].lookup_variants == ["10.18730/5ANEF"] + [f"10.18730/5ANEF{symbol}" for symbol in "*~$="]
    assert "G 2333" in dois[0].snippet


def test_dois_are_resolved_in_genesys_and_merged_with_numbers() -> None:
    """A DOI resolves to its accession; the same accession named by number becomes one entry."""
    works = [work(1, "Landrace G 2333 was resistant."), work(2, "Material: 10.18730/K0ZA~ and 10.18730/ZZZZ9.")]
    evidence = collect_codes(works, genus="Phaseolus")
    assert {"G2333", "DOI:10.18730/K0ZA", "DOI:10.18730/ZZZZ9"} <= set(evidence)

    genesys = FakeGenesys(CATALOGUE)
    validate_in_genesys(evidence, genesys, "Phaseolus")

    assert "DOI:10.18730/K0ZA" not in evidence
    assert set(evidence["G2333"].papers) == {works[0].id, works[1].id}
    assert evidence["G2333"].in_genesys and not evidence["DOI:10.18730/ZZZZ9"].in_genesys
    # DOIs are looked up without a genus filter.
    doi_filters = [item for item in genesys.filters if item.doi]
    assert doi_filters and not (doi_filters[0].taxonomy and doi_filters[0].taxonomy.genus)
