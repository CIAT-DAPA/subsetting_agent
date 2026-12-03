"""Skill that searches published papers in OpenAlex, and the accessions they name.

Three actions:

* ``topic`` (default): papers related to the request (crop, trait, stress,
  region...), with titles, authors, journals and DOI links.
* ``discover``: accessions named in the papers about a descriptive request.
  Abstracts of the most relevant papers are scanned for genebank codes
  (``G 2333``, ``PI 207262``...); with ``deep=true`` the most relevant
  open-access papers are also read in full. Codes are validated in Genesys so
  the user can load the real accessions as the Candidate list.
* ``accessions``: the papers that mention given accessions (the Candidate
  list, or numbers given by the user). The Candidate list is annotated:
  ``cluster_research`` 1/0 (reported / not found), ``criteria_research`` (the
  papers) and ``research_papers`` (count); optionally only the reported
  accessions are kept.

When a list is loaded and the query does not name its taxon, the dominant
genus/species of the Candidate list is added to the search. ``topic`` and
``discover`` never change the Candidate list.
"""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from core.config import get_settings
from core.logger import get_logger
from core.session import SessionPaths
from core.state import LITERATURE_ACCESSIONS_KEY, SessionState
from skills.literature_search.crops import infer_genus
from sdks.genesys import GenesysClient, GenesysError
from sdks.openalex import (
    SORT_OPTIONS,
    OpenAlexAuthError,
    OpenAlexClient,
    OpenAlexConnectionError,
    OpenAlexError,
    PdfDownloader,
    WorkSearchResult,
)
from skills.arguments import as_bool, as_int, as_list
from skills.base import Skill
from skills.literature_search.accession_codes import BREEDING_LINE
from skills.literature_search.discover import (
    CodeEvidence,
    FullTextReport,
    by_evidence,
    collect_codes,
    evidence_counts,
    keep_stated,
    ranked_codes,
    read_fulltexts,
    validate_in_genesys,
)
from skills.literature_search.reported import (
    FOUND_IN_DOI_INDEX,
    FOUND_IN_INDEX,
    LiteratureReport,
    find_reported,
    parse_target,
)

from skills.literature_search.trait_evidence import STATED, TraitTerms, asks_for_trait, trait_terms

logger = get_logger(__name__)

# Key of the tool result that the agent scans to attach files to the answer.
OUTPUT_FILES_KEY = "output_files"
ACTIONS: tuple[str, ...] = ("topic", "discover", "accessions")
# accessions: numbers searched at most (25 per request), and searched one by one
# in the full-text index with deep=true.
MAX_ACCESSIONS = 1000
DEFAULT_INDEX_CHECKS, MAX_INDEX_CHECKS = 30, 100
# Annotation columns written by the accessions action.
CRITERIA_COLUMN, CLUSTER_COLUMN, PAPERS_COLUMN = "criteria_research", "cluster_research", "research_papers"
REPORTED_COLUMNS: tuple[str, ...] = (
    "accession", "genus", "papers_count", "paper_title", "paper_year", "paper_venue", "paper_link",
    "found_in", "snippet", "evidence", "evidence_sentence",
)
# Papers returned to the model by default and at most (each search is billed once).
DEFAULT_LIMIT, MAX_LIMIT = 10, 25
# Papers whose abstracts are scanned in discover mode (one search request).
DISCOVER_SCAN = 200
# Full texts read in deep mode by default and at most (about $0.01 each).
DEFAULT_DEEP_PAPERS, MAX_DEEP_PAPERS = 10, 20
# Accessions listed in the tool result (the CSV keeps all of them).
MAX_ACCESSIONS_SHOWN = 30
# Abstract characters sent to the model per paper (the CSV keeps the full text).
ABSTRACT_CHARS = 300
# Share of the list a taxon must cover to be used as search context.
DOMINANT_SHARE = 0.5
# Columns of the exported CSVs.
EXPORT_COLUMNS: tuple[str, ...] = (
    "title", "year", "authors", "venue", "type", "cited_by_count", "doi", "openalex_id",
    "open_access", "open_access_url", "abstract",
)
DISCOVER_COLUMNS: tuple[str, ...] = (
    "code", "holder", "kind", "in_genesys", "genesys_accession", "genesys_institute", "genesys_doi",
    "genesys_name", "genesys_taxon", "papers_count", "paper_title", "paper_year", "paper_link", "found_in", "snippet",
    "evidence", "evidence_sentence",
)

OpenAlexFactory = Callable[[], OpenAlexClient]
GenesysFactory = Callable[[], GenesysClient]
DownloaderFactory = Callable[[], PdfDownloader]


def _default_client_factory() -> OpenAlexClient:
    """Build an OpenAlex client from the application settings."""
    return OpenAlexClient.from_settings(get_settings())


def _default_genesys_factory() -> GenesysClient:
    """Build a Genesys client from the application settings."""
    return GenesysClient.from_settings(get_settings())


def _default_downloader_factory() -> PdfDownloader:
    """Build the publisher PDF downloader (no OpenAlex key attached)."""
    settings = get_settings()
    return PdfDownloader(timeout=settings.openalex_timeout, mailto=settings.openalex_mailto)


# Publication types searched: OpenAlex also indexes the accession DOI records of
# the ITPGRFA registry and ENA datasets, which name accessions but are not papers.
PAPER_TYPES = "article|review|preprint|book-chapter|book|dissertation|letter"
PAPER_FILTER = {"type": PAPER_TYPES}

# Accession number columns recognised in a Candidate list (MCPD first).
NUMBER_COLUMNS: tuple[str, ...] = (
    "accenumb", "accession_number", "accession number", "accessionnumber", "accession", "accesion", "accesión",
)


def _column(frame: pd.DataFrame, *names: str) -> str | None:
    """Return the first column of ``frame`` whose name matches one of ``names`` (case-insensitive)."""
    lookup = {str(column).strip().lower(): column for column in frame.columns}

    for name in names:
        if name in lookup:
            return lookup[name]

    return None


def dominant_taxon(frame: pd.DataFrame | None) -> str | None:
    """Scientific name shared by most accessions of a list.

    Args:
        frame: Candidate list (MCPD ``GENUS``/``SPECIES`` or plain names).

    Returns:
        ``"Genus species"``, ``"Genus"`` when the species is mixed, or ``None``
        when no genus covers at least half of the list.
    """
    if frame is None or frame.empty:
        return None

    genus_column = _column(frame, "genus", "genero")

    # Without a genus column the list says nothing about the taxon.
    if genus_column is None:
        return None

    genera = frame[genus_column].dropna().astype(str).str.strip()
    genera = genera[genera != ""]

    if genera.empty:
        return None

    counts = genera.str.capitalize().value_counts()

    # A mixed list (no dominant genus) gives no useful context.
    if counts.iloc[0] / len(frame) < DOMINANT_SHARE:
        return None

    genus = str(counts.index[0])
    species_column = _column(frame, "species", "especie", "specificepithet")

    if species_column is None:
        return genus

    in_genus = frame[genera.reindex(frame.index).str.capitalize() == genus]
    species = in_genus[species_column].dropna().astype(str).str.strip().str.lower()
    species = species[(species != "") & ~species.isin(["sp", "sp.", "spp", "spp."])]

    # The species is added only when it dominates too.
    if not species.empty:
        top = species.value_counts()
        if top.iloc[0] / len(frame) >= DOMINANT_SHARE:
            return f"{genus} {top.index[0]}"

    return genus


def add_list_context(query: str, taxon: str | None) -> str:
    """Prefix the query with the taxon of the list unless the query already names it.

    Args:
        query: Keywords sent by the model.
        taxon: Result of :func:`dominant_taxon`.

    Returns:
        The query to send to OpenAlex.
    """
    if not taxon:
        return query

    genus = taxon.split()[0].lower()

    # Respect queries that already mention the genus.
    if genus in query.lower():
        return query

    return f"{taxon} {query}"


class LiteratureSearchSkill(Skill):
    """Search OpenAlex for published papers, or for the accessions they name."""

    name = "literature_search"
    description = (
        "Search published scientific papers in OpenAlex. action='topic' (default): papers related to "
        "the request (crop or species, traits, climate or soil stress, region, breeding topic) with "
        "titles, years, authors, journals and DOI links. action='discover': find the ACCESSIONS "
        "named in papers about a descriptive request (e.g. 'bean accessions reported as anthracnose "
        "resistant'); codes such as G 2333 or PI 207262 are extracted from abstracts (and, with "
        "deep=true, from the full text of the most relevant open-access papers) and validated in "
        "Genesys. action='accessions': find the PAPERS that mention the accessions of the loaded "
        "Candidate list (or given accession_numbers); fills cluster_research / criteria_research. "
        "Send the query as short ENGLISH keywords with scientific names and give genus for "
        "discover. Works with or without a loaded list; never cite papers this tool did not return."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(ACTIONS),
                "description": (
                    "topic (papers about the request), discover (accessions named in those papers) or "
                    "accessions (papers that mention the loaded list's accessions or accession_numbers)."
                ),
            },
            "query": {
                "type": "string",
                "description": (
                    "English keywords, e.g. 'common bean anthracnose resistance' or 'Zea mays aluminium "
                    "tolerance'. Required for topic/discover; optional for accessions (papers must also "
                    "contain these words, e.g. 'drought')."
                ),
            },
            "accession_numbers": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "accessions: numbers or accession DOIs to look for (e.g. ['G2333', 'PI 207262', "
                    "'10.18730/K0ZA~']). Omit to use the Candidate list (numbers and DOI column)."
                ),
            },
            "keep_only_reported": {
                "type": "boolean",
                "description": "accessions: also narrow the Candidate list to the accessions reported in papers (default false: annotate only).",
            },
            "only_trait_evidence": {
                "type": "boolean",
                "description": (
                    "discover / accessions: keep only papers whose sentence naming the accession states it "
                    "is tolerant or resistant to the trait of the query (e.g. 'G 2333 was resistant to "
                    "anthracnose'); mentions, checks and susceptible accessions are dropped. Default: true "
                    "for discover when the query asks for resistance/tolerance, false otherwise."
                ),
            },
            "genus": {
                "type": "string",
                "description": "discover: genus of the accessions (e.g. 'Phaseolus') used to validate the codes in Genesys. Inferred from the loaded list when omitted.",
            },
            "deep": {
                "type": "boolean",
                "description": (
                    "discover: also read the full text (PDF) of the most relevant open-access papers. "
                    "accessions: also search the OpenAlex full-text index, one request per accession not "
                    f"found in abstracts (up to {DEFAULT_INDEX_CHECKS}). Slower and billed."
                ),
            },
            "max_papers": {
                "type": "integer",
                "description": f"discover deep: full texts read (default {DEFAULT_DEEP_PAPERS}, max {MAX_DEEP_PAPERS}).",
            },
            "from_year": {"type": "integer", "description": "Earliest publication year (e.g. 2015) when the user asks for recent work."},
            "to_year": {"type": "integer", "description": "Latest publication year."},
            "open_access_only": {"type": "boolean", "description": "Only freely available papers (default false; always true with deep)."},
            "sort": {
                "type": "string",
                "enum": list(SORT_OPTIONS),
                "description": "topic: relevance (default), citations (most cited) or recent (newest first). discover always uses relevance.",
            },
            "limit": {"type": "integer", "description": f"topic: papers to return (default {DEFAULT_LIMIT}, max {MAX_LIMIT})."},
            "use_list_context": {
                "type": "boolean",
                "description": "Add the genus/species of the loaded list to the query (default true). Set false for general questions.",
            },
            "export": {"type": "boolean", "description": "Also attach a CSV with the papers (topic) or the accessions and their papers (discover)."},
        },
        "required": [],
    }

    def __init__(
        self,
        client_factory: OpenAlexFactory | None = None,
        genesys_factory: GenesysFactory | None = None,
        downloader_factory: DownloaderFactory | None = None,
    ) -> None:
        """Create the skill.

        Args:
            client_factory: Callable returning an ``OpenAlexClient`` (lazy default from settings).
            genesys_factory: Callable returning a ``GenesysClient`` for code validation.
            downloader_factory: Callable returning a ``PdfDownloader`` for publisher PDFs.
        """
        self._client_factory = client_factory or _default_client_factory
        self._genesys_factory = genesys_factory or _default_genesys_factory
        self._downloader_factory = downloader_factory or _default_downloader_factory
        self._client: OpenAlexClient | None = None
        self._genesys: GenesysClient | None = None
        self._downloader: PdfDownloader | None = None

    # ---------------------------------------------------------------- run
    def run(
        self,
        state: SessionState,
        paths: SessionPaths,
        query: str = "",
        action: str | None = None,
        genus: str | None = None,
        deep: Any = None,
        max_papers: Any = None,
        from_year: Any = None,
        to_year: Any = None,
        open_access_only: Any = None,
        sort: str | None = None,
        limit: Any = None,
        use_list_context: Any = None,
        export: Any = None,
        accession_numbers: Any = None,
        keep_only_reported: Any = None,
        only_trait_evidence: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Search papers (topic), the accessions they name (discover) or the papers naming accessions.

        Args:
            state: Session state (read only: the list gives the taxon context).
            paths: Session folders; the optional CSV goes to ``paths.outputs``.
            query: English keywords.
            action: ``topic`` (default) or ``discover``.
            genus: discover: genus used to validate codes in Genesys.
            deep: discover: also read the full text of open-access papers.
            max_papers: discover deep: full texts read at most.
            from_year: Earliest publication year.
            to_year: Latest publication year.
            open_access_only: Keep only open-access papers.
            sort: topic: ``relevance``, ``citations`` or ``recent``.
            limit: topic: papers to return (capped at ``MAX_LIMIT``).
            use_list_context: Add the taxon of the loaded list to the query.
            export: Write the results to a CSV attached to the answer.
            accession_numbers: accessions: numbers to look for (default: the Candidate list).
            keep_only_reported: accessions: narrow the Candidate list to the reported ones.
            only_trait_evidence: discover / accessions: keep only papers stating the
                accession is tolerant/resistant to the trait (``None``: automatic).
            **_: Extra arguments sent by the model are ignored.

        Returns:
            Tool result (``papers`` for topic, ``accessions`` for discover).
        """
        text = " ".join(str(query or "").split())
        mode = (action or "topic").strip().lower()

        if mode not in ACTIONS:
            return self.error(f"Unknown action '{action}'. Use 'topic', 'discover' or 'accessions'.")

        # Without keywords there is nothing to search for (accessions only needs the numbers).
        if not text and mode != "accessions":
            return self.error("Give the search keywords (in English), e.g. 'Phaseolus vulgaris drought tolerance'.")

        list_taxon = dominant_taxon(state.candidate_list) if as_bool(use_list_context) is not False else None
        years = {"from_year": as_int(from_year), "to_year": as_int(to_year)}

        try:
            if mode == "accessions":
                return self._accessions(
                    state, paths, text, list_taxon, years,
                    numbers=accession_numbers,
                    genus=(genus or "").strip() or None,
                    deep=bool(as_bool(deep)),
                    open_access_only=bool(as_bool(open_access_only)),
                    keep_only=bool(as_bool(keep_only_reported)),
                    only_trait=as_bool(only_trait_evidence),
                    export=bool(as_bool(export)),
                )

            if mode == "discover":
                return self._discover(
                    state, paths, text, list_taxon, years,
                    genus=(genus or "").strip() or None,
                    deep=bool(as_bool(deep)),
                    max_papers=as_int(max_papers),
                    open_access_only=bool(as_bool(open_access_only)),
                    only_trait=as_bool(only_trait_evidence),
                    export=bool(as_bool(export)),
                )

            return self._topic(
                state, paths, text, list_taxon, years,
                sort=sort, limit=as_int(limit),
                open_access_only=bool(as_bool(open_access_only)),
                export=bool(as_bool(export)),
            )
        except OpenAlexAuthError as exc:
            logger.warning("OpenAlex rejected the key: %s", exc)
            return self.error("The literature service rejected the configured API key (OPENALEX_API_KEY). Ask the administrator to check it.")
        except OpenAlexConnectionError as exc:
            return self.error(f"The literature service (OpenAlex) could not be reached: {exc}. Try again later.")
        except OpenAlexError as exc:
            return self.error(f"The literature search failed: {exc}")

    # -------------------------------------------------------------- topic
    def _topic(
        self,
        state: SessionState,
        paths: SessionPaths,
        text: str,
        list_taxon: str | None,
        years: dict[str, int | None],
        *,
        sort: str | None,
        limit: int | None,
        open_access_only: bool,
        export: bool,
    ) -> dict[str, Any]:
        """Papers related to the request."""
        order = (sort or "relevance").strip().lower()

        if order not in SORT_OPTIONS:
            order = "relevance"

        options = {
            "limit": min(max(limit or DEFAULT_LIMIT, 1), MAX_LIMIT),
            **years,
            "open_access_only": open_access_only,
            "sort": order,
            "scope": "title_and_abstract",
            "filters": PAPER_FILTER,
        }
        result, search_text = self._search(text, list_taxon, options)
        papers = [work.summary(ABSTRACT_CHARS) for work in result.works]
        description = f"Searched OpenAlex for '{search_text}': {result.total} matching works, {len(papers)} returned"
        payload: dict[str, Any] = {
            "action": "topic",
            "query_used": search_text,
            "list_taxon_added": list_taxon if search_text != text else None,
            "total_matches": result.total,
            "returned": len(papers),
            "papers": papers,
        }

        # The CSV keeps every field (full abstracts) for the user to read later.
        if papers and export:
            csv_path = self._write_csv(self._paper_rows(result), EXPORT_COLUMNS, paths, "literature")
            payload["file_name"] = csv_path.name
            payload[OUTPUT_FILES_KEY] = [str(csv_path)]
            description += f"; exported to '{csv_path.name}'"

        state.log_activity(self.name, description)

        if not papers:
            return self.ok(
                f"{description}. Suggest broader or different English keywords, a wider year range, "
                "or removing the open-access restriction.",
                **payload,
            )

        return self.ok(
            f"{description}. Present them as a short list (title, year, first authors, journal, link). "
            "Cite only these papers.",
            **payload,
        )

    # ----------------------------------------------------------- discover
    def _discover(
        self,
        state: SessionState,
        paths: SessionPaths,
        text: str,
        list_taxon: str | None,
        years: dict[str, int | None],
        *,
        genus: str | None,
        deep: bool,
        max_papers: int | None,
        open_access_only: bool,
        only_trait: bool | None,
        export: bool,
    ) -> dict[str, Any]:
        """Accessions named in the papers about the request."""
        # Deep reading only makes sense on papers that can be read: open access, by relevance.
        options = {
            "limit": DISCOVER_SCAN,
            **years,
            "open_access_only": deep or open_access_only,
            "sort": "relevance",
            "scope": "title_and_abstract",
            "filters": PAPER_FILTER,
        }
        result, search_text = self._search(text, list_taxon, options)
        # Genus: given by the model, else named in the query, else the loaded list's.
        genus_source = "argument" if genus else None
        if not genus and infer_genus(text):
            genus, genus_source = infer_genus(text), "query"
        if not genus and list_taxon:
            genus, genus_source = list_taxon.split()[0], "loaded list"
        genus = genus.split()[0].capitalize() if genus else None
        report = FullTextReport()

        if deep and result.works:
            report = read_fulltexts(
                result.works,
                self._get_client(),
                self._get_downloader(),
                min(max(max_papers or DEFAULT_DEEP_PAPERS, 1), MAX_DEEP_PAPERS),
            )

        traits = trait_terms(text)
        evidence = collect_codes(result.works, report.texts, genus, traits)
        validation_note = self._validate(evidence, genus)
        # Every sentence naming a code is labelled; with only_trait the others are dropped.
        only_from = "argument" if only_trait is not None else "query"
        only_trait = asks_for_trait(text) if only_trait is None else only_trait
        codes_before = len(evidence)
        trait_payload = self._trait_payload(traits, only_trait, only_from, evidence.values())
        if only_trait:
            trait_payload["papers_dropped"] = keep_stated(evidence)
            trait_payload["codes_dropped"] = codes_before - len(evidence)
        ranked = ranked_codes(evidence)

        in_genesys = [item for item in ranked if item.in_genesys]
        not_found = [item for item in ranked if not item.in_genesys and item.mention.kind != BREEDING_LINE]
        breeding = [item for item in ranked if not item.in_genesys and item.mention.kind == BREEDING_LINE]
        abstracts_with_codes = sum(1 for work in result.works if any(
            work.id in item.papers and "abstract" in item.papers[work.id].found_in for item in ranked
        ))

        description = (
            f"Discovered accessions in papers about '{search_text}': {len(result.works)} papers scanned "
            f"(of {result.total}), {len(report.texts)} read in full, {len(ranked)} codes found, "
            f"{len(in_genesys)} in Genesys"
        )
        payload: dict[str, Any] = {
            "action": "discover",
            "query_used": search_text,
            "list_taxon_added": list_taxon if search_text != text else None,
            "genus_used_for_validation": genus,
            "genus_from": genus_source,
            "total_matches": result.total,
            "papers_scanned": len(result.works),
            "abstracts_with_codes": abstracts_with_codes,
            "deep": deep,
            "fulltexts_read": len(report.texts),
            "fulltexts_failed": len(report.failed),
            "fulltext_sources": report.sources,
            "codes_found": len(ranked),
            "trait_evidence": trait_payload,
            "accessions_in_genesys": len(in_genesys),
            "codes_not_in_genesys": len(not_found),
            "breeding_lines": [item.mention.code for item in breeding][:MAX_ACCESSIONS_SHOWN],
            # Only codes confirmed in Genesys are presented as accessions.
            "accessions": [item.summary() for item in in_genesys[:MAX_ACCESSIONS_SHOWN]],
            "unconfirmed_codes": [self._unconfirmed(item) for item in not_found[:MAX_ACCESSIONS_SHOWN]],
        }

        if validation_note:
            payload["validation_note"] = validation_note

        if report.stopped_for_budget:
            payload["budget_note"] = "Full-text reading stopped early: the OpenAlex daily budget is almost spent."

        budget = self._get_client().remaining_budget_usd
        if budget is not None:
            payload["openalex_budget_remaining_usd"] = round(budget, 4)

        # Keep the discovery in the session (tool results do not survive to the next
        # turn): the full list for download, the Genesys numbers for loading.
        state.extras.pop(LITERATURE_ACCESSIONS_KEY, None)
        numbers = sorted({str(record["ACCENUMB"]) for item in in_genesys for record in item.genesys})
        if ranked:
            state.extras[LITERATURE_ACCESSIONS_KEY] = {
                "query": search_text,
                "accession_numbers": numbers,
                "genus": [genus.capitalize()] if genus else [],
                "rows": self._accession_rows(ranked),
            }
            payload["download_full_list_with"] = {"tool": "export_list", "which": "literature", "codes": len(ranked)}
        if numbers:
            payload["load_with_list_accessions"] = {
                "source": "genesys",
                "from_literature": True,
                "accession_numbers_count": len(numbers),
            }

        if ranked and export:
            csv_path = self._write_csv(self._discover_rows(ranked), DISCOVER_COLUMNS, paths, "literature_accessions")
            payload["file_name"] = csv_path.name
            payload[OUTPUT_FILES_KEY] = [str(csv_path)]
            description += f"; exported to '{csv_path.name}'"

        state.log_activity(self.name, description)

        if not ranked and only_trait and codes_before:
            return self.ok(
                f"{description}. {codes_before} codes were named in these papers, but NO paper states that "
                "one of them is tolerant/resistant to the trait (only mentions, checks or susceptible ones). "
                "Say so; do not list them as tolerant or resistant. Offer only_trait_evidence=false to see "
                "every mention" + ("" if deep else ", and deep=true to read full texts (results tables)") + ".",
                **payload,
            )

        if not ranked:
            hint = "" if deep else " Offer deep=true to read the full text of the most relevant open-access papers."
            return self.ok(
                f"{description}. No accession codes were found in these papers.{hint} Other English keywords may help.",
                **payload,
            )

        if not in_genesys:
            return self.ok(
                f"{description}. NO accession was confirmed in Genesys. Do NOT present the codes as "
                "accessions: say that none was confirmed and that the unconfirmed codes may be labels "
                "of genotypes or lines used in the papers (show their snippets). Offer to download the "
                "full list (export_list with which='literature')."
                + ("" if deep else " Offer deep=true to read the full texts of open-access papers."),
                **payload,
            )

        return self.ok(
            f"{description}. List ONLY the items of 'accessions' as accessions (number, name, institute, "
            "papers count, one paper title and link each). Mention 'unconfirmed_codes' separately as codes "
            "not found in Genesys (they may be genotype labels), and the breeding lines. "
            + self._trait_instructions(only_trait) +
            "Offer to load the Genesys accessions as the Candidate list (list_accessions with "
            "source='genesys' and from_literature=true) and to download the full list of codes "
            "found, in Genesys or not (export_list with which='literature')." + ("" if deep else " Mention that deep=true would read full texts and find more."),
            **payload,
        )

    # --------------------------------------------------------- accessions
    def _accessions(
        self,
        state: SessionState,
        paths: SessionPaths,
        text: str,
        list_taxon: str | None,
        years: dict[str, int | None],
        *,
        numbers: Any,
        genus: str | None,
        deep: bool,
        open_access_only: bool,
        keep_only: bool,
        only_trait: bool | None,
        export: bool,
    ) -> dict[str, Any]:
        """Papers that mention given accessions; annotates the Candidate list."""
        frame = state.candidate_list
        number_column = _column(frame, *NUMBER_COLUMNS) if frame is not None else None
        given = [str(item) for item in as_list(numbers) or [] if str(item).strip()]

        # Where the accessions come from: the numbers given, else the Candidate list.
        if given:
            default_genus = genus or infer_genus(text) or (list_taxon.split()[0] if list_taxon else None)
            pairs = [(number, default_genus) for number in given]
            source = "accession_numbers"
        elif frame is None or frame.empty:
            return self.error(
                "No accessions to look for: load a list (file or Genesys) or give accession_numbers."
            )
        elif number_column is None:
            return self.error(
                "The Candidate list has no accession number column (ACCENUMB). Give accession_numbers instead."
            )
        else:
            genus_column = _column(frame, "genus", "genero")
            doi_column = _column(frame, "doi")
            empty = pd.Series([None] * len(frame), index=frame.index)
            row_genera = frame[genus_column] if genus_column else empty
            row_dois = frame[doi_column] if doi_column else empty
            pairs = [
                (number, genus or (row_genus if isinstance(row_genus, str) and row_genus.strip() else None), row_doi)
                for number, row_genus, row_doi in zip(frame[number_column], row_genera, row_dois)
            ]
            source = "candidate list"

        targets = list({target.number: target for target in (parse_target(*pair) for pair in pairs) if target.number}.values())
        searchable = [target for target in targets if target.searchable]
        skipped = [target for target in targets if not target.searchable]
        capped = searchable[MAX_ACCESSIONS:]
        searchable = searchable[:MAX_ACCESSIONS]

        if not searchable:
            return self.error(
                "None of the accession numbers can be searched in papers (they need letters and at least "
                f"3 digits, e.g. 'G2333', 'PI 207262'). Examples: {[target.number for target in skipped[:5]]}."
            )

        options = {**years, "open_access_only": open_access_only, "filters": PAPER_FILTER}
        traits = trait_terms(text)
        report = find_reported(
            searchable, self._get_client(),
            keywords=text or None, deep=deep, max_index_checks=DEFAULT_INDEX_CHECKS, search_options=options,
            traits=traits,
        )
        only_from = "argument" if only_trait is not None else "default"
        only_trait = bool(only_trait)
        trait_payload = self._trait_payload(traits, only_trait, only_from, report.found.values())
        mentioned = len(report.reported)
        if only_trait:
            trait_payload["papers_dropped"] = report.keep_stated()
            trait_payload["accessions_dropped"] = mentioned - len(report.reported)
        reported = report.reported
        genera = sorted({target.genus for target in searchable if target.genus})
        no_genus = sum(1 for target in searchable if not target.genus)

        description = (
            f"Searched OpenAlex for papers naming {report.searched} accessions of the {source}"
            + (f" with '{text}'" if text else "")
            + f": {len(reported)} reported in papers ({report.requests} requests"
            + (f", {report.index_checked} checked in the full-text index" if report.index_checked else "")
            + ")"
        )

        annotated = False
        kept = None
        if frame is not None and number_column is not None and not frame.empty:
            annotated, kept = self._annotate(state, frame, number_column, report, deep, keep_only, only_trait)
            if annotated:
                description += (f"; Candidate list narrowed to {kept} reported accessions" if keep_only
                                else "; cluster_research / criteria_research filled")

        payload: dict[str, Any] = {
            "action": "accessions",
            "source": source,
            "keywords": text or None,
            "accessions_searched": report.searched,
            "dois_searched": sum(1 for target in searchable if target.doi),
            "accessions_reported": len(reported),
            "trait_evidence": trait_payload,
            "papers_found": len({work_id for item in reported for work_id in item.papers}),
            "genera": genera,
            "requests": report.requests,
            "fulltext_index_checked": report.index_checked,
            "reported": [item.summary() for item in reported[:MAX_ACCESSIONS_SHOWN]],
            "candidate_list_annotated": annotated,
        }
        if annotated:
            payload["columns"] = {
                CLUSTER_COLUMN: ("1 stated tolerant/resistant in papers, 0 not stated or not found, empty not searched"
                                 if only_trait else "1 reported in papers, 0 not found, empty not searched"),
                CRITERIA_COLUMN: "papers naming the accession",
                PAPERS_COLUMN: "number of papers",
            }
        if kept is not None and keep_only:
            payload["candidate_rows"] = kept
        if skipped:
            payload["not_searchable"] = {
                "count": len(skipped),
                "examples": [target.number for target in skipped[:10]],
                "reason": skipped[0].reason,
            }
        if capped:
            payload["not_searched_over_limit"] = len(capped)
        if no_genus:
            payload["genus_note"] = (
                f"{no_genus} accessions have no genus: their codes were searched without a crop term "
                "and may match unrelated papers."
            )
        if report.overflowing_batches:
            payload["coverage_note"] = "Some accessions are named in more than 200 papers; only the most relevant were kept."
        if report.stopped_for_budget:
            payload["budget_note"] = "The search stopped early: the OpenAlex daily budget is almost spent."
        budget = self._get_client().remaining_budget_usd
        if budget is not None:
            payload["openalex_budget_remaining_usd"] = round(budget, 4)

        if reported and export:
            csv_path = self._write_csv(self._reported_rows(report), REPORTED_COLUMNS, paths, "literature_reported")
            payload["file_name"] = csv_path.name
            payload[OUTPUT_FILES_KEY] = [str(csv_path)]
            description += f"; exported to '{csv_path.name}'"

        state.log_activity(self.name, description)

        if not reported and only_trait and mentioned:
            return self.ok(
                f"{description}. {mentioned} accessions are named in papers, but NO paper states that one of "
                "them is tolerant/resistant to the trait. Say so; offer only_trait_evidence=false to see "
                "every mention. Do not invent papers.",
                **payload,
            )

        if not reported:
            hint = "" if deep else " Offer deep=true to also search the full-text index."
            return self.ok(
                f"{description}. None of these accessions is named in the titles or abstracts found.{hint} "
                "Do not invent papers.",
                **payload,
            )

        return self.ok(
            f"{description}. List the reported accessions (number, papers count, one paper title + link and "
            "the snippet each). " + self._trait_instructions(only_trait) + "Papers labelled "
            f"'{FOUND_IN_INDEX}' come from the full-text index and were not checked; "
            f"'{FOUND_IN_DOI_INDEX}' cite the accession DOI in their full text. "
            + ("The Candidate list columns cluster_research / criteria_research / research_papers were filled; "
               "offer keep_only_reported=true to keep only the reported accessions. " if annotated and not keep_only else "")
            + ("" if deep else "Mention that deep=true also searches the full-text index. ")
            + "Cite only these papers.",
            **payload,
        )

    def _annotate(
        self,
        state: SessionState,
        frame: pd.DataFrame,
        number_column: str,
        report: LiteratureReport,
        deep: bool,
        keep_only: bool,
        only_trait: bool = False,
    ) -> tuple[bool, int | None]:
        """Fill the research columns of the Candidate list (and narrow it when asked)."""
        keys = frame[number_column].map(lambda value: " ".join(str(value).split()) if pd.notna(value) else "")

        # Only rows whose accession was actually searched get a value.
        if not keys.isin(report.found).any():
            return False, None

        not_found = ("no paper states it tolerant/resistant" if only_trait
                     else "not found in OpenAlex titles/abstracts" + (" or full-text index" if deep else ""))

        def criteria(key: str) -> Any:
            item = report.found.get(key)
            if item is None:
                return pd.NA
            if not item.papers:
                return not_found
            papers = "; ".join(
                f"{paper.work.title} ({paper.work.year}) {paper.work.link or ''} [{paper.evidence}]".strip()
                for paper in by_evidence(item.papers.values())[:3]
            )
            more = f" (+{len(item.papers) - 3} more)" if len(item.papers) > 3 else ""
            return f"reported in {len(item.papers)} paper(s): {papers}{more}"

        result = frame.copy()
        result[CLUSTER_COLUMN] = keys.map(
            lambda key: pd.NA if key not in report.found else int(bool(report.found[key].papers))
        ).astype("Int64")
        result[CRITERIA_COLUMN] = keys.map(criteria).astype("object")
        result[PAPERS_COLUMN] = keys.map(
            lambda key: pd.NA if key not in report.found else len(report.found[key].papers)
        ).astype("Int64")

        if keep_only:
            result = result[result[CLUSTER_COLUMN] == 1]

        state.update_candidate_list(result)
        state.mark_event("filtered")
        return True, len(result)

    @staticmethod
    def _reported_rows(report: LiteratureReport) -> list[dict[str, Any]]:
        """CSV rows: one per accession and paper."""
        rows: list[dict[str, Any]] = []
        for item in report.reported:
            for paper in item.papers.values():
                rows.append({
                    "accession": item.target.number,
                    "genus": item.target.genus,
                    "papers_count": len(item.papers),
                    "paper_title": paper.work.title,
                    "paper_year": paper.work.year,
                    "paper_venue": paper.work.venue,
                    "paper_link": paper.work.link,
                    "found_in": " + ".join(sorted(paper.found_in)),
                    "snippet": paper.snippet,
                    "evidence": paper.evidence,
                    "evidence_sentence": paper.evidence_sentence,
                })
        return rows

    @staticmethod
    def _unconfirmed(item: CodeEvidence) -> dict[str, Any]:
        """Short view of a code not found in Genesys."""
        paper = next(iter(item.papers.values()), None)
        return {
            "code": item.mention.code,
            "holder": item.mention.holder,
            "papers_count": len(item.papers),
            "paper": paper.summary() if paper else None,
        }

    @staticmethod
    def _trait_payload(traits: TraitTerms, only_trait: bool, only_from: str, items: Any) -> dict[str, Any]:
        """What the trait evidence check looked for and found (before any filtering)."""
        return {
            "traits": list(traits.traits) or "any trait (no trait word in the query)",
            "only_trait_evidence": only_trait,
            "only_trait_evidence_from": only_from,
            "pairs_by_evidence": evidence_counts(items),
        }

    @staticmethod
    def _trait_instructions(only_trait: bool) -> str:
        """How to present the evidence labels."""
        if only_trait:
            return (
                f"Only papers whose sentence states the accession '{STATED}' are kept: quote that "
                "evidence_sentence for each accession. It is the paper's claim, not a verified phenotype. "
            )
        return (
            "Each paper has an 'evidence' label: say which accessions a paper states tolerant/resistant "
            "(quote evidence_sentence), which are susceptible, and which are only mentioned. A mention is "
            "not proof of a trait. Offer only_trait_evidence=true to keep only stated tolerant/resistant ones. "
        )

    def _validate(self, evidence: dict[str, CodeEvidence], genus: str | None) -> str | None:
        """Validate codes in Genesys; return a note when validation was partial or impossible."""
        if not evidence:
            return None

        try:
            validate_in_genesys(evidence, self._get_genesys(), genus)
        except GenesysError as exc:
            logger.warning("Genesys validation failed: %s", exc)
            return f"The codes could not be checked in Genesys ({exc}); they are listed unvalidated."

        if not genus:
            return (
                "No genus was given, so codes were matched in every genebank; the same number may "
                "belong to different crops. Ask for the genus to make the matches reliable."
            )

        return None

    # ----------------------------------------------------------- helpers
    def _search(self, text: str, list_taxon: str | None, options: dict[str, Any]) -> tuple[WorkSearchResult, str]:
        """Search with the list taxon added, falling back to the keywords alone when nothing matches."""
        search_text = add_list_context(text, list_taxon)
        result = self._get_client().search_works(search_text, **options)

        # The taxon may be too narrow: fall back to the user's own keywords (one extra request).
        if result.total == 0 and search_text != text:
            logger.info("No papers for '%s'; retrying without the list taxon", search_text)
            search_text = text
            result = self._get_client().search_works(search_text, **options)

        return result, search_text

    def _get_client(self) -> OpenAlexClient:
        """Return the OpenAlex client, creating it on first use."""
        if self._client is None:
            self._client = self._client_factory()

        return self._client

    def _get_genesys(self) -> GenesysClient:
        """Return the Genesys client, creating it on first use."""
        if self._genesys is None:
            self._genesys = self._genesys_factory()

        return self._genesys

    def _get_downloader(self) -> PdfDownloader:
        """Return the publisher PDF downloader, creating it on first use."""
        if self._downloader is None:
            self._downloader = self._downloader_factory()

        return self._downloader

    @staticmethod
    def _paper_rows(result: WorkSearchResult) -> list[dict[str, Any]]:
        """CSV rows of the topic search."""
        return [
            {
                "title": work.title,
                "year": work.year,
                "authors": "; ".join(work.authors),
                "venue": work.venue,
                "type": work.type,
                "cited_by_count": work.cited_by_count,
                "doi": work.doi,
                "openalex_id": work.id,
                "open_access": work.is_oa,
                "open_access_url": work.oa_url,
                "abstract": work.abstract,
            }
            for work in result.works
        ]

    @staticmethod
    def _accession_rows(ranked: list[CodeEvidence]) -> list[dict[str, Any]]:
        """Full list of the discovery: one row per code, in Genesys or not."""
        rows: list[dict[str, Any]] = []

        for item in ranked:
            record = item.genesys[0] if item.genesys else {}
            papers = list(item.papers.values())
            rows.append({
                "code": item.mention.code,
                "holder": item.mention.holder,
                "kind": item.mention.kind,
                "in_genesys": item.in_genesys,
                "genesys_accession": record.get("ACCENUMB"),
                "genesys_institute": record.get("INSTCODE"),
                "genesys_doi": record.get("DOI"),
                "genesys_name": record.get("ACCENAME"),
                "genesys_taxon": record.get("TAXONNAME"),
                "papers_count": len(papers),
                "paper_titles": " | ".join(paper.work.title or "" for paper in papers),
                "paper_links": " | ".join(paper.work.link or "" for paper in papers),
                "found_in": " + ".join(sorted({place for paper in papers for place in paper.found_in})),
                "first_snippet": papers[0].snippet if papers else "",
                "papers_stating_trait": len(item.stated),
                "evidence_sentence": item.stated[0].evidence_sentence if item.stated else "",
            })

        return rows

    @staticmethod
    def _discover_rows(ranked: list[CodeEvidence]) -> list[dict[str, Any]]:
        """CSV rows of the discovery: one per code and paper."""
        rows: list[dict[str, Any]] = []

        for item in ranked:
            record = item.genesys[0] if item.genesys else {}

            for paper in item.papers.values():
                rows.append({
                    "code": item.mention.code,
                    "holder": item.mention.holder,
                    "kind": item.mention.kind,
                    "in_genesys": item.in_genesys,
                    "genesys_accession": record.get("ACCENUMB"),
                    "genesys_institute": record.get("INSTCODE"),
                    "genesys_doi": record.get("DOI"),
                    "genesys_name": record.get("ACCENAME"),
                    "genesys_taxon": record.get("TAXONNAME"),
                    "papers_count": len(item.papers),
                    "paper_title": paper.work.title,
                    "paper_year": paper.work.year,
                    "paper_link": paper.work.link,
                    "found_in": " + ".join(sorted(paper.found_in)),
                    "snippet": paper.snippet,
                    "evidence": paper.evidence,
                    "evidence_sentence": paper.evidence_sentence,
                })

        return rows

    @staticmethod
    def _write_csv(rows: list[dict[str, Any]], columns: tuple[str, ...], paths: SessionPaths, stem: str) -> Path:
        """Write rows to a timestamped CSV in the session outputs folder."""
        paths.outputs.mkdir(parents=True, exist_ok=True)
        csv_path = paths.outputs / f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        pd.DataFrame(rows, columns=list(columns)).to_csv(csv_path, index=False, encoding="utf-8-sig")
        return csv_path
