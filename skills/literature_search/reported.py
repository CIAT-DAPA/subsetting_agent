"""Papers that report given accessions (the ``accessions`` action).

The opposite of a discovery: the accessions are known (the Candidate list, or
numbers given by the user) and the question is which papers mention them.

1. Each accession number is split into prefix and number so every spelling is
   searched: ``G2333``, ``G 2333`` and ``G-2333``.
2. Accessions are searched in batches with one OpenAlex request each:
   ``("G 2333" OR "G2333" OR "PI 207262") AND (Phaseolus OR bean)``. The crop
   term matters: without it, a short code like ``G 122`` matches thousands
   of unrelated papers.
3. Titles and abstracts of the papers returned are checked locally, so each
   paper is attributed to the accessions it really names, with a snippet.
4. Accession DOIs (``10.18730/K0ZA~``) are searched in the OpenAlex full-text
   index, where papers cite them (data availability, materials). A DOI names
   one accession, so no crop term is needed; batches with matches are halved
   until each match belongs to one DOI.
5. With ``deep``, accessions that no abstract names are searched one by one in
   the OpenAlex full-text index. Those matches cannot be checked locally (the
   text is not returned) and are labelled as such.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from core.logger import get_logger
from sdks.openalex import OpenAlexClient, Work, WorkSearchResult
from skills.literature_search.accession_codes import (
    LABEL_MAX_DIGITS,
    LABEL_USES,
    _snippet,
    doi_search_form,
    normalise_doi,
)
from skills.literature_search.crops import CROP_GENERA
from skills.literature_search.discover import FOUND_IN_ABSTRACT, MIN_BUDGET_USD, PaperEvidence, by_evidence
from skills.literature_search.trait_evidence import TraitTerms

logger = get_logger(__name__)

FOUND_IN_INDEX = "full text (OpenAlex index, not verified)"
FOUND_IN_DOI_INDEX = "DOI in full text (OpenAlex index)"
# Accessions per OpenAlex request (each written in up to three spellings).
BATCH_SIZE = 25
# Works per request (one page; larger batches are split when they overflow it).
PAGE_SIZE = 200
# Times a batch may be halved to fit one page.
MAX_SPLITS = 3
# Works kept per accession searched one by one in the full-text index.
INDEX_WORKS = 5
# Accession numbers need at least this many digits to be searchable ("G 12" is a label).
MIN_DIGITS = 3

# "W6 10164", "CIho 4196", "G2333", "PI 207262", "TVu-1234", "G4595A".
_WITH_DIGIT_PREFIX = re.compile(r"^(?P<prefix>[A-Za-z]+\d)[\s\-](?P<number>\d+[A-Za-z]?)$")
_PLAIN = re.compile(r"^(?P<prefix>[A-Za-z]+)[\s\-]?(?P<number>\d+[A-Za-z]?)$")


@dataclass(frozen=True)
class AccessionTarget:
    """One accession to look for in the literature.

    Attributes:
        number: Accession number as written in the list.
        genus: Genus of the accession, used to restrict the search to its crop.
        prefix: Letters before the number (``G``, ``PI``...), empty when unparsed.
        digits: Number part (``2333``, ``4595A``).
        reason: Why the number cannot be searched (empty when it can).
        doi: Accession DOI (``10.18730/K0ZA~``), searched on its own.
    """

    number: str
    genus: str | None = None
    prefix: str = ""
    digits: str = ""
    reason: str = ""
    doi: str | None = None

    @property
    def searches_code(self) -> bool:
        """Whether the number is specific enough to search."""
        return not self.reason

    @property
    def searchable(self) -> bool:
        """Whether the number or the DOI can be searched."""
        return self.searches_code or bool(self.doi)

    @property
    def variants(self) -> list[str]:
        """Spellings searched in OpenAlex (written, compact, spaced)."""
        if not self.prefix:
            return [self.number]
        return list(dict.fromkeys([self.number, f"{self.prefix}{self.digits}", f"{self.prefix} {self.digits}"]))

    def doi_regex(self) -> re.Pattern[str] | None:
        """Pattern matching the DOI with or without its check symbol."""
        if not self.doi:
            return None
        return re.compile(rf"(?<![0-9A-Za-z]){re.escape(doi_search_form(self.doi))}[*~$=]?(?![0-9A-Za-z])", re.IGNORECASE)

    def regex(self) -> re.Pattern[str]:
        """Pattern matching every spelling of the number in a text."""
        if not self.prefix:
            return re.compile(rf"(?<![A-Za-z0-9]){re.escape(self.number)}(?![A-Za-z0-9])")
        return re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(self.prefix)}[ \u00a0\-]?{re.escape(self.digits)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )


def parse_target(number: Any, genus: Any = None, doi: Any = None) -> AccessionTarget:
    """Split an accession number into prefix and number.

    Args:
        number: Accession number (``"G2333"``, ``"PI 207262"``...) or an
            accession DOI (``"10.18730/K0ZA~"``).
        genus: Genus of the accession, if known.
        doi: Accession DOI, if known.

    Returns:
        The target; ``reason`` is set when the number cannot be searched
        reliably (no prefix, or too few digits). A target with a DOI is
        searchable anyway.
    """
    text = " ".join(str(number or "").split())
    genus_text = str(genus).strip().split()[0].capitalize() if genus and str(genus).strip() not in ("", "nan") else None
    doi_text = normalise_doi(str(doi)) if doi is not None and not (isinstance(doi, float) and doi != doi) else None

    # A DOI given as the number is searched as a DOI only.
    if normalise_doi(text) and normalise_doi(text).lower() == text.lower().removeprefix("https://doi.org/").removeprefix("doi:"):
        return AccessionTarget(number=text, genus=genus_text, reason="given as a DOI", doi=normalise_doi(text))

    target = _parse_number(text, genus_text)
    return AccessionTarget(target.number, target.genus, target.prefix, target.digits, target.reason, doi_text)


def _parse_number(text: str, genus_text: str | None) -> AccessionTarget:
    """Prefix and number of an accession number (see :func:`parse_target`)."""

    if not text:
        return AccessionTarget(number=text, genus=genus_text, reason="empty")

    match = _WITH_DIGIT_PREFIX.match(text) or _PLAIN.match(text)

    if not match:
        # "CWI 1234/A" and other free forms are searched as written.
        if re.search(r"[A-Za-z]", text) and len(re.sub(r"\D", "", text)) >= MIN_DIGITS:
            return AccessionTarget(number=text, genus=genus_text)
        return AccessionTarget(number=text, genus=genus_text, reason="no letters or too short to be identified in papers")

    digits = match["number"]

    if len(re.sub(r"\D", "", digits)) < MIN_DIGITS:
        return AccessionTarget(number=text, genus=genus_text, prefix=match["prefix"], digits=digits,
                               reason="number too short (papers use such codes as entry labels)")

    return AccessionTarget(number=text, genus=genus_text, prefix=match["prefix"], digits=digits)


def crop_terms(genus: str | None) -> list[str]:
    """Words naming the crop of ``genus`` in papers: the genus and its common names."""
    if not genus:
        return []
    names = [name for name, value in CROP_GENERA.items() if value == genus and " " not in name]
    return [genus, *names[:3]]


def build_query(targets: Iterable[AccessionTarget], genus: str | None, keywords: str | None = None) -> str:
    """Boolean OpenAlex query for a batch of accessions.

    Args:
        targets: Accessions of the batch (same genus).
        genus: Their genus; adds ``AND (Genus OR common name...)``.
        keywords: Extra topic keywords (``"drought"``) the papers must contain.

    Returns:
        ``("G 2333" OR "G2333") AND (Phaseolus OR bean) AND (drought)``.
    """
    phrases = [f'"{variant}"' for target in targets if target.searches_code for variant in target.variants]
    query = f"({' OR '.join(dict.fromkeys(phrases))})"

    terms = crop_terms(genus)
    if terms:
        query += f" AND ({' OR '.join(terms)})"

    clean = " ".join(re.sub(r'["()]', " ", keywords or "").split())
    if clean:
        query += f" AND ({clean})"

    return query


@dataclass
class ReportedAccession:
    """Papers that mention one accession."""

    target: AccessionTarget
    papers: dict[str, PaperEvidence] = field(default_factory=dict)

    def add(self, work: Work, found_in: str, snippet: str = "") -> PaperEvidence:
        """Record one paper (the first snippet is kept)."""
        evidence = self.papers.setdefault(work.id, PaperEvidence(work=work, snippet=snippet))
        evidence.found_in.add(found_in)
        if snippet and not evidence.snippet:
            evidence.snippet = snippet
        return evidence

    @property
    def stated(self) -> list[PaperEvidence]:
        """Papers stating the accession is tolerant/resistant to the trait asked."""
        return [paper for paper in self.papers.values() if paper.states_trait]

    @property
    def verified(self) -> list[PaperEvidence]:
        """Papers whose title or abstract names the accession."""
        return [paper for paper in self.papers.values() if FOUND_IN_ABSTRACT in paper.found_in]

    def summary(self, max_papers: int = 3) -> dict[str, Any]:
        """Compact JSON view for tool results."""
        return {
            "accession": self.target.number,
        **({"doi": self.target.doi} if self.target.doi else {}),
            "papers_count": len(self.papers),
            "papers_verified_in_abstract": len(self.verified),
            "papers_stating_trait": len(self.stated),
            "papers": [paper.summary() for paper in by_evidence(self.papers.values())[:max_papers]],
        }


@dataclass
class LiteratureReport:
    """Outcome of the search for a set of accessions."""

    found: dict[str, ReportedAccession] = field(default_factory=dict)
    searched: int = 0
    requests: int = 0
    index_checked: int = 0
    overflowing_batches: int = 0
    stopped_for_budget: bool = False
    traits: TraitTerms | None = None

    @property
    def reported(self) -> list[ReportedAccession]:
        """Accessions with at least one paper: most papers stating the trait first, then most papers."""
        items = [item for item in self.found.values() if item.papers]
        return sorted(items, key=lambda item: (-len(item.stated), -len(item.verified), -len(item.papers), item.target.number))

    def keep_stated(self) -> int:
        """Keep only the papers stating the trait; return the papers dropped."""
        dropped = 0
        for item in self.found.values():
            before = len(item.papers)
            item.papers = {work_id: paper for work_id, paper in item.papers.items() if paper.states_trait}
            dropped += before - len(item.papers)
        return dropped


def _used_as_labels(text: str, prefix: str) -> bool:
    """Whether the text numbers its entries with this prefix ("G1, G2, G13...")."""
    short = re.findall(rf"(?<![A-Za-z0-9]){re.escape(prefix)}[ \u00a0\-]?\d{{1,2}}(?![A-Za-z0-9])", text, re.IGNORECASE)
    return len(short) >= LABEL_USES


def match_works(works: Iterable[Work], targets: Iterable[AccessionTarget], report: LiteratureReport) -> None:
    """Attribute each work to the accessions its title or abstract names.

    Args:
        works: Works returned by a batch query.
        targets: Accessions of that batch.
        report: Report updated in place.
    """
    compiled = [(target, target.regex() if target.searches_code else None, target.doi_regex()) for target in targets]

    for work in works:
        text = f"{work.title or ''}. {work.abstract or ''}"

        for target, regex, doi_regex in compiled:
            matches = list(doi_regex.finditer(text)) if doi_regex else []

            if regex is not None:
                codes = list(regex.finditer(text))
                # In a text that labels its entries G1, G2... a short G-number is a label too.
                if codes and target.prefix and len(target.digits) <= LABEL_MAX_DIGITS and _used_as_labels(text, target.prefix):
                    codes = []
                matches += codes

            if matches:
                first = matches[0]
                paper = report.found[target.number].add(work, FOUND_IN_ABSTRACT, _snippet(text, first.start(), first.end()))
                # Every sentence naming the accession is read; the strongest evidence wins.
                for match in matches:
                    paper.classify(text, match.start(), match.end(), report.traits)


def find_reported(
    targets: list[AccessionTarget],
    client: OpenAlexClient,
    *,
    keywords: str | None = None,
    deep: bool = False,
    max_index_checks: int = 30,
    search_options: dict[str, Any] | None = None,
    traits: TraitTerms | None = None,
) -> LiteratureReport:
    """Search the papers that mention each accession.

    Args:
        targets: Searchable accessions.
        client: OpenAlex client (each request costs about $0.001).
        keywords: Extra keywords the papers must contain.
        deep: Also search the full-text index for accessions no abstract names.
        max_index_checks: Accessions searched one by one in deep mode.
        search_options: Extra ``search_works`` options (years, open access).
        traits: Trait words; the sentences naming each accession are classified.

    Returns:
        The report, with every target present in ``found``.
    """
    report = LiteratureReport(searched=len(targets), traits=traits)
    report.found = {target.number: ReportedAccession(target=target) for target in targets}
    options = dict(search_options or {})

    # Batches never mix genera: the crop term belongs to the whole query.
    by_genus: dict[str | None, list[AccessionTarget]] = {}
    for target in targets:
        if target.searches_code:
            by_genus.setdefault(target.genus, []).append(target)

    for genus, group in by_genus.items():
        for start in range(0, len(group), BATCH_SIZE):
            if not _search_batch(group[start:start + BATCH_SIZE], genus, client, keywords, options, report, MAX_SPLITS):
                return report

    # DOIs are cited in full texts: searched in the full-text index, in batches.
    with_doi = [target for target in targets if target.doi]
    for start in range(0, len(with_doi), BATCH_SIZE):
        if not _search_dois(with_doi[start:start + BATCH_SIZE], client, keywords, options, report):
            return report

    if deep:
        missing = [item.target for item in report.found.values() if not item.papers and item.target.searches_code]
        missing = missing[:max(max_index_checks, 0)]
        for target in missing:
            if _budget_low(client):
                report.stopped_for_budget = True
                break
            result = _query(client, build_query([target], target.genus, keywords), "all", INDEX_WORKS, options, report)
            report.index_checked += 1
            match_works(result.works, [target], report)
            for work in result.works:
                if work.id not in report.found[target.number].papers:
                    report.found[target.number].add(work, FOUND_IN_INDEX)

    return report


def _search_batch(
    batch: list[AccessionTarget],
    genus: str | None,
    client: OpenAlexClient,
    keywords: str | None,
    options: dict[str, Any],
    report: LiteratureReport,
    splits_left: int,
) -> bool:
    """Search one batch, halving it when its matches do not fit one page. False when out of budget."""
    if _budget_low(client):
        report.stopped_for_budget = True
        return False

    result = _query(client, build_query(batch, genus, keywords), "title_and_abstract", PAGE_SIZE, options, report)

    # Too many matches for one page: smaller batches return the rest.
    if result.total > len(result.works) and len(batch) > 1 and splits_left > 0:
        middle = len(batch) // 2
        return (_search_batch(batch[:middle], genus, client, keywords, options, report, splits_left - 1)
                and _search_batch(batch[middle:], genus, client, keywords, options, report, splits_left - 1))

    if result.total > len(result.works):
        report.overflowing_batches += 1

    match_works(result.works, batch, report)
    return True


def build_doi_query(targets: Iterable[AccessionTarget], keywords: str | None = None) -> str:
    """``("10.18730/K0ZA" OR "10.18730/5ANEF") AND (drought)`` (check symbols are not indexed)."""
    phrases = [f'"{doi_search_form(target.doi)}"' for target in targets if target.doi]
    query = f"({' OR '.join(dict.fromkeys(phrases))})"
    clean = " ".join(re.sub(r'["()]', " ", keywords or "").split())
    return f"{query} AND ({clean})" if clean else query


def _search_dois(
    batch: list[AccessionTarget],
    client: OpenAlexClient,
    keywords: str | None,
    options: dict[str, Any],
    report: LiteratureReport,
) -> bool:
    """Search DOIs in the full-text index, halving batches with matches. False when out of budget."""
    if _budget_low(client):
        report.stopped_for_budget = True
        return False

    result = _query(client, build_doi_query(batch, keywords), "all", PAGE_SIZE, options, report)

    if not result.works:
        return True

    # Several DOIs: halve until each match belongs to one DOI (most batches have none).
    if len(batch) > 1:
        middle = len(batch) // 2
        return (_search_dois(batch[:middle], client, keywords, options, report)
                and _search_dois(batch[middle:], client, keywords, options, report))

    target = batch[0]
    match_works(result.works, [target], report)
    for work in result.works:
        if work.id not in report.found[target.number].papers:
            report.found[target.number].add(work, FOUND_IN_DOI_INDEX)
    return True


def _query(client: OpenAlexClient, query: str, scope: str, limit: int, options: dict[str, Any],
           report: LiteratureReport) -> WorkSearchResult:
    """One billed OpenAlex request."""
    report.requests += 1
    logger.info("OpenAlex accessions search (%s): %s", scope, query[:300])
    return client.search_works(query, limit=limit, sort="relevance", scope=scope, **options)


def _budget_low(client: OpenAlexClient) -> bool:
    """Whether the OpenAlex daily budget is almost spent."""
    remaining = getattr(client, "remaining_budget_usd", None)
    return remaining is not None and remaining < MIN_BUDGET_USD
