"""Discover accessions named in papers about a topic.

Pipeline used by ``literature_search`` with ``action="discover"``:

1. The papers found by the topic search (relevance order) have their
   abstracts scanned for accession codes.
2. Deep mode: the most relevant open-access papers are read in full (OpenAlex
   GROBID text, OpenAlex PDF, or the publisher PDF) and scanned too.
3. The codes are merged across spellings and papers.
4. The codes are looked up in Genesys (exact numbers, filtered by genus) so the
   user gets real accessions with institute, DOI and name.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from core.logger import get_logger
from sdks.genesys import AccessionFilter, GenesysClient, TaxonomyFilter
from sdks.openalex import (
    OpenAlexAuthError,
    OpenAlexClient,
    OpenAlexError,
    PdfDownloader,
    Work,
    grobid_to_text,
    pdf_to_text,
)
from skills.literature_search.accession_codes import (
    BREEDING_LINE,
    DOI_KIND,
    CodeMention,
    doi_key,
    find_codes,
    normalise_key,
)
from skills.literature_search.trait_evidence import (
    MENTIONED,
    NOT_CLASSIFIED,
    RANK,
    STATED,
    TraitTerms,
    classify_mention,
    stronger,
)

logger = get_logger(__name__)

FOUND_IN_ABSTRACT = "abstract"
FOUND_IN_FULLTEXT = "full text"
# Full-text sources, in order of preference.
SOURCE_GROBID = "OpenAlex full text"
SOURCE_OPENALEX_PDF = "OpenAlex PDF"
SOURCE_PUBLISHER_PDF = "publisher PDF"
# Stop reading full texts when the key's daily budget falls below this (USD).
MIN_BUDGET_USD = 0.05
# Spellings sent to Genesys per request, and codes validated at most.
GENESYS_CHUNK, MAX_CODES_VALIDATED = 150, 150
# Genesys records kept per code (the same number can exist in several genebanks).
MAX_RECORDS_PER_CODE = 3


@dataclass
class PaperEvidence:
    """Where a code was seen in one paper.

    Attributes:
        work: The paper.
        found_in: ``abstract`` and/or ``full text``.
        snippet: Text around the first mention.
        evidence: What the paper says of the accession (strongest label of its
            sentences, see ``trait_evidence``).
        evidence_sentence: The sentence behind ``evidence``.
    """

    work: Work
    found_in: set[str] = field(default_factory=set)
    snippet: str = ""
    evidence: str = NOT_CLASSIFIED
    evidence_sentence: str = ""

    @property
    def states_trait(self) -> bool:
        """Whether the paper states the accession is tolerant/resistant to the trait asked."""
        return self.evidence == STATED

    def note_evidence(self, label: str, sentence: str) -> None:
        """Keep the strongest evidence seen in this paper."""
        if stronger(label, self.evidence):
            self.evidence, self.evidence_sentence = label, sentence

    def classify(self, text: str, start: int, end: int, traits: TraitTerms | None) -> None:
        """Label one mention found at ``text[start:end]``."""
        if traits is not None and start >= 0:
            self.note_evidence(*classify_mention(text, start, end, traits, self.work.title or ""))

    def summary(self) -> dict[str, Any]:
        """Compact JSON view for tool results."""
        view = {
            "title": self.work.title,
            "year": self.work.year,
            "link": self.work.link,
            "found_in": " + ".join(sorted(self.found_in)),
            "snippet": self.snippet,
            "evidence": self.evidence,
        }
        # The supporting sentence only when it says something about the accession.
        if self.evidence_sentence and stronger(self.evidence, MENTIONED):
            view["evidence_sentence"] = self.evidence_sentence
        return view


def by_evidence(papers: Iterable[PaperEvidence]) -> list[PaperEvidence]:
    """Papers with the strongest evidence first (relevance order otherwise)."""
    return sorted(papers, key=lambda paper: -RANK.get(paper.evidence, 0))


@dataclass
class CodeEvidence:
    """Every paper mentioning one accession code.

    Attributes:
        mention: First mention (code, holder, kind, spellings).
        papers: Evidence per paper, keyed by OpenAlex id, in relevance order.
        genesys: Matching Genesys records (flat MCPD dictionaries).
    """

    mention: CodeMention
    papers: dict[str, PaperEvidence] = field(default_factory=dict)
    genesys: list[dict[str, Any]] = field(default_factory=list)

    @property
    def key(self) -> str:
        """Spelling-independent key of the code."""
        return self.mention.key

    @property
    def in_genesys(self) -> bool:
        """Whether Genesys holds an accession with this number."""
        return bool(self.genesys)

    @property
    def stated(self) -> list[PaperEvidence]:
        """Papers stating the accession is tolerant/resistant to the trait asked."""
        return [paper for paper in self.papers.values() if paper.states_trait]

    def add(self, mention: CodeMention, work: Work, found_in: str, text: str = "",
            traits: TraitTerms | None = None) -> None:
        """Record one more mention of the code (classified when ``traits`` is given)."""
        evidence = self.papers.setdefault(work.id, PaperEvidence(work=work, snippet=mention.snippet))
        evidence.found_in.add(found_in)
        evidence.classify(text, mention.start, mention.end, traits)

    def keep_stated(self) -> None:
        """Drop the papers that do not state the trait."""
        self.papers = {work_id: paper for work_id, paper in self.papers.items() if paper.states_trait}

    def summary(self, max_papers: int = 3) -> dict[str, Any]:
        """Compact JSON view for tool results.

        Args:
            max_papers: Papers listed (the count covers all of them).

        Returns:
            Code, holder, Genesys matches and the first papers.
        """
        return {
            "code": self.mention.code,
            "holder": self.mention.holder,
            "kind": self.mention.kind,
            "in_genesys": self.in_genesys,
            "genesys": [_record_summary(record) for record in self.genesys],
            "papers_count": len(self.papers),
            "papers_stating_trait": len(self.stated),
            "papers": [paper.summary() for paper in by_evidence(self.papers.values())[:max_papers]],
        }


@dataclass
class FullTextReport:
    """Outcome of the deep reading.

    Attributes:
        texts: ``(work, text, source)`` of every paper read.
        attempted: Papers for which a full text was requested.
        failed: Papers whose full text could not be obtained or read.
        sources: Count of papers read per source.
        stopped_for_budget: Whether reading stopped because the budget ran low.
    """

    texts: list[tuple[Work, str, str]] = field(default_factory=list)
    attempted: int = 0
    failed: list[str] = field(default_factory=list)
    sources: dict[str, int] = field(default_factory=dict)
    stopped_for_budget: bool = False


def read_fulltexts(
    works: Iterable[Work],
    client: OpenAlexClient,
    downloader: PdfDownloader | None,
    max_papers: int,
) -> FullTextReport:
    """Read the full text of the first ``max_papers`` works that have one.

    Sources per work, in order: OpenAlex GROBID text, OpenAlex PDF, publisher PDF.

    Args:
        works: Works in relevance order (open access).
        client: OpenAlex client (content endpoint, billed about $0.01 per paper).
        downloader: Publisher PDF downloader (free), or ``None`` to skip that source.
        max_papers: Full texts read at most.

    Returns:
        The texts read and statistics.

    Raises:
        OpenAlexAuthError: If the API key is rejected (no point in continuing).
    """
    report = FullTextReport()

    for work in works:
        if len(report.texts) >= max_papers:
            break

        # Only works with some full-text source are worth a request.
        if not work.can_read_fulltext:
            continue

        # Each OpenAlex full text is billed: stop before the budget runs out.
        if client.remaining_budget_usd is not None and client.remaining_budget_usd < MIN_BUDGET_USD:
            report.stopped_for_budget = True
            break

        report.attempted += 1
        text, source = _read_one(work, client, downloader)

        if text:
            report.texts.append((work, text, source))
            report.sources[source] = report.sources.get(source, 0) + 1
        else:
            report.failed.append(work.title or work.short_id)

    logger.info(
        "Full texts: %s read of %s attempted (%s)", len(report.texts), report.attempted, report.sources
    )
    return report


def _read_one(work: Work, client: OpenAlexClient, downloader: PdfDownloader | None) -> tuple[str, str]:
    """Text and source of one work's full text (empty text when every source failed)."""
    attempts: list[tuple[str, Any]] = []

    if work.has_fulltext:
        attempts.append((SOURCE_GROBID, lambda: grobid_to_text(client.get_content(work, "grobid-xml") or b"")))
    if work.has_pdf:
        attempts.append((SOURCE_OPENALEX_PDF, lambda: _pdf_text(client.get_content(work, "pdf"))))
    if work.pdf_url and downloader is not None:
        attempts.append((SOURCE_PUBLISHER_PDF, lambda: _pdf_text(downloader.download(work.pdf_url))))

    # Try the sources in order until one gives text.
    for source, read in attempts:
        try:
            text = read()
        except OpenAlexAuthError:
            raise
        except OpenAlexError as exc:
            logger.info("%s failed for %s: %s", source, work.short_id, exc)
            continue

        if text:
            return text, source

    return "", ""


def _pdf_text(data: bytes | None) -> str:
    """Text of a PDF, or an empty string when there is none."""
    return pdf_to_text(data) if data else ""


def collect_codes(
    works: Iterable[Work],
    fulltexts: Iterable[tuple[Work, str, str]] = (),
    genus: str | None = None,
    traits: TraitTerms | None = None,
) -> dict[str, CodeEvidence]:
    """Merge the codes found in abstracts and full texts.

    Args:
        works: Works whose abstracts are scanned (relevance order).
        fulltexts: ``(work, text, source)`` read in deep mode.
        genus: Genus of the request; only its code families are searched.
        traits: Trait words of the request; every mention is then classified.

    Returns:
        Evidence per code key, in order of first appearance.
    """
    evidence: dict[str, CodeEvidence] = {}

    def add(text: str, work: Work, found_in: str) -> None:
        for mention in find_codes(text, genus):
            evidence.setdefault(mention.key, CodeEvidence(mention=mention)).add(mention, work, found_in, text, traits)

    for work in works:
        add(work.abstract or "", work, FOUND_IN_ABSTRACT)

    for work, text, _ in fulltexts:
        add(text, work, FOUND_IN_FULLTEXT)

    return evidence


def validate_in_genesys(
    evidence: dict[str, CodeEvidence],
    client: GenesysClient,
    genus: str | None,
) -> int:
    """Look the codes up in Genesys and attach the matching accessions.

    Args:
        evidence: Codes to validate (updated in place).
        client: Genesys client.
        genus: Genus that the accessions must belong to (strongly recommended:
            ``G 2333`` is a bean at CIAT but may be something else elsewhere).

    Returns:
        Number of codes found in Genesys.

    Raises:
        GenesysError: When Genesys cannot be queried.
    """
    codes = ranked_codes(evidence)[:MAX_CODES_VALIDATED]
    numbers = [item for item in codes if item.mention.kind != DOI_KIND]
    dois = [item for item in codes if item.mention.kind == DOI_KIND]
    spellings = list(dict.fromkeys(spelling for item in numbers for spelling in item.mention.lookup_variants))
    taxonomy = TaxonomyFilter(genus=[genus.strip().capitalize()]) if genus else None

    # Several spellings per code are sent; Genesys matches the exact one it stores.
    for start in range(0, len(spellings), GENESYS_CHUNK):
        accession_filter = AccessionFilter(accession_numbers=spellings[start:start + GENESYS_CHUNK], taxonomy=taxonomy)

        for record in client.iter_accessions(accession_filter, max_records=GENESYS_CHUNK * MAX_RECORDS_PER_CODE):
            flat = record.flatten()
            item = evidence.get(normalise_key(str(flat.get("ACCENUMB") or "")))

            if item is not None and len(item.genesys) < MAX_RECORDS_PER_CODE:
                item.genesys.append(flat)

    # A DOI names one accession in any genebank and crop: no genus filter.
    doi_spellings = list(dict.fromkeys(spelling for item in dois for spelling in item.mention.lookup_variants))
    for start in range(0, len(doi_spellings), GENESYS_CHUNK):
        for record in client.iter_accessions(AccessionFilter(doi=doi_spellings[start:start + GENESYS_CHUNK]),
                                             max_records=GENESYS_CHUNK):
            flat = record.flatten()
            item = evidence.get(doi_key(str(flat.get("DOI") or "")))

            if item is not None and not item.genesys:
                item.genesys.append(flat)

    _merge_dois_into_numbers(evidence)
    found = sum(1 for item in evidence.values() if item.in_genesys)
    logger.info("Genesys validation: %s of %s codes found (genus %s)", found, len(codes), genus)
    return found


def _merge_dois_into_numbers(evidence: dict[str, CodeEvidence]) -> None:
    """A DOI and the number of the same accession become one entry (the number's)."""
    for key, item in list(evidence.items()):
        if item.mention.kind != DOI_KIND or not item.genesys:
            continue

        number_key = normalise_key(str(item.genesys[0].get("ACCENUMB") or ""))
        target = evidence.get(number_key)

        if target is None or target is item:
            continue

        for work_id, paper in item.papers.items():
            merged = target.papers.setdefault(work_id, PaperEvidence(work=paper.work, snippet=paper.snippet))
            merged.found_in |= paper.found_in
            merged.note_evidence(paper.evidence, paper.evidence_sentence)

        if not target.genesys:
            target.genesys = item.genesys
        del evidence[key]


def ranked_codes(evidence: dict[str, CodeEvidence]) -> list[CodeEvidence]:
    """Codes ordered for display: in Genesys first, then genebank codes, then by papers stating the trait."""
    return sorted(
        evidence.values(),
        key=lambda item: (not item.in_genesys, item.mention.kind == BREEDING_LINE, -len(item.stated), -len(item.papers)),
    )


def keep_stated(evidence: dict[str, CodeEvidence]) -> int:
    """Keep only papers stating the trait, and codes with at least one; return the papers dropped."""
    dropped = 0
    for key, item in list(evidence.items()):
        before = len(item.papers)
        item.keep_stated()
        dropped += before - len(item.papers)
        if not item.papers:
            del evidence[key]
    return dropped


def evidence_counts(items: Iterable[Any]) -> dict[str, int]:
    """Accession-paper pairs per evidence label, strongest first."""
    counts: dict[str, int] = {}
    for item in items:
        for paper in item.papers.values():
            counts[paper.evidence] = counts.get(paper.evidence, 0) + 1
    return dict(sorted(counts.items(), key=lambda pair: -RANK.get(pair[0], 0)))


def _record_summary(record: dict[str, Any]) -> dict[str, Any]:
    """Fields of a Genesys record worth showing to the user."""
    return {
        "accession_number": record.get("ACCENUMB"),
        "institute": record.get("INSTCODE"),
        "doi": record.get("DOI"),
        "name": record.get("ACCENAME"),
        "taxon": record.get("TAXONNAME"),
        "origin": record.get("ORIGCTYNAME") or record.get("ORIGCTY"),
    }
