"""Pydantic models of the OpenAlex ``/works`` responses."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# Authors listed by name before the list is shortened with "et al.".
MAX_AUTHORS = 3

# Fields requested from OpenAlex (``select``) to keep responses small.
WORK_FIELDS: tuple[str, ...] = (
    "id",
    "doi",
    "display_name",
    "publication_year",
    "type",
    "authorships",
    "primary_location",
    "cited_by_count",
    "open_access",
    "best_oa_location",
    "has_content",
    "abstract_inverted_index",
)


def rebuild_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    """Rebuild an abstract from the OpenAlex inverted index.

    OpenAlex does not ship plain abstracts; it sends ``{word: [positions]}``.

    Args:
        inverted_index: The ``abstract_inverted_index`` of a work.

    Returns:
        The abstract text, or ``None`` when the work has no abstract.
    """
    # Works without an abstract carry ``null`` or an empty index.
    if not inverted_index:
        return None

    positioned = [(position, word) for word, positions in inverted_index.items() for position in positions]
    positioned.sort()
    return " ".join(word for _, word in positioned)


class Work(BaseModel):
    """A published work (paper, book chapter, dataset...) returned by OpenAlex.

    Attributes:
        id: OpenAlex id (``https://openalex.org/W...``).
        doi: DOI as a URL (``https://doi.org/...``), when known.
        title: Title of the work.
        year: Publication year.
        type: Work type (``article``, ``review``, ``book-chapter``...).
        authors: Author names in authorship order.
        venue: Journal, repository or conference name.
        cited_by_count: Number of citing works.
        is_oa: Whether the work is open access.
        oa_url: Best open-access URL, when there is one.
        pdf_url: Direct PDF link of the best open-access copy, when known.
        has_fulltext: Whether OpenAlex serves the parsed full text (GROBID XML).
        has_pdf: Whether OpenAlex serves a cached PDF of the work.
        abstract: Plain-text abstract, when available.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    doi: str | None = None
    title: str | None = None
    year: int | None = None
    type: str | None = None
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    cited_by_count: int = 0
    is_oa: bool = False
    oa_url: str | None = None
    pdf_url: str | None = None
    has_fulltext: bool = False
    has_pdf: bool = False
    abstract: str | None = None

    @classmethod
    def from_api(cls, payload: dict[str, Any]) -> Work:
        """Build a work from one item of the ``results`` array.

        Args:
            payload: Raw work as returned by ``GET /works``.

        Returns:
            The parsed work.
        """
        authors = [
            name
            for authorship in payload.get("authorships") or []
            if (name := ((authorship or {}).get("author") or {}).get("display_name"))
        ]
        location = payload.get("primary_location") or {}
        source = location.get("source") or {}
        open_access = payload.get("open_access") or {}
        best_oa = payload.get("best_oa_location") or {}
        content = payload.get("has_content") or {}

        return cls(
            id=payload["id"],
            doi=payload.get("doi"),
            title=payload.get("display_name") or payload.get("title"),
            year=payload.get("publication_year"),
            type=payload.get("type"),
            authors=authors,
            venue=source.get("display_name"),
            cited_by_count=payload.get("cited_by_count") or 0,
            is_oa=bool(open_access.get("is_oa")),
            oa_url=open_access.get("oa_url"),
            pdf_url=best_oa.get("pdf_url"),
            has_fulltext=bool(content.get("grobid_xml")),
            has_pdf=bool(content.get("pdf")),
            abstract=rebuild_abstract(payload.get("abstract_inverted_index")),
        )

    @property
    def short_id(self) -> str:
        """OpenAlex key without the URL prefix (``W2253342872``)."""
        return self.id.rstrip("/").rsplit("/", 1)[-1]

    @property
    def can_read_fulltext(self) -> bool:
        """Whether some full-text source exists (OpenAlex content or a direct PDF link)."""
        return self.has_fulltext or self.has_pdf or bool(self.pdf_url)

    @property
    def link(self) -> str:
        """Best link to the work: the DOI, otherwise the OpenAlex page."""
        return self.doi or self.id

    def authors_short(self, limit: int = MAX_AUTHORS) -> str:
        """Author names shortened with "et al." after ``limit`` names.

        Args:
            limit: Names shown before "et al.".

        Returns:
            A comma separated string (empty when no author is known).
        """
        names = self.authors[:limit]
        suffix = " et al." if len(self.authors) > limit else ""
        return ", ".join(names) + suffix

    def summary(self, abstract_chars: int = 300) -> dict[str, Any]:
        """Compact, JSON-serialisable view used in tool results.

        Args:
            abstract_chars: Maximum abstract length (0 drops the abstract).

        Returns:
            A dictionary with the fields worth showing to a user.
        """
        abstract = self.abstract or ""

        # Long abstracts are cut to keep the model context small.
        if abstract_chars <= 0:
            abstract = ""
        elif len(abstract) > abstract_chars:
            abstract = abstract[:abstract_chars].rsplit(" ", 1)[0] + "..."

        return {
            "title": self.title,
            "year": self.year,
            "authors": self.authors_short(),
            "venue": self.venue,
            "type": self.type,
            "cited_by_count": self.cited_by_count,
            "link": self.link,
            "open_access_url": self.oa_url,
            "abstract": abstract or None,
        }


class WorkSearchResult(BaseModel):
    """One page of a ``GET /works`` search.

    Attributes:
        total: Number of works matching the query in OpenAlex.
        works: Works of the returned page.
    """

    total: int = 0
    works: list[Work] = Field(default_factory=list)
