"""Full-text helpers: turn GROBID XML or PDF bytes into plain text.

Sources, in order of preference (see ``skills/literature_search``):

1. OpenAlex content endpoint, GROBID TEI XML (structured, tables included).
2. OpenAlex content endpoint, cached PDF.
3. The publisher/repository PDF link of the best open-access copy, downloaded
   with :class:`PdfDownloader` (a separate client that never sends the
   OpenAlex API key to third-party hosts).

Bibliographies are dropped: codes in cited titles are not materials of the paper.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from core.logger import get_logger

logger = get_logger(__name__)

TEI_NS = "{http://www.tei-c.org/ns/1.0}"
# Largest PDF downloaded from a publisher (bytes).
MAX_PDF_BYTES = 25 * 1024 * 1024
# Pages read from a PDF (materials and tables come early; appendices are long).
MAX_PDF_PAGES = 60
# Headings that open the bibliography of a paper.
_REFERENCES_HEADING = re.compile(
    r"\n\s*(references|literature cited|bibliography|referencias|referências|références)\s*\n", re.IGNORECASE
)


def grobid_to_text(xml: bytes | str) -> str:
    """Extract the readable text of a GROBID TEI document.

    Keeps the abstract and the body (sections, figure and table captions, table
    cells); skips the header metadata and the bibliography (``<back>``).

    Args:
        xml: TEI XML as returned by ``content.openalex.org/works/<id>.grobid-xml``.

    Returns:
        Plain text (empty when the document cannot be parsed).
    """
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        logger.warning("Unreadable GROBID XML: %s", exc)
        return ""

    parts: list[str] = []

    # The abstract sits in the header; the body holds sections, figures and tables.
    for path in (f".//{TEI_NS}profileDesc/{TEI_NS}abstract", f".//{TEI_NS}text/{TEI_NS}body"):
        for element in root.iterfind(path):
            parts.append(" ".join(element.itertext()))

    return _squash(" ".join(parts))


def pdf_to_text(data: bytes, max_pages: int = MAX_PDF_PAGES) -> str:
    """Extract the text of a PDF and drop its bibliography.

    Args:
        data: PDF bytes.
        max_pages: Pages read at most.

    Returns:
        Plain text (empty when the PDF cannot be read).
    """
    from pypdf import PdfReader  # Imported lazily: only deep searches need it.

    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages[:max_pages]]
    except Exception as exc:  # noqa: BLE001 - pypdf raises many error types on broken files
        logger.warning("Unreadable PDF: %s", exc)
        return ""

    return _squash(strip_references("\n".join(pages)))


def strip_references(text: str) -> str:
    """Cut the bibliography that closes a paper.

    Only a references heading found in the second half of the text is used, so
    a table of contents or an early mention does not truncate the paper.

    Args:
        text: Full text with line breaks.

    Returns:
        The text before the bibliography.
    """
    matches = list(_REFERENCES_HEADING.finditer(text))

    # The last heading in the second half of the document opens the bibliography.
    if matches and matches[-1].start() > len(text) / 2:
        return text[: matches[-1].start()]

    return text


def _squash(text: str) -> str:
    """Collapse whitespace and re-join words hyphenated across lines."""
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    return " ".join(text.split())


class PdfDownloader:
    """Download open-access PDFs from publishers and repositories.

    A dedicated ``httpx`` client is used on purpose: it carries no OpenAlex key.
    """

    def __init__(
        self,
        *,
        timeout: float = 30.0,
        mailto: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Create the downloader.

        Args:
            timeout: Request timeout in seconds.
            mailto: Contact email added to the User-Agent (polite crawling).
            transport: Optional ``httpx`` transport (tests).
        """
        contact = f"; mailto:{mailto}" if mailto else ""
        self._http = httpx.Client(
            timeout=timeout,
            transport=transport,
            follow_redirects=True,
            headers={
                "User-Agent": f"Mozilla/5.0 (compatible; SubsettingAgent/1.0{contact})",
                "Accept": "application/pdf,*/*;q=0.8",
            },
        )

    def download(self, url: str) -> bytes | None:
        """Fetch a PDF.

        Args:
            url: Direct PDF link.

        Returns:
            The PDF bytes, or ``None`` when the link fails, is blocked, is too
            large or does not return a PDF (many publishers answer with HTML).
        """
        try:
            with self._http.stream("GET", url) as response:
                if response.status_code != 200:
                    logger.info("PDF link answered HTTP %s: %s", response.status_code, url)
                    return None

                chunks: list[bytes] = []
                size = 0

                # Stream so that oversized files are abandoned early.
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > MAX_PDF_BYTES:
                        logger.info("PDF larger than %s bytes skipped: %s", MAX_PDF_BYTES, url)
                        return None
                    chunks.append(chunk)
        except httpx.HTTPError as exc:
            logger.info("PDF download failed (%s): %s", type(exc).__name__, url)
            return None

        data = b"".join(chunks)

        # Landing pages and captchas come back as HTML with status 200.
        if not data.startswith(b"%PDF-"):
            logger.info("Link did not return a PDF: %s", url)
            return None

        return data

    def close(self) -> None:
        """Release the HTTP connection pool."""
        self._http.close()

    def __enter__(self) -> PdfDownloader:
        """Support ``with PdfDownloader() as downloader``."""
        return self

    def __exit__(self, *_: Any) -> None:
        """Close the downloader when leaving the ``with`` block."""
        self.close()
