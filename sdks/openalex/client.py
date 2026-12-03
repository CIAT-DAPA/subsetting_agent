"""HTTP client for the OpenAlex works and content endpoints.

``OPENALEX_API_URL`` is the full works endpoint
(``https://api.openalex.org/works``); searches are ``GET`` requests on it::

    GET /works?search=<text>&filter=<k:v,...>&sort=<field:dir>&per-page=<n>&select=<fields>

Full texts come from the content endpoint (``OPENALEX_CONTENT_URL``)::

    GET https://content.openalex.org/works/<W id>.grobid-xml   parsed full text (TEI XML)
    GET https://content.openalex.org/works/<W id>.pdf          cached PDF

The API key is sent as ``Authorization: Bearer <key>`` (accepted by OpenAlex and
kept out of request URLs). Every request is billed against the key's daily
budget (about $0.001 per search, $0.01 per full text); the remaining budget
reported by OpenAlex is kept in :attr:`OpenAlexClient.remaining_budget_usd`.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import httpx

from core.logger import get_logger
from sdks.openalex.errors import (
    OpenAlexAuthError,
    OpenAlexConnectionError,
    OpenAlexError,
    OpenAlexRequestError,
)
from sdks.openalex.models import WORK_FIELDS, Work, WorkSearchResult

if TYPE_CHECKING:  # pragma: no cover - type hints only
    from core.config import Settings

logger = get_logger(__name__)

DEFAULT_WORKS_URL = "https://api.openalex.org/works"
DEFAULT_CONTENT_URL = "https://content.openalex.org/works"
# Largest page OpenAlex serves.
MAX_PER_PAGE = 200
# Largest full-text download accepted (bytes).
MAX_CONTENT_BYTES = 30 * 1024 * 1024
# HTTP statuses retried with a back-off.
_RETRY_STATUSES = {429, 500, 502, 503, 504}
# Header carrying the remaining daily budget of the key.
_BUDGET_HEADER = "X-RateLimit-Remaining-USD"
# Public sort names -> OpenAlex sort expressions.
SORT_OPTIONS: dict[str, str] = {
    "relevance": "relevance_score:desc",
    "citations": "cited_by_count:desc",
    "recent": "publication_date:desc",
}
# Where the text query is matched.
SEARCH_SCOPES: tuple[str, ...] = ("all", "title_and_abstract", "title")
# Full-text formats served by the content endpoint.
CONTENT_FORMATS: tuple[str, ...] = ("grobid-xml", "pdf")


class OpenAlexClient:
    """Synchronous client for the OpenAlex works and content endpoints built on ``httpx``."""

    def __init__(
        self,
        works_url: str = DEFAULT_WORKS_URL,
        *,
        content_url: str = DEFAULT_CONTENT_URL,
        api_key: str | None = None,
        mailto: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Create the client.

        Args:
            works_url: Full URL of the works endpoint.
            content_url: Base URL of the full-text content endpoint.
            api_key: OpenAlex API key (optional for searches, required for full texts).
            mailto: Contact email sent with each search (optional).
            timeout: Request timeout in seconds.
            max_retries: Attempts for transient errors.
            transport: Optional ``httpx`` transport (tests).
        """
        self.works_url = works_url.rstrip("/")
        self.content_url = content_url.rstrip("/")
        self.mailto = (mailto or "").strip() or None
        self.max_retries = max(max_retries, 1)
        #: Remaining daily budget (USD) reported by the last response, when known.
        self.remaining_budget_usd: float | None = None

        headers = {"Accept": "application/json"}
        key = (api_key or "").strip()

        # The key travels in a header so it never appears in URLs or logs.
        if key:
            headers["Authorization"] = f"Bearer {key}"

        self.has_api_key = bool(key)
        self._http = httpx.Client(timeout=timeout, transport=transport, headers=headers, follow_redirects=True)

    # ------------------------------------------------------------ factory
    @classmethod
    def from_settings(cls, settings: Settings, **overrides: Any) -> OpenAlexClient:
        """Build a client from the application settings.

        Args:
            settings: Application settings (``OPENALEX_*`` variables).
            **overrides: Constructor overrides (``transport``, ``timeout``...).

        Returns:
            A configured client.

        Raises:
            OpenAlexError: If the works URL is missing.
        """
        # Without a URL there is nothing to call.
        if not settings.openalex_api_url:
            raise OpenAlexError("Configure OPENALEX_API_URL in .env.")

        kwargs: dict[str, Any] = {
            "content_url": settings.openalex_content_url or DEFAULT_CONTENT_URL,
            "api_key": settings.openalex_api_key,
            "mailto": settings.openalex_mailto,
            "timeout": settings.openalex_timeout,
        }
        kwargs.update(overrides)

        return cls(settings.openalex_api_url, **kwargs)

    # ---------------------------------------------------------- lifecycle
    def close(self) -> None:
        """Release the HTTP connection pool."""
        self._http.close()

    def __enter__(self) -> OpenAlexClient:
        """Support ``with OpenAlexClient(...) as client``."""
        return self

    def __exit__(self, *_: Any) -> None:
        """Close the client when leaving the ``with`` block."""
        self.close()

    # -------------------------------------------------------------- works
    def search_works(
        self,
        query: str,
        *,
        limit: int = 10,
        from_year: int | None = None,
        to_year: int | None = None,
        open_access_only: bool = False,
        work_type: str | None = None,
        sort: str = "relevance",
        scope: str = "all",
        filters: dict[str, Any] | None = None,
    ) -> WorkSearchResult:
        """Search published works related to a text query.

        Args:
            query: Keywords (English works best), e.g. ``"Phaseolus vulgaris drought tolerance"``.
            limit: Works to return (1-200; one page, one billed request).
            from_year: Earliest publication year (inclusive).
            to_year: Latest publication year (inclusive).
            open_access_only: Keep only open-access works.
            work_type: OpenAlex work type (``article``, ``review``, ``book-chapter``...).
            sort: ``relevance``, ``citations`` or ``recent``.
            scope: Where to match the query: ``all`` (title, abstract and full text),
                ``title_and_abstract`` or ``title``.
            filters: Extra raw OpenAlex filters, e.g. ``{"institutions.country_code": "CO"}``.

        Returns:
            The total number of matches and the works of the page.

        Raises:
            OpenAlexError: On invalid arguments.
            OpenAlexAuthError: If the API key is rejected.
            OpenAlexRequestError: On other non-2xx statuses.
            OpenAlexConnectionError: When the API cannot be reached.
        """
        text = (query or "").strip()

        # An empty query would return the whole OpenAlex corpus.
        if not text:
            raise OpenAlexError("The search query is empty.")

        if sort not in SORT_OPTIONS:
            raise OpenAlexError(f"Unknown sort '{sort}'. Use one of: {', '.join(SORT_OPTIONS)}.")

        if scope not in SEARCH_SCOPES:
            raise OpenAlexError(f"Unknown scope '{scope}'. Use one of: {', '.join(SEARCH_SCOPES)}.")

        if from_year and to_year and from_year > to_year:
            raise OpenAlexError(f"from_year ({from_year}) is after to_year ({to_year}).")

        per_page = min(max(int(limit), 1), MAX_PER_PAGE)
        filter_parts: list[str] = []

        # Scoped searches are filters; the plain ``search`` parameter covers everything.
        if scope != "all":
            filter_parts.append(f"{scope}.search:{self._clean_filter_value(text)}")

        if from_year:
            filter_parts.append(f"from_publication_date:{int(from_year)}-01-01")

        if to_year:
            filter_parts.append(f"to_publication_date:{int(to_year)}-12-31")

        if open_access_only:
            filter_parts.append("open_access.is_oa:true")

        if work_type:
            filter_parts.append(f"type:{work_type.strip().lower()}")

        for key, value in (filters or {}).items():
            filter_parts.append(f"{key}:{value}")

        params: dict[str, Any] = {
            "per-page": per_page,
            "sort": SORT_OPTIONS[sort],
            "select": ",".join(WORK_FIELDS),
        }

        if scope == "all":
            params["search"] = text

        if filter_parts:
            params["filter"] = ",".join(filter_parts)

        if self.mailto:
            params["mailto"] = self.mailto

        response = self._get(self.works_url, params=params)

        try:
            payload = response.json()
        except ValueError as exc:
            raise OpenAlexRequestError(
                "OpenAlex returned a non-JSON body", status_code=response.status_code, body=response.text
            ) from exc

        works = [Work.from_api(item) for item in payload.get("results") or [] if item.get("id")]
        total = int((payload.get("meta") or {}).get("count") or 0)

        logger.info("OpenAlex search '%s': %s matches, %s returned", text, total, len(works))
        return WorkSearchResult(total=total, works=works)

    # ------------------------------------------------------------ content
    def get_content(self, work: Work | str, fmt: str = "grobid-xml") -> bytes | None:
        """Download the full text of a work from the OpenAlex content endpoint.

        Each download is billed (about $0.01) and needs an API key.

        Args:
            work: Work or OpenAlex id (``W...`` or ``https://openalex.org/W...``).
            fmt: ``grobid-xml`` (parsed TEI text) or ``pdf``.

        Returns:
            The raw bytes, or ``None`` when OpenAlex holds no such content (404).

        Raises:
            OpenAlexError: On an unknown format, a missing key or an oversized file.
            OpenAlexAuthError: If the API key is rejected.
            OpenAlexRequestError: On other non-2xx statuses.
            OpenAlexConnectionError: When the API cannot be reached.
        """
        if fmt not in CONTENT_FORMATS:
            raise OpenAlexError(f"Unknown content format '{fmt}'. Use one of: {', '.join(CONTENT_FORMATS)}.")

        # The content endpoint refuses anonymous requests.
        if not self.has_api_key:
            raise OpenAlexError("Full texts need an OpenAlex API key (OPENALEX_API_KEY).")

        work_id = work.short_id if isinstance(work, Work) else str(work).rstrip("/").rsplit("/", 1)[-1]
        response = self._get(f"{self.content_url}/{work_id}.{fmt}", allow_404=True)

        if response.status_code == 404:
            return None

        if len(response.content) > MAX_CONTENT_BYTES:
            raise OpenAlexError(f"The full text of {work_id} is larger than {MAX_CONTENT_BYTES // (1024 * 1024)} MB.")

        logger.info("OpenAlex content %s.%s: %s KB", work_id, fmt, len(response.content) // 1024)
        return response.content

    # --------------------------------------------------------- internals
    @staticmethod
    def _clean_filter_value(value: str) -> str:
        """Remove characters that split OpenAlex filter expressions (``,`` and ``|``)."""
        return " ".join(value.replace(",", " ").replace("|", " ").split())

    def _get(self, url: str, *, params: dict[str, Any] | None = None, allow_404: bool = False) -> httpx.Response:
        """Send a GET request with retries, budget tracking and error mapping.

        Args:
            url: Absolute URL.
            params: Query parameters.
            allow_404: Return 404 responses instead of raising.

        Returns:
            The successful (or allowed 404) response.

        Raises:
            OpenAlexAuthError: When the API key is rejected.
            OpenAlexRequestError: On other non-2xx statuses.
            OpenAlexConnectionError: When the API cannot be reached.
        """
        last_error: OpenAlexError | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._http.get(url, params=params)
            except httpx.HTTPError as exc:
                last_error = OpenAlexConnectionError(f"Could not reach OpenAlex: {type(exc).__name__}")
                logger.warning("OpenAlex request failed (attempt %s/%s): %s", attempt, self.max_retries, type(exc).__name__)
                self._sleep_backoff(attempt)
                continue

            self._track_budget(response)

            # A rejected key is permanent: retrying would fail the same way.
            if response.status_code in (401, 403):
                raise OpenAlexAuthError(
                    f"OpenAlex rejected the API key (HTTP {response.status_code}): "
                    f"{self._error_message(response)}. Check OPENALEX_API_KEY in .env."
                )

            if response.status_code == 404 and allow_404:
                return response

            # Rate limits and server problems are retried.
            if response.status_code in _RETRY_STATUSES:
                last_error = OpenAlexRequestError(
                    f"OpenAlex answered HTTP {response.status_code}: {self._error_message(response)}",
                    status_code=response.status_code,
                    body=response.text,
                )
                logger.warning("OpenAlex transient error %s (attempt %s/%s)", response.status_code, attempt, self.max_retries)
                self._sleep_backoff(attempt, response.headers.get("Retry-After"))
                continue

            # Other client errors (bad filter, bad sort...) are reported as they are.
            if response.status_code >= 400:
                raise OpenAlexRequestError(
                    f"OpenAlex answered HTTP {response.status_code}: {self._error_message(response)}",
                    status_code=response.status_code,
                    body=response.text,
                )

            return response

        assert last_error is not None
        raise last_error

    def _track_budget(self, response: httpx.Response) -> None:
        """Remember the remaining daily budget reported by OpenAlex."""
        value = response.headers.get(_BUDGET_HEADER)

        if value is None:
            return

        try:
            self.remaining_budget_usd = float(value)
        except ValueError:
            pass

    @staticmethod
    def _error_message(response: httpx.Response) -> str:
        """Short error text from an OpenAlex error response (JSON ``message`` or raw body)."""
        try:
            data = response.json()
        except ValueError:
            return response.text[:300]

        # OpenAlex errors look like {"error": "...", "message": "..."}.
        if isinstance(data, dict):
            return str(data.get("message") or data.get("error") or data)[:300]

        return str(data)[:300]

    def _sleep_backoff(self, attempt: int, retry_after: str | None = None) -> None:
        """Pause before the next retry (no pause after the last attempt)."""
        if attempt >= self.max_retries:
            return

        delay = float(retry_after) if retry_after and retry_after.isdigit() else min(2 ** (attempt - 1), 10)
        time.sleep(delay)
