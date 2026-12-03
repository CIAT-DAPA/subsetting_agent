# OpenAlex SDK

Typed client for the [OpenAlex](https://openalex.org) **works** endpoint, used
to find published papers related to a user's request (crop, traits, climate
stress, region...).

## Configuration (`.env`)

| Variable | Meaning |
|----------|---------|
| `OPENALEX_API_URL` | Full URL of the works endpoint, `https://api.openalex.org/works`. The SDK calls it directly. |
| `OPENALEX_API_KEY` | API key, sent as `Authorization: Bearer <key>` (never in the URL). Without a key, requests share a small anonymous daily budget per IP. |
| `OPENALEX_MAILTO` | Contact email sent as `mailto=` (optional). |
| `OPENALEX_TIMEOUT` | Seconds (default 30). |

Each request is billed against the key's daily budget (about $0.001 per
search), so `search_works` fetches a single page.

## Endpoint used

`GET /works` with:

| Parameter | Built from |
|-----------|------------|
| `search` | `query` when `scope="all"` (title, abstract and full text) |
| `filter` | `title_and_abstract.search` / `title.search` (other scopes), `from_publication_date`, `to_publication_date`, `open_access.is_oa`, `type`, plus any raw `filters` |
| `sort` | `relevance` → `relevance_score:desc`, `citations` → `cited_by_count:desc`, `recent` → `publication_date:desc` |
| `per-page` | `limit` (1–200) |
| `select` | Only the fields parsed into `Work` |

Abstracts arrive as an inverted index (`{word: [positions]}`) and are rebuilt
into plain text.

## Usage

```python
from core.config import get_settings
from sdks.openalex import OpenAlexClient

with OpenAlexClient.from_settings(get_settings()) as client:
    result = client.search_works(
        "Phaseolus vulgaris drought tolerance",
        from_year=2015,
        sort="citations",
        limit=10,
    )

print(result.total)
for work in result.works:
    print(work.year, work.title, work.link)
    print(work.summary())  # compact dict for tool results
```

## Errors

`OpenAlexAuthError` (key rejected, 401/403), `OpenAlexRequestError` (other
non-2xx, e.g. an invalid filter), `OpenAlexConnectionError` (network/timeout),
all subclasses of `OpenAlexError`. 429 and 5xx answers are retried with
back-off (honouring `Retry-After`).
