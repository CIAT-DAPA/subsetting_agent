"""Manual smoke test of the OpenAlex SDK and the literature_search skill against the real APIs.

Not part of the pytest suite. Requires ``OPENALEX_API_KEY`` in ``.env`` (and the
Genesys settings for ``--discover`` / ``--accessions``, which check codes in
Genesys). Every command prints the remaining OpenAlex daily budget::

    uv run python scripts/openalex_smoke.py                       # key check (one search)
    uv run python scripts/openalex_smoke.py --search "Phaseolus vulgaris drought tolerance" --limit 5
    uv run python scripts/openalex_smoke.py --search "common bean anthracnose" --sort citations --oa
    uv run python scripts/openalex_smoke.py --content W3034738849 --format grobid-xml --genus Phaseolus
    uv run python scripts/openalex_smoke.py --discover "common bean anthracnose resistance" --genus Phaseolus
    uv run python scripts/openalex_smoke.py --discover "common bean anthracnose resistance" --deep --max-papers 5
    uv run python scripts/openalex_smoke.py --accessions G2333 "PI 207262" 10.18730/60FD2 --genus Phaseolus
    uv run python scripts/openalex_smoke.py --accessions G2333 G19833 --keywords drought
    uv run python scripts/openalex_smoke.py --accessions G2333 G122 --keywords anthracnose --stated-only
    uv run python scripts/openalex_smoke.py --discover "common bean anthracnose resistance" --all-mentions

Costs (OpenAlex daily budget $1): a search about $0.001, a full text about
$0.01. ``--deep`` reads up to ``--max-papers`` full texts.
"""

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

from core.config import get_settings  # noqa: E402
from core.logger import setup_logging  # noqa: E402
from core.session import SessionManager  # noqa: E402
from core.state import SessionState  # noqa: E402
from sdks.openalex import (  # noqa: E402
    SORT_OPTIONS,
    OpenAlexAuthError,
    OpenAlexClient,
    OpenAlexError,
    grobid_to_text,
    pdf_to_text,
)
from skills.literature_search.accession_codes import find_codes  # noqa: E402
from skills.literature_search.skill import LiteratureSearchSkill  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Define and parse the command line arguments."""
    parser = argparse.ArgumentParser(description="Smoke test for the OpenAlex SDK and literature_search.")
    parser.add_argument("--search", default=None, help="Search works with these keywords")
    parser.add_argument("--content", default=None, help="Download the full text of a work (OpenAlex id, e.g. W3034738849)")
    parser.add_argument("--discover", default=None, help="Run literature_search discover with these keywords")
    parser.add_argument("--accessions", nargs="*", default=None, help="Run literature_search accessions on these numbers/DOIs")
    # Options shared by several commands.
    parser.add_argument("--limit", type=int, default=5, help="--search: works to print")
    parser.add_argument("--sort", default="relevance", choices=list(SORT_OPTIONS), help="--search: order")
    parser.add_argument("--scope", default="title_and_abstract", choices=["all", "title_and_abstract", "title"],
                        help="--search: where the keywords are matched")
    parser.add_argument("--oa", action="store_true", help="Open-access works only")
    parser.add_argument("--from-year", type=int, default=None, help="Earliest publication year")
    parser.add_argument("--format", default="grobid-xml", choices=["grobid-xml", "pdf"], help="--content: format")
    parser.add_argument("--genus", default=None, help="Genus of the accessions (discover, accessions, content codes)")
    parser.add_argument("--deep", action="store_true", help="discover: read full texts; accessions: full-text index")
    parser.add_argument("--max-papers", type=int, default=5, help="discover --deep: full texts read")
    parser.add_argument("--keywords", default=None, help="accessions: topic words the papers must contain")
    evidence = parser.add_mutually_exclusive_group()
    evidence.add_argument("--stated-only", dest="only_trait", action="store_const", const=True, default=None,
                          help="Keep only papers stating the accession tolerant/resistant (only_trait_evidence)")
    evidence.add_argument("--all-mentions", dest="only_trait", action="store_const", const=False,
                          help="Keep every mention (only_trait_evidence=false)")
    return parser.parse_args()


def print_budget(client: OpenAlexClient | None) -> None:
    """Remaining OpenAlex daily budget reported by the last response."""
    budget = client.remaining_budget_usd if client else None
    print(f"\nOpenAlex budget remaining: {'unknown' if budget is None else f'${budget:.3f}'}")


def run_search(client: OpenAlexClient, args: argparse.Namespace, query: str) -> None:
    """Print the first works matching ``query``."""
    result = client.search_works(
        query, limit=args.limit, sort=args.sort, scope=args.scope,
        open_access_only=args.oa, from_year=args.from_year,
    )
    print(f"'{query}': {result.total} works (showing {len(result.works)})")

    for work in result.works:
        flags = ("OA " if work.is_oa else "") + ("fulltext " if work.has_fulltext else "") + ("pdf" if work.has_pdf else "")
        print(f"  {work.short_id}  {work.year}  {(work.title or '')[:90]}")
        print(f"      {work.authors_short()} | {work.venue} | cited {work.cited_by_count} | {flags.strip()} | {work.link}")


def run_content(client: OpenAlexClient, args: argparse.Namespace) -> None:
    """Download one full text, print its size, start and the accession codes it names."""
    data = client.get_content(args.content, args.format)

    if data is None:
        print(f"{args.content}: OpenAlex holds no {args.format} for this work.")
        return

    text = grobid_to_text(data) if args.format == "grobid-xml" else pdf_to_text(data)
    codes = list(dict.fromkeys(mention.code for mention in find_codes(text, args.genus)))
    print(f"{args.content} ({args.format}): {len(data)} bytes, {len(text)} characters of text")
    print(f"  starts: {' '.join(text[:300].split())}...")
    print(f"  codes found ({len(codes)}): {codes[:30]}")


def run_skill(args: argparse.Namespace, **arguments: Any) -> LiteratureSearchSkill:
    """Run literature_search in a throwaway session and print the main result fields."""
    skill = LiteratureSearchSkill()

    with tempfile.TemporaryDirectory() as folder:
        paths = SessionManager(Path(folder)).get_paths("smoke")
        result = skill.run(SessionState(session_id="smoke"), paths, **arguments)

    print(f"status: {result['status']}")
    print(f"message: {result['message'][:400]}")

    if result["status"] != "ok":
        return skill

    print(f"trait evidence: {result.get('trait_evidence')}")

    if result["action"] == "discover":
        print(f"genus: {result.get('genus_used_for_validation')} (from {result.get('genus_from')}), "
              f"papers scanned: {result.get('papers_scanned')}, full texts read: {result.get('fulltexts_read')} "
              f"{result.get('fulltext_sources') or ''}")
        print(f"codes found: {result.get('codes_found')}, in Genesys: {result.get('accessions_in_genesys')}")
        for item in result.get("accessions", []):
            record = item["genesys"][0] if item["genesys"] else {}
            paper = item["papers"][0] if item["papers"] else {}
            print(f"  {item['code']:<16} {record.get('institute', '')!s:<8} {str(record.get('taxon', ''))[:28]:<28} "
                  f"papers={item['papers_count']} stating={item['papers_stating_trait']} [{paper.get('evidence')}]")
            print(f"      {(paper.get('evidence_sentence') or paper.get('snippet') or '')[:160]}")
        unconfirmed = [item["code"] for item in result.get("unconfirmed_codes", [])]
        print(f"  unconfirmed: {unconfirmed}")
        print(f"  breeding lines: {result.get('breeding_lines')}")
    else:
        print(f"accessions searched: {result.get('accessions_searched')} (DOIs {result.get('dois_searched')}), "
              f"reported: {result.get('accessions_reported')}, papers: {result.get('papers_found')}, "
              f"requests: {result.get('requests')}")
        for item in result.get("reported", []):
            print(f"  {item['accession']:<16} papers={item['papers_count']} (verified {item['papers_verified_in_abstract']}, "
                  f"stating the trait {item['papers_stating_trait']})")
            for paper in item["papers"][:2]:
                print(f"      [{paper['found_in']}] [{paper['evidence']}] {paper.get('year')} {(paper.get('title') or '')[:80]}")
                if paper.get("evidence_sentence"):
                    print(f"          {paper['evidence_sentence'][:160]}")
        if result.get("not_searchable"):
            print(f"  not searchable: {result['not_searchable']}")

    return skill


def main() -> int:
    """Run the requested checks."""
    # Paper text has characters the Windows console cannot show.
    sys.stdout.reconfigure(errors="replace")
    load_dotenv()
    settings = get_settings()
    setup_logging(settings.log_level)
    args = parse_args()

    # The key is never printed: only whether it is set.
    print(f"OpenAlex works URL: {settings.openalex_api_url}")
    print(f"OpenAlex API key: {'set' if settings.openalex_api_key else 'MISSING (set OPENALEX_API_KEY in .env)'}")

    client = OpenAlexClient.from_settings(settings)

    try:
        if args.discover:
            skill = run_skill(args, action="discover", query=args.discover, genus=args.genus, deep=args.deep,
                              max_papers=args.max_papers, open_access_only=args.oa, from_year=args.from_year,
                              only_trait_evidence=args.only_trait)
            client = skill._client
        elif args.accessions is not None:
            if not args.accessions:
                print("Give at least one accession number or DOI after --accessions.")
                return 1
            skill = run_skill(args, action="accessions", accession_numbers=args.accessions, genus=args.genus,
                              query=args.keywords or "", deep=args.deep, open_access_only=args.oa,
                              from_year=args.from_year, only_trait_evidence=args.only_trait)
            client = skill._client
        elif args.content:
            run_content(client, args)
        else:
            # Without a command: one cheap search proves the URL and key work.
            run_search(client, args, args.search or "Phaseolus vulgaris drought tolerance")
    except OpenAlexAuthError as exc:
        print(f"OpenAlex rejected the API key: {exc}")
        return 1
    except OpenAlexError as exc:
        print(f"OpenAlex error: {exc}")
        return 1

    print_budget(client)
    return 0


if __name__ == "__main__":
    sys.exit(main())
