"""
OpenAlex integration - search 250M+ scholarly works and fetch open-access papers.

OpenAlex (https://openalex.org) is a free, open catalogue of research papers.
Without an API key, requests share a small free daily budget per IP address.
A free personal key (https://openalex.org/settings/api) raises it. Set it as
the OPENALEX_API_KEY environment variable or enter it in the app sidebar.

Flow used by the app:
    search_works("query") -> pick a Work -> fetch_pdf(work)  -> index the PDF
                                         -> (no free PDF?)  -> index the abstract
"""

import io
import os
import time
from dataclasses import dataclass

import requests


class SearchUnavailable(RuntimeError):
    """The search service is overloaded, paused or out of quota - try a fallback."""

API_URL = "https://api.openalex.org/works"
USER_AGENT = "ResearchPaperQA/1.0 (student RAG project)"
MAX_PDF_BYTES = 30 * 1024 * 1024   # refuse anything larger than 30 MB
TIMEOUT = 20                       # seconds

_FIELDS = ",".join([
    "id", "doi", "display_name", "publication_year", "cited_by_count",
    "authorships", "best_oa_location", "primary_location", "abstract_inverted_index",
])


@dataclass
class Work:
    openalex_id: str
    title: str
    year: int | None
    authors: list[str]
    citations: int | None   # None when the source (e.g. arXiv) doesn't report citations
    doi: str | None
    pdf_url: str | None
    landing_url: str | None
    abstract: str
    origin: str = "OpenAlex"

    @property
    def short_authors(self) -> str:
        if not self.authors:
            return "Unknown authors"
        return self.authors[0] + (" et al." if len(self.authors) > 1 else "")

    @property
    def safe_filename(self) -> str:
        stem = "".join(ch if ch.isalnum() else "_" for ch in self.title)[:60].strip("_")
        return f"{stem or 'paper'}.pdf"


def rebuild_abstract(inverted_index: dict | None) -> str:
    """OpenAlex stores abstracts as {word: [positions]}; turn it back into text."""
    if not inverted_index:
        return ""
    positions = [(pos, word) for word, poss in inverted_index.items() for pos in poss]
    return " ".join(word for _, word in sorted(positions))


def _to_work(item: dict) -> Work:
    oa = item.get("best_oa_location") or {}
    primary = item.get("primary_location") or {}
    return Work(
        openalex_id=item.get("id", ""),
        title=item.get("display_name") or "Untitled",
        year=item.get("publication_year"),
        authors=[
            a["author"]["display_name"]
            for a in item.get("authorships") or []
            if a.get("author", {}).get("display_name")
        ],
        citations=item.get("cited_by_count") or 0,
        doi=item.get("doi"),
        pdf_url=oa.get("pdf_url"),
        landing_url=oa.get("landing_page_url") or primary.get("landing_page_url"),
        abstract=rebuild_abstract(item.get("abstract_inverted_index")),
    )


SORT_OPTIONS = {
    "relevance": None,                        # OpenAlex default for searches
    "most cited": "cited_by_count:desc",
    "newest": "publication_date:desc",
}


def search_works(
    query: str,
    n: int = 10,
    open_access_only: bool = True,
    api_key: str | None = None,
    from_year: int | None = None,
    sort: str = "relevance",
) -> list[Work]:
    """Search OpenAlex works, e.g. the equivalent of
    /works?search=microplastics&filter=from_publication_date:2024-01-01&sort=cited_by_count:desc
    """
    filters = []
    if open_access_only:
        filters.append("open_access.is_oa:true")
    if from_year and 1000 <= int(from_year) <= 9999:   # ignore impossible years like "10"
        filters.append(f"from_publication_date:{int(from_year)}-01-01")
    params = {"per-page": n, "select": _FIELDS}
    if SORT_OPTIONS.get(sort):
        # `search=` also matches full text; when sorting by citations or date that
        # promotes famous papers that only mention the topic in passing. Match on
        # title + abstract instead so every result is actually about the topic.
        filters.insert(0, f"title_and_abstract.search:{query.replace(',', ' ')}")
    else:
        params["search"] = query   # relevance ranking
    if filters:
        params["filter"] = ",".join(filters)
    if SORT_OPTIONS.get(sort):
        params["sort"] = SORT_OPTIONS[sort]
    api_key = api_key or os.environ.get("OPENALEX_API_KEY")
    if api_key:
        params["api_key"] = api_key

    # OpenAlex returns 503/504 when its search cluster is overloaded (and may pause
    # keyless search entirely). Retry briefly, then let the caller fall back.
    resp = None
    for attempt in range(3):
        try:
            resp = requests.get(API_URL, params=params, timeout=TIMEOUT,
                                headers={"User-Agent": USER_AGENT})
        except requests.RequestException:
            resp = None
        if resp is not None and resp.status_code not in (500, 502, 503, 504):
            break
        if attempt < 2:
            time.sleep(2 * (attempt + 1))   # 2 s, then 4 s

    if resp is None:
        raise SearchUnavailable("Could not reach OpenAlex.")
    if resp.status_code == 429:
        raise SearchUnavailable("OpenAlex daily budget used up. Add a free API key "
                                "(openalex.org/settings/api) or try again tomorrow.")
    if resp.status_code >= 500:
        try:
            detail = resp.json().get("message", "")
        except ValueError:
            detail = ""
        raise SearchUnavailable(f"OpenAlex is temporarily unavailable ({resp.status_code}). "
                                f"{detail}".strip())
    if resp.status_code == 400:
        try:
            detail = resp.json().get("message") or resp.json().get("error", "")
        except ValueError:
            detail = ""
        raise ValueError(f"OpenAlex could not understand this search. {detail}".strip())
    resp.raise_for_status()
    return [_to_work(item) for item in resp.json().get("results", [])]


def fetch_pdf(work: Work) -> bytes | None:
    """Download the open-access PDF in memory. Returns None if it is unavailable,
    too large, or not actually a PDF (some links lead to HTML landing pages).
    The bytes are only ever parsed as text by pypdf, never executed."""
    if not work.pdf_url:
        return None
    try:
        with requests.get(work.pdf_url, stream=True, timeout=TIMEOUT,
                          headers={"User-Agent": USER_AGENT}) as resp:
            if resp.status_code != 200:
                return None
            buf = io.BytesIO()
            for block in resp.iter_content(64 * 1024):
                buf.write(block)
                if buf.tell() > MAX_PDF_BYTES:
                    return None
        data = buf.getvalue()
        return data if data.startswith(b"%PDF") else None
    except requests.RequestException:
        return None
