"""
arXiv search - free, keyless fallback used when OpenAlex is unavailable.

API docs: https://info.arxiv.org/help/api/user-manual.html
Every arXiv paper has a free PDF, so results can always be loaded.
arXiv asks clients to keep to about one request every 3 seconds.
"""

import re
import xml.etree.ElementTree as ET

import requests

from .openalex import USER_AGENT, SearchUnavailable, Work

API_URL = "https://export.arxiv.org/api/query"
NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _text(el, path: str) -> str:
    node = el.find(path, NS)
    return re.sub(r"\s+", " ", node.text).strip() if node is not None and node.text else ""


def search_arxiv(query: str, n: int = 10) -> list[Work]:
    # all:word1 AND all:word2 ... => every word must appear (title, abstract, authors...)
    words = re.findall(r"\w+", query)
    if not words:
        return []
    params = {
        "search_query": " AND ".join(f"all:{w}" for w in words),
        "start": 0,
        "max_results": n,
        "sortBy": "relevance",
    }
    try:
        resp = requests.get(API_URL, params=params, timeout=30,
                            headers={"User-Agent": USER_AGENT})
    except requests.RequestException as e:
        raise SearchUnavailable(f"Could not reach arXiv: {e}") from e
    if resp.status_code != 200:
        raise SearchUnavailable(f"arXiv search failed ({resp.status_code}).")

    root = ET.fromstring(resp.content)
    works = []
    for entry in root.findall("atom:entry", NS):
        abs_url = _text(entry, "atom:id")                     # https://arxiv.org/abs/XXXX
        pdf_url = next((link.get("href") for link in entry.findall("atom:link", NS)
                        if link.get("title") == "pdf"), None)
        published = _text(entry, "atom:published")
        doi = _text(entry, "arxiv:doi")
        works.append(Work(
            openalex_id=abs_url,
            title=_text(entry, "atom:title") or "Untitled",
            year=int(published[:4]) if published[:4].isdigit() else None,
            authors=[_text(a, "atom:name") for a in entry.findall("atom:author", NS)],
            citations=None,
            doi=f"https://doi.org/{doi}" if doi else None,
            pdf_url=pdf_url,
            landing_url=abs_url,
            abstract=_text(entry, "atom:summary"),
            origin="arXiv",
        ))
    return works
