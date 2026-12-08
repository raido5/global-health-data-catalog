"""Minimal PubMed client (NCBI E-utilities efetch) to retrieve titles and abstracts.

Only the Python standard library + pandas are used, so no Biopython dependency.
NCBI allows 3 requests/second without an API key (10 with a key).
"""
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import pandas as pd

EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
TOOL_NAME = "lmic_dataset_classifier"


def _text(elem):
    """Return all text inside an XML element (handles inline tags such as <i>, <sup>)."""
    return "".join(elem.itertext()).strip() if elem is not None else ""


def _parse_article(article):
    """Extract PMID, title, abstract, year and publication types from one <PubmedArticle>."""
    citation = article.find("MedlineCitation")
    pmid = citation.findtext("PMID")
    art = citation.find("Article")

    # Structured abstracts have several <AbstractText Label="..."> sections: keep the labels.
    parts = []
    for section in art.findall("Abstract/AbstractText"):
        label = section.get("Label")
        body = _text(section)
        parts.append(f"{label}: {body}" if label else body)

    year = art.findtext("Journal/JournalIssue/PubDate/Year") or \
        (art.findtext("Journal/JournalIssue/PubDate/MedlineDate") or "")[:4]
    pub_types = [_text(p) for p in art.findall("PublicationTypeList/PublicationType")]

    return {
        "pmid": int(pmid),
        "title": _text(art.find("ArticleTitle")),
        "abstract": " ".join(parts),
        "year": pd.to_numeric(year, errors="coerce"),
        "pub_types": "; ".join(pub_types),
    }


def fetch_pubmed(pmids, batch_size=200, api_key=None, sleep=0.4, max_retries=3, verbose=True):
    """Fetch title/abstract metadata for a list of PMIDs, in batches.

    Returns a DataFrame with one row per PMID found (columns: pmid, title, abstract,
    year, pub_types). PMIDs not returned by PubMed are simply absent: check afterwards.
    """
    pmids = [str(p) for p in pmids]
    rows = []
    for start in range(0, len(pmids), batch_size):
        batch = pmids[start:start + batch_size]
        params = {"db": "pubmed", "id": ",".join(batch), "retmode": "xml", "tool": TOOL_NAME}
        if api_key:
            params["api_key"] = api_key
        data = urllib.parse.urlencode(params).encode()  # POST: no URL length limit

        for attempt in range(max_retries):
            try:
                with urllib.request.urlopen(EFETCH_URL, data=data, timeout=60) as resp:
                    root = ET.fromstring(resp.read())
                break
            except Exception as err:  # network error or truncated XML: back off and retry
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** (attempt + 1))
                if verbose:
                    print(f"  retry {attempt + 1} for batch starting at {start}: {err}")

        rows.extend(_parse_article(a) for a in root.findall("PubmedArticle"))
        if verbose:
            print(f"  fetched {min(start + batch_size, len(pmids))}/{len(pmids)}")
        time.sleep(sleep)

    return pd.DataFrame(rows, columns=["pmid", "title", "abstract", "year", "pub_types"])
