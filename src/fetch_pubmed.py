"""
Fetch rice and wheat plant disease abstracts and exact annual publication counts
from the official NCBI PubMed E-utilities REST API (esearch + efetch).

Design highlights:
- Excludes clinical/human noise (celiac disease, wheat allergy, gluten, cholera).
- Pulls exact population counts per year (2000-2025) for unbiased volume trends.
- Pulls stratified abstracts per year so topic modeling & method share trends
  have balanced temporal coverage rather than recency-only truncation.
"""

from __future__ import annotations

import argparse
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests
from tqdm import tqdm

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# Exclude human clinical articles (celiac, gluten, allergy, cholera rice-water)
NOISE_EXCLUSION = (
    'NOT ("celiac disease"[Title/Abstract] OR "coeliac disease"[Title/Abstract] '
    'OR "wheat allergy"[Title/Abstract] OR "gluten"[Title/Abstract] '
    'OR "cholera"[Title/Abstract] OR "rice-water"[Title/Abstract] '
    'OR "asthma"[Title/Abstract] OR "allergic"[Title/Abstract])'
)

RICE_TERMS = '(rice[Title/Abstract] OR "Oryza sativa"[Title/Abstract])'
WHEAT_TERMS = '(wheat[Title/Abstract] OR "Triticum aestivum"[Title/Abstract] OR "Triticum durum"[Title/Abstract])'

DISEASE_TERMS = (
    '("plant disease"[Title/Abstract] OR "leaf disease"[Title/Abstract] '
    'OR "rice blast"[Title/Abstract] OR "wheat blast"[Title/Abstract] '
    'OR "Magnaporthe oryzae"[Title/Abstract] OR "Pyricularia oryzae"[Title/Abstract] '
    'OR "bacterial blight"[Title/Abstract] OR "bacterial leaf blight"[Title/Abstract] '
    'OR "Xanthomonas oryzae"[Title/Abstract] OR "sheath blight"[Title/Abstract] '
    'OR "Rhizoctonia solani"[Title/Abstract] OR "brown spot"[Title/Abstract] '
    'OR "Bipolaris oryzae"[Title/Abstract] OR "bakanae"[Title/Abstract] '
    'OR "false smut"[Title/Abstract] OR "tungro"[Title/Abstract] '
    'OR "Fusarium head blight"[Title/Abstract] OR "Fusarium graminearum"[Title/Abstract] '
    'OR "stripe rust"[Title/Abstract] OR "yellow rust"[Title/Abstract] '
    'OR "leaf rust"[Title/Abstract] OR "stem rust"[Title/Abstract] '
    'OR "Puccinia striiformis"[Title/Abstract] OR "Puccinia triticina"[Title/Abstract] '
    'OR "Puccinia graminis"[Title/Abstract] OR "powdery mildew"[Title/Abstract] '
    'OR "Blumeria graminis"[Title/Abstract] OR "Zymoseptoria tritici"[Title/Abstract] '
    'OR "Septoria tritici"[Title/Abstract] OR "spot blotch"[Title/Abstract] '
    'OR "tan spot"[Title/Abstract] OR "disease resistance"[Title/Abstract] '
    'OR "fungal pathogen"[Title/Abstract] OR "plant pathogen"[Title/Abstract])'
)

COMBINED_QUERY = f"(({RICE_TERMS} OR {WHEAT_TERMS}) AND {DISEASE_TERMS}) {NOISE_EXCLUSION}"
RICE_QUERY = f"({RICE_TERMS} AND {DISEASE_TERMS}) {NOISE_EXCLUSION}"
WHEAT_QUERY = f"({WHEAT_TERMS} AND {DISEASE_TERMS}) {NOISE_EXCLUSION}"


def _build_params(extra: Dict[str, str]) -> Dict[str, str]:
    params = {
        "db": "pubmed",
        "tool": "rice_wheat_disease_nlp",
        "email": os.environ.get("NCBI_EMAIL", "asiksaujournalist@gmail.com"),
    }
    api_key = os.environ.get("NCBI_API_KEY")
    if api_key:
        params["api_key"] = api_key
    params.update(extra)
    return params


def _sleep_polite() -> None:
    # NCBI allows 3 req/sec without API key, 10 req/sec with key
    delay = 0.12 if os.environ.get("NCBI_API_KEY") else 0.36
    time.sleep(delay)


def esearch_count(session: requests.Session, query: str, year: int) -> int:
    term = f'({query}) AND ("{year}/01/01"[PDAT] : "{year}/12/31"[PDAT])'
    params = _build_params({"term": term, "rettype": "count", "retmode": "json"})
    for attempt in range(4):
        try:
            resp = session.get(f"{EUTILS_BASE}/esearch.fcgi", params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return int(data["esearchresult"]["count"])
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return 0


def esearch_pmids(
    session: requests.Session, query: str, year: int, retmax: int = 200
) -> List[str]:
    term = f'({query}) AND ("{year}/01/01"[PDAT] : "{year}/12/31"[PDAT])'
    params = _build_params(
        {
            "term": term,
            "retmax": str(retmax),
            "sort": "relevance",
            "retmode": "json",
        }
    )
    for attempt in range(4):
        try:
            resp = session.get(f"{EUTILS_BASE}/esearch.fcgi", params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return data["esearchresult"].get("idlist", [])
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return []


def _get_text(elem: Optional[ET.Element]) -> str:
    if elem is None:
        return ""
    return "".join(elem.itertext()).strip()


def parse_pubmed_xml(xml_text: str) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return records

    for article in root.findall(".//PubmedArticle"):
        pmid = _get_text(article.find(".//MedlineCitation/PMID"))
        title = _get_text(article.find(".//ArticleTitle"))

        # Concatenate structured abstract sections
        abs_parts = []
        for ab in article.findall(".//Abstract/AbstractText"):
            label = ab.attrib.get("Label")
            txt = _get_text(ab)
            if txt:
                abs_parts.append(f"{label}: {txt}" if label else txt)
        abstract = " ".join(abs_parts).strip()

        # Skip entries without abstract (needed for NLP/topic modeling)
        if not abstract or len(abstract) < 60:
            continue

        # Publication year
        year_txt = _get_text(article.find(".//Journal/JournalIssue/PubDate/Year"))
        if not year_txt:
            medline_date = _get_text(
                article.find(".//Journal/JournalIssue/PubDate/MedlineDate")
            )
            year_txt = medline_date[:4] if medline_date and medline_date[:4].isdigit() else ""
        if not year_txt:
            year_txt = _get_text(article.find(".//ArticleDate/Year"))
        year = int(year_txt) if year_txt.isdigit() else None

        journal = _get_text(article.find(".//Journal/Title"))
        journal_iso = _get_text(article.find(".//Journal/ISOAbbreviation"))

        # Author affiliations
        affiliations: List[str] = []
        for aff in article.findall(".//AuthorList/Author/AffiliationInfo/Affiliation"):
            t = _get_text(aff)
            if t and t not in affiliations:
                affiliations.append(t)
        first_affiliation = affiliations[0] if affiliations else ""
        all_affiliations = " | ".join(affiliations[:10])

        # MeSH terms & author keywords
        mesh_terms = [
            _get_text(m)
            for m in article.findall(".//MeshHeadingList/MeshHeading/DescriptorName")
            if _get_text(m)
        ]
        keywords = [
            _get_text(k)
            for k in article.findall(".//KeywordList/Keyword")
            if _get_text(k)
        ]

        # DOI
        doi = ""
        for aid in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
            if aid.attrib.get("IdType") == "doi":
                doi = _get_text(aid)
                break

        records.append(
            {
                "pmid": pmid,
                "year": year,
                "title": title,
                "abstract": abstract,
                "journal": journal,
                "journal_iso": journal_iso,
                "first_affiliation": first_affiliation,
                "all_affiliations": all_affiliations,
                "mesh_terms": "; ".join(mesh_terms),
                "keywords": "; ".join(keywords),
                "doi": doi,
            }
        )
    return records


def efetch_batch(session: requests.Session, pmids: List[str]) -> List[Dict[str, object]]:
    params = _build_params({"id": ",".join(pmids), "retmode": "xml"})
    for attempt in range(4):
        try:
            resp = session.post(f"{EUTILS_BASE}/efetch.fcgi", data=params, timeout=60)
            resp.raise_for_status()
            return parse_pubmed_xml(resp.text)
        except Exception:
            time.sleep(2.0 * (attempt + 1))
    return []


def fetch_pubmed_corpus(
    start_year: int = 2000,
    end_year: int = 2025,
    per_year: int = 220,
    batch_size: int = 200,
    out_dir: Path = Path("data/raw"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "rice-wheat-disease-pubmed-nlp/1.0"})

    print(f"[1/3] Fetching exact annual PubMed counts ({start_year}-{end_year})...")
    annual_rows = []
    for yr in tqdm(range(start_year, end_year + 1), desc="Annual counts"):
        c_comb = esearch_count(session, COMBINED_QUERY, yr)
        _sleep_polite()
        c_rice = esearch_count(session, RICE_QUERY, yr)
        _sleep_polite()
        c_wheat = esearch_count(session, WHEAT_QUERY, yr)
        _sleep_polite()
        annual_rows.append(
            {
                "year": yr,
                "combined_count": c_comb,
                "rice_count": c_rice,
                "wheat_count": c_wheat,
                "both_overlap_est": max(0, c_rice + c_wheat - c_comb),
            }
        )
    annual_df = pd.DataFrame(annual_rows)
    annual_path = out_dir / "pubmed_annual_counts.csv"
    annual_df.to_csv(annual_path, index=False)
    print(
        f"Saved exact annual counts to {annual_path} "
        f"(Total 2000-{end_year}: {annual_df['combined_count'].sum():,} papers)"
    )

    print(
        f"[2/3] Collecting stratified PMIDs (up to {per_year}/year, {start_year}-{end_year})..."
    )
    seen_pmids = set()
    all_pmids: List[str] = []
    for yr in tqdm(range(start_year, end_year + 1), desc="Searching PMIDs"):
        pmids = esearch_pmids(session, COMBINED_QUERY, yr, retmax=per_year)
        _sleep_polite()
        for p in pmids:
            if p not in seen_pmids:
                seen_pmids.add(p)
                all_pmids.append(p)

    print(f"Collected {len(all_pmids):,} unique PMIDs. Fetching full XML metadata...")
    print(f"[3/3] Downloading abstracts in batches of {batch_size}...")
    records: List[Dict[str, object]] = []
    for i in tqdm(range(0, len(all_pmids), batch_size), desc="Fetching XML"):
        batch = all_pmids[i : i + batch_size]
        records.extend(efetch_batch(session, batch))
        _sleep_polite()

    df = pd.DataFrame(records)
    df = df.drop_duplicates(subset=["pmid"]).dropna(subset=["year", "abstract"])
    df["year"] = df["year"].astype(int)
    df = df[(df["year"] >= start_year) & (df["year"] <= end_year)].reset_index(drop=True)

    abs_path = out_dir / "pubmed_abstracts.csv"
    df.to_csv(abs_path, index=False)
    print(f"Saved {len(df):,} cleaned PubMed abstracts to {abs_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch PubMed rice & wheat disease corpus.")
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--per-year", type=int, default=220)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    fetch_pubmed_corpus(
        start_year=args.start_year,
        end_year=args.end_year,
        per_year=args.per_year,
        batch_size=args.batch_size,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
