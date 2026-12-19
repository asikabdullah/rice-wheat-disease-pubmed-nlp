"""
End-to-end runner for the Rice & Wheat Disease PubMed Literature Mining pipeline.

Steps:
1. Fetch exact annual counts + stratified abstracts from NCBI PubMed API
2. Extract domain entities (crops, 16 diseases, 10 methods, countries)
3. Fit NMF & LDA topic models + compute temporal trends & 2D semantic projection
4. Generate 6 publication-quality 300-DPI figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

from extract_entities import enrich_corpus
from fetch_pubmed import fetch_pubmed_corpus
from topic_modeling import run_topic_modeling
from visualize import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full PubMed NLP pipeline.")
    parser.add_argument("--skip-fetch", action="store_true", help="Reuse cached PubMed CSVs.")
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--per-year", type=int, default=220)
    parser.add_argument("--n-topics", type=int, default=12)
    args = parser.parse_args()

    if not args.skip_fetch:
        fetch_pubmed_corpus(
            start_year=args.start_year,
            end_year=args.end_year,
            per_year=args.per_year,
            out_dir=Path("data/raw"),
        )
    enrich_corpus()
    run_topic_modeling(n_topics=args.n_topics)
    generate_all_figures()
    print("\nPipeline complete! Run `streamlit run app.py` to launch the interactive explorer.")


if __name__ == "__main__":
    main()
