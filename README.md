# Rice & Wheat Disease Literature Mining (PubMed NLP & Topic Modeling)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rice-wheat-disease-pubmed-nlp.streamlit.app/)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Live Interactive Explorer:** [Launch the Streamlit Dashboard](https://rice-wheat-disease-pubmed-nlp.streamlit.app/) — filter 4,137 PubMed abstracts by crop, year, NMF topic, disease, or keyword, explore the 2D semantic map, and jump directly to PubMed papers.

An end-to-end **Natural Language Processing (NLP), Bibliometric Analytics, and Unsupervised Topic Modeling** pipeline analyzing **26 years (2000–2025)** of peer-reviewed plant pathology literature on **rice (*Oryza sativa*)** and **wheat (*Triticum aestivum*)** diseases from the **NCBI PubMed E-utilities API**.

Designed to quantify **which diseases, countries, and research methods are accelerating**, expose **research white-space gaps** (Disease × Method), and provide a reproducible evidence base for graduate plant pathology literature reviews.

---

## Key Quantitative Findings (2000–2025)

- **10.6× Publication Surge:** Exact PubMed population counts grew from **120 articles in 2000** to an all-time peak of **1,271 articles in 2025** (**14,557 total indexed articles** across 2000–2025), evenly balanced between rice and wheat pathology.
- **Fastest-Growing Diseases (2020–2025 vs. 2015–2019 share):**
  - **Stripe (Yellow) Rust (*Puccinia striiformis*):** **+5.58 percentage points** (+49.3% relative growth) — the single fastest-expanding research theme, corroborated by unsupervised NMF topic modeling (**+4.08 pp**, $p = 0.0011$).
  - **Leaf (Brown) Rust (*P. triticina*):** **+2.66 pp** (+36.5%).
  - **Sheath Blight (*Rhizoctonia solani*):** **+1.71 pp** (+30.9%).
  - **Wheat Blast (*Magnaporthe oryzae* Triticum):** **+1.08 pp** (**+66.1% relative growth**), driven by the post-2016 South Asia emergence.
  - **Brown Spot (*Bipolaris oryzae*):** **+113.3% relative growth**.
- **Methodological Shift & AI White Space:**
  - **Genomics, GWAS & QTL** remains the backbone (**24.0%** of all abstracts; up to **46.4%** of Stem Rust and **38.9%** of Leaf Rust papers).
  - **Transcriptomics & Multi-Omics** surged **+6.44 pp** (11.6% → 18.0%), **CRISPR & Gene Editing** jumped **+149.9%** (2.0% → 5.0%), **Epidemiology & Climate Modeling** grew **+53.8%**, and **Biocontrol & Microbiome** grew **+40.8%**.
  - **Deep Learning & Computer Vision** rose from **0.0% (2015–2019)** to **1.61% (2020–2025)** in PubMed-indexed plant pathology, while **Remote Sensing & UAV** rose **+166.6%** — revealing a major **translational white space** between computer-vision AI and core plant pathology journals.
- **Geographic Footprint & South Asia Spotlight:**
  - **China** leads globally (**1,369** collaborations; 539 in 2020–2025), followed by the **USA (886)**, **United Kingdom (252)**, **Japan (249)**, and **India (246)**.
  - **Bangladesh** ranks **#25 globally** (**32** PubMed collaborations; **22** first-author papers), with **59.4% of its entire 25-year PubMed output published in 2020–2025 (19 of 32 papers)** — and notably, **wheat pathology (23 papers) outpaces rice pathology (12 papers)** in Bangladesh's PubMed index, reflecting intense international collaboration on **wheat blast**.

---

## Visual Summary

### 1. Exact Annual PubMed Publication Volume (2000–2025)
![Annual PubMed Publication Trends](outputs/figures/01_publication_trends.png)

### 2. Major Diseases: Total Volume vs. Recent Momentum
![Top Diseases and Momentum](outputs/figures/02_top_diseases_trends.png)

### 3. Methodological Evolution (Genomics, Omics, CRISPR, AI, Biocontrol)
![Methodological Evolution](outputs/figures/03_methods_evolution.png)

### 4. Research Landscape & White-Space Gaps (Disease × Method Heatmap)
![Disease x Method Heatmap](outputs/figures/04_disease_x_method_heatmap.png)

### 5. Global & South Asian Geographic Contributions
![Country Contributions](outputs/figures/05_country_contributions.png)

### 6. Unsupervised NMF Topic Modeling (k = 12) & Temporal Trajectories
![NMF Topic Modeling Trends](outputs/figures/06_topic_modeling_trends.png)

---

## Methodology & NLP Architecture

1. **Unbiased Stratified Corpus Acquisition (`src/fetch_pubmed.py`):**
   - Queries the official NCBI E-utilities REST API (`esearch` + `efetch`) with domain-specific exclusions (`NOT celiac disease, wheat allergy, gluten, cholera`) to eliminate human-clinical false positives.
   - Pulls **exact annual population counts** (14,557 articles) separately from a **year-stratified sample of 4,137 cleaned full abstracts** (up to 180/year across 2000–2025) so temporal share comparisons are free of recency-truncation bias.
2. **Domain Entity Extraction (`src/extract_entities.py`):**
   - Extracts **crop focus** (Rice / Wheat / Both), **16 major fungal, bacterial, and viral diseases**, **10 methodological families**, and **39+ countries** (including agricultural research institutes such as BRRI, BARI, IRRI, CIMMYT, ICAR, and USDA-ARS).
3. **Topic Modeling & Model Selection (`src/topic_modeling.py`):**
   - Builds a domain-filtered TF-IDF matrix (unigrams + bigrams, sublinear TF, custom plant-pathology stopwords).
   - Benchmarks **NMF (`nndsvda`, `l1_ratio=0.15`)** against **LDA** at $k = 12$:

| Model | Topics ($k$) | UMass Coherence | Top-10 Topic Diversity | Selected |
|---|---:|---:|---:|:---:|
| **NMF (TF-IDF, nndsvda)** | 12 | `-1.9512` | **0.9250** (92.5% unique terms) | Yes |
| LDA (Count, online VB) | 12 | `-1.6940` | 0.8333 | No |

   - NMF was selected for significantly sharper, non-overlapping pathogen/method topic separation (92.5% top-term diversity), paired with **OLS linear trend regression (2010–2025)** and **2D TruncatedSVD semantic projection**.
4. **Interactive Explorer (`app.py`):**
   - A Streamlit + Plotly app to filter all 4,137 abstracts by crop, year, NMF topic, or keyword, inspect the 2D semantic map, and click directly into PubMed articles.

---

## Project Structure

```text
rice-wheat-disease-pubmed-nlp/
├── app.py                              # Interactive Streamlit literature explorer
├── requirements.txt                    # Python dependencies
├── src/
│   ├── fetch_pubmed.py                 # Live NCBI PubMed API fetcher (counts + XML abstracts)
│   ├── extract_entities.py             # Crop, disease, method & country NLP extraction
│   ├── topic_modeling.py               # TF-IDF + NMF vs LDA comparison + temporal slopes
│   ├── visualize.py                    # 6 publication-grade (300 DPI) matplotlib/seaborn figures
│   └── run_pipeline.py                 # One-command end-to-end runner
├── data/
│   ├── raw/
│   │   ├── pubmed_annual_counts.csv    # Exact annual PubMed counts (2000-2025)
│   │   └── pubmed_abstracts.csv        # 4,137 stratified PubMed abstracts
│   └── processed/
│       ├── papers_enriched.csv         # Entity-tagged corpus
│       └── papers_with_topics.csv      # Enriched corpus + NMF topic + 2D SVD coords
└── outputs/
    ├── figures/                        # 6 high-DPI figures (01 through 06)
    └── tables/                         # Summary CSVs (topics, diseases, methods, matrix, countries)
```

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full end-to-end pipeline (live PubMed fetch + NLP + topic modeling + charts)
python src/run_pipeline.py

# Or re-run NLP, topic modeling & charts using the cached PubMed dataset
python src/run_pipeline.py --skip-fetch

# 3. Launch the interactive Streamlit dashboard
streamlit run app.py
```

*(Optional: set `NCBI_API_KEY` as an environment variable for 3× faster PubMed API downloads.)*
