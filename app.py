"""
Interactive Streamlit Dashboard for Rice & Wheat Disease Literature Mining
(PubMed NLP, Entity Extraction & NMF Topic Modeling).

Run: streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Rice & Wheat Disease Literature Miner",
    page_icon="🌾",
    layout="wide",
)

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data/processed/papers_with_topics.csv"
ANNUAL_PATH = ROOT / "data/raw/pubmed_annual_counts.csv"
TOPICS_PATH = ROOT / "outputs/tables/nmf_topics.csv"
DISEASE_PATH = ROOT / "outputs/tables/disease_summary.csv"
METHOD_PATH = ROOT / "outputs/tables/method_summary.csv"
MATRIX_PATH = ROOT / "outputs/tables/disease_x_method_matrix.csv"
COUNTRY_PATH = ROOT / "outputs/tables/country_summary.csv"


@st.cache_data
def load_data():
    papers = pd.read_csv(DATA_PATH)
    annual = pd.read_csv(ANNUAL_PATH)
    topics = pd.read_csv(TOPICS_PATH)
    diseases = pd.read_csv(DISEASE_PATH)
    methods = pd.read_csv(METHOD_PATH)
    matrix = pd.read_csv(MATRIX_PATH)
    countries = pd.read_csv(COUNTRY_PATH)
    return papers, annual, topics, diseases, methods, matrix, countries


if not DATA_PATH.exists():
    st.error(
        "Processed dataset not found. Please run the pipeline first:\n"
        "`python src/run_pipeline.py`"
    )
    st.stop()

papers, annual, topics, diseases, methods, matrix, countries = load_data()

st.title("🌾 Rice & Wheat Disease Literature Mining (PubMed NLP)")
st.caption(
    "Automated bibliometric analysis, domain entity extraction, and NMF topic modeling "
    "across PubMed plant pathology abstracts (2000–2025)."
)

# Sidebar filters
st.sidebar.header("Filter Corpus")
yr_min, yr_max = int(papers["year"].min()), int(papers["year"].max())
year_range = st.sidebar.slider("Publication Year", yr_min, yr_max, (yr_min, yr_max))
crop_opts = ["Rice", "Wheat", "Both"]
selected_crops = st.sidebar.multiselect("Crop Focus", crop_opts, default=crop_opts)
topic_opts = sorted(papers["topic_label"].dropna().unique().tolist())
selected_topics = st.sidebar.multiselect(
    "NMF Topic (leave empty for all)", topic_opts, default=[]
)
search_kw = st.sidebar.text_input("Keyword Search (title/abstract)", "")

filtered = papers[
    (papers["year"].between(year_range[0], year_range[1]))
    & (papers["crop"].isin(selected_crops))
].copy()
if selected_topics:
    filtered = filtered[filtered["topic_label"].isin(selected_topics)]
if search_kw.strip():
    kw = search_kw.strip()
    mask = filtered["title"].fillna("").str.contains(kw, case=False, regex=False) | filtered[
        "abstract"
    ].fillna("").str.contains(kw, case=False, regex=False)
    filtered = filtered[mask]

# Top KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric("PubMed Population (2000–2025)", f"{int(annual['combined_count'].sum()):,}")
c2.metric("Filtered Abstracts", f"{len(filtered):,}")
c3.metric("Discovered NMF Topics", f"{len(topics)}")
c4.metric(
    "Intl. Collaborations",
    f"{filtered['is_international_collab'].mean() * 100:.1f}%" if len(filtered) else "0%",
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📈 Publication Trends",
        "🧬 Diseases & Methods",
        "🧠 NMF Topic Explorer",
        "🌍 Country & South Asia",
        "🔎 Paper Search",
    ]
)

with tab1:
    st.subheader("Exact Annual PubMed Publications (2000–2025)")
    fig_ann = px.line(
        annual,
        x="year",
        y=["combined_count", "rice_count", "wheat_count"],
        labels={"value": "Indexed Articles", "year": "Year", "variable": "Series"},
        markers=True,
    )
    st.plotly_chart(fig_ann, use_container_width=True)

with tab2:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Top Diseases & Recent Shift")
        fig_d = px.bar(
            diseases.head(12).sort_values("total_papers"),
            x="total_papers",
            y="disease",
            color="change_pp",
            color_continuous_scale="RdYlGn",
            orientation="h",
            labels={"total_papers": "Papers", "change_pp": "Shift (pp)"},
        )
        st.plotly_chart(fig_d, use_container_width=True)
    with col_b:
        st.subheader("Fastest-Growing Methods (2020–2025 vs 2015–2019)")
        fig_m = px.bar(
            methods.sort_values("change_pp"),
            x="change_pp",
            y="method",
            color="change_pp",
            color_continuous_scale="RdYlGn",
            orientation="h",
            labels={"change_pp": "Share Change (pp)", "method": "Method"},
        )
        st.plotly_chart(fig_m, use_container_width=True)

    st.subheader("Research White-Space Matrix: Disease × Method")
    mat_idx = matrix.head(12).set_index("disease").drop(columns=["total_disease_papers"])
    fig_hm = px.imshow(
        mat_idx,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="YlGnBu",
        labels=dict(x="Method", y="Disease", color="Papers"),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

with tab3:
    st.subheader("Unsupervised NMF Topics (k=12) & Semantic Map")
    st.dataframe(
        topics[
            [
                "topic_label",
                "paper_count",
                "share_all_pct",
                "change_pp",
                "slope_pp_per_yr_2010_2025",
                "top_terms",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
    if len(filtered):
        sample_df = filtered.sample(min(len(filtered), 2000), random_state=42)
        fig_sc = px.scatter(
            sample_df,
            x="svd_x",
            y="svd_y",
            color="topic_label",
            hover_data=["year", "crop", "title", "first_country"],
            opacity=0.72,
            title="2D Semantic Projection (TruncatedSVD of TF-IDF Abstracts)",
        )
        st.plotly_chart(fig_sc, use_container_width=True)

with tab4:
    st.subheader("Top 15 Countries in Rice & Wheat Pathology")
    fig_c = px.bar(
        countries.head(15).sort_values("total_collaborations"),
        x=["rice_papers", "wheat_papers"],
        y="country",
        orientation="h",
        barmode="stack",
        labels={"value": "Paper Mentions", "country": "Country"},
    )
    st.plotly_chart(fig_c, use_container_width=True)

    st.subheader("South Asia Breakdown")
    sa = countries[countries["country"].isin(["India", "Pakistan", "Bangladesh", "Nepal"])]
    st.dataframe(sa, use_container_width=True, hide_index=True)

with tab5:
    st.subheader(f"Matching PubMed Abstracts ({len(filtered):,} papers)")
    show = filtered[
        ["year", "crop", "topic_label", "diseases", "methods", "first_country", "title", "pmid"]
    ].sort_values("year", ascending=False).head(100)
    show["pubmed_url"] = "https://pubmed.ncbi.nlm.nih.gov/" + show["pmid"].astype(str) + "/"
    st.dataframe(
        show,
        column_config={"pubmed_url": st.column_config.LinkColumn("PubMed")},
        use_container_width=True,
        hide_index=True,
    )
