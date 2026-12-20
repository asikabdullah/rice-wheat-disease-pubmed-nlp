"""
Interactive Streamlit Dashboard for Rice & Wheat Disease Literature Mining
(PubMed NLP, Entity Extraction & NMF Topic Modeling).

All 5 tabs dynamically react to the sidebar filters (crop, year, topic, keyword).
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


@st.cache_data
def load_data():
    papers = pd.read_csv(DATA_PATH)
    annual = pd.read_csv(ANNUAL_PATH)
    topics = pd.read_csv(TOPICS_PATH)
    return papers, annual, topics


if not DATA_PATH.exists():
    st.error(
        "Processed dataset not found. Please run the pipeline first:\n"
        "`python src/run_pipeline.py`"
    )
    st.stop()

papers, annual, topics_meta = load_data()

DISEASE_COLS = [c for c in papers.columns if c.startswith("dis__")]
METHOD_COLS = [c for c in papers.columns if c.startswith("meth__")]

st.title("🌾 Rice & Wheat Disease Literature Mining (PubMed NLP)")
st.caption(
    "Explore 4,137 year-stratified PubMed abstracts (2000–2025) across 16 major diseases, "
    "10 research methods, and 12 unsupervised NMF topics. Every tab updates live with sidebar filters."
)

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.header("Filter Corpus")
yr_min, yr_max = int(papers["year"].min()), int(papers["year"].max())
year_range = st.sidebar.slider("Publication Year", yr_min, yr_max, (yr_min, yr_max))

crop_opts = ["Rice", "Wheat", "Both"]
selected_crops = st.sidebar.multiselect("Crop Focus", crop_opts, default=crop_opts)

topic_opts = sorted(papers["topic_label"].dropna().unique().tolist())
selected_topics = st.sidebar.multiselect(
    "NMF Topic (leave empty for all)", topic_opts, default=[]
)

disease_names = sorted([c.replace("dis__", "") for c in DISEASE_COLS])
selected_diseases = st.sidebar.multiselect(
    "Disease Filter (leave empty for all)", disease_names, default=[]
)

search_kw = st.sidebar.text_input(
    "Keyword Search (title / abstract)", "", placeholder="e.g. blast, CRISPR, UAV, Bangladesh"
)

# Apply filters
filtered = papers[
    (papers["year"].between(year_range[0], year_range[1]))
    & (papers["crop"].isin(selected_crops))
].copy()

if selected_topics:
    filtered = filtered[filtered["topic_label"].isin(selected_topics)]

if selected_diseases:
    d_cols = [f"dis__{d}" for d in selected_diseases if f"dis__{d}" in filtered.columns]
    if d_cols:
        filtered = filtered[filtered[d_cols].sum(axis=1) > 0]

if search_kw.strip():
    kw = search_kw.strip()
    mask = (
        filtered["title"].fillna("").str.contains(kw, case=False, regex=False)
        | filtered["abstract"].fillna("").str.contains(kw, case=False, regex=False)
        | filtered["all_countries"].fillna("").str.contains(kw, case=False, regex=False)
    )
    filtered = filtered[mask]

# ---------------------------------------------------------------------------
# Top KPIs
# ---------------------------------------------------------------------------
annual_f = annual[annual["year"].between(year_range[0], year_range[1])].copy()
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    f"PubMed Population ({year_range[0]}–{year_range[1]})",
    f"{int(annual_f['combined_count'].sum()):,}",
)
c2.metric("Matching Abstracts", f"{len(filtered):,}")
c3.metric(
    "Active NMF Topics",
    f"{filtered['topic_label'].nunique()} / {len(topics_meta)}",
)
c4.metric(
    "Intl. Collaborations",
    f"{filtered['is_international_collab'].mean() * 100:.1f}%" if len(filtered) else "0.0%",
)

if len(filtered) == 0:
    st.warning("No papers match your current filters. Try widening the year range, crops, or keyword.")
    st.stop()

# ---------------------------------------------------------------------------
# Helper aggregations on `filtered`
# ---------------------------------------------------------------------------
def compute_entity_summary(df_sub: pd.DataFrame, cols: list[str], prefix: str, label: str) -> pd.DataFrame:
    recent = df_sub[df_sub["year"] >= 2020]
    earlier = df_sub[(df_sub["year"] >= 2015) & (df_sub["year"] <= 2019)]
    rows = []
    n_all = len(df_sub)
    for col in cols:
        name = col.replace(prefix, "")
        total = int(df_sub[col].sum())
        share_all = (total / n_all * 100) if n_all else 0.0
        s_early = float(earlier[col].mean() * 100) if len(earlier) else 0.0
        s_recent = float(recent[col].mean() * 100) if len(recent) else 0.0
        rows.append(
            {
                label: name,
                "total_papers": total,
                "share_pct": round(share_all, 2),
                "share_2015_2019_pct": round(s_early, 2),
                "share_2020_2025_pct": round(s_recent, 2),
                "change_pp": round(s_recent - s_early, 2),
            }
        )
    return pd.DataFrame(rows).sort_values("total_papers", ascending=False)


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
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
    is_filtered_custom = (
        bool(selected_topics)
        or bool(selected_diseases)
        or bool(search_kw.strip())
        or set(selected_crops) != {"Rice", "Wheat", "Both"}
    )
    if is_filtered_custom:
        st.subheader("Filtered Corpus Publications by Year & Crop")
        yr_crop = (
            filtered.groupby(["year", "crop"])
            .size()
            .reset_index(name="papers")
            .sort_values("year")
        )
        fig_filt = px.bar(
            yr_crop,
            x="year",
            y="papers",
            color="crop",
            barmode="stack",
            labels={"papers": "Matching Abstracts", "year": "Year", "crop": "Crop"},
            color_discrete_map={"Rice": "#1b7837", "Wheat": "#d95f02", "Both": "#2b4c7e"},
        )
        st.plotly_chart(fig_filt, use_container_width=True)

    st.subheader(f"Exact Annual PubMed Population Counts ({year_range[0]}–{year_range[1]})")
    y_series = []
    if set(selected_crops) == {"Rice", "Wheat", "Both"}:
        y_series = ["combined_count", "rice_count", "wheat_count"]
    else:
        if "Rice" in selected_crops or "Both" in selected_crops:
            y_series.append("rice_count")
        if "Wheat" in selected_crops or "Both" in selected_crops:
            y_series.append("wheat_count")
    fig_ann = px.line(
        annual_f,
        x="year",
        y=y_series,
        labels={"value": "Indexed PubMed Articles", "year": "Year", "variable": "Series"},
        markers=True,
    )
    st.plotly_chart(fig_ann, use_container_width=True)

with tab2:
    dis_df = compute_entity_summary(filtered, DISEASE_COLS, "dis__", "disease")
    meth_df = compute_entity_summary(filtered, METHOD_COLS, "meth__", "method")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Top Diseases (Filtered Corpus)")
        top_dis = dis_df[dis_df["total_papers"] > 0].head(12).sort_values("total_papers")
        if len(top_dis):
            fig_d = px.bar(
                top_dis,
                x="total_papers",
                y="disease",
                color="change_pp",
                color_continuous_scale="RdYlGn",
                orientation="h",
                hover_data=["share_pct", "share_2015_2019_pct", "share_2020_2025_pct"],
                labels={"total_papers": "Matching Papers", "change_pp": "Shift (pp)", "disease": ""},
            )
            fig_d.update_layout(
                margin=dict(l=10, r=10, t=10, b=10),
                coloraxis_colorbar=dict(title="pp", thickness=12),
            )
            fig_d.update_yaxes(automargin=True)
            st.plotly_chart(fig_d, use_container_width=True)
        else:
            st.info("No tagged diseases in the current selection.")

    with col_b:
        st.subheader("Research Methods & Recent Shift")
        meth_plot = meth_df.sort_values("change_pp")
        fig_m = px.bar(
            meth_plot,
            x="change_pp",
            y="method",
            color="change_pp",
            color_continuous_scale="RdYlGn",
            orientation="h",
            hover_data=["total_papers", "share_pct", "share_2015_2019_pct", "share_2020_2025_pct"],
            labels={"change_pp": "Share Shift (pp)", "method": ""},
        )
        fig_m.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            coloraxis_colorbar=dict(title="pp", thickness=12),
        )
        fig_m.update_yaxes(automargin=True)
        st.plotly_chart(fig_m, use_container_width=True)

    st.subheader("Research White-Space Matrix: Disease × Method")
    active_dis = dis_df[dis_df["total_papers"] > 0].head(12)["disease"].tolist()
    if active_dis:
        mat_rows = []
        gap_rows = []
        for d in active_dis:
            sub_d = filtered[filtered[f"dis__{d}"] == 1]
            row = {"disease": d}
            for mcol in METHOD_COLS:
                mname = mcol.replace("meth__", "")
                cnt = int(sub_d[mcol].sum())
                row[mname] = cnt
                if len(sub_d) >= 30 and cnt <= 5:
                    gap_rows.append(
                        {
                            "Disease": d,
                            "Disease Total Papers": len(sub_d),
                            "Under-Studied Method": mname,
                            "Co-occurrence Papers": cnt,
                        }
                    )
            mat_rows.append(row)
        mat_df = pd.DataFrame(mat_rows).set_index("disease")
        fig_hm = px.imshow(
            mat_df,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="YlGnBu",
            labels=dict(x="Method", y="Disease", color="Papers"),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

        if gap_rows:
            with st.expander("🔍 Spotlight: High-Volume Diseases with Few Papers in Specific Methods (≤ 5 papers)"):
                st.dataframe(
                    pd.DataFrame(gap_rows).sort_values(
                        ["Co-occurrence Papers", "Disease Total Papers"],
                        ascending=[True, False],
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

with tab3:
    st.subheader("Unsupervised NMF Topics (k=12) — Filtered Breakdown")
    t_counts = (
        filtered.groupby("topic_label")
        .size()
        .reset_index(name="filtered_papers")
    )
    t_counts["filtered_share_pct"] = (t_counts["filtered_papers"] / len(filtered) * 100).round(2)
    t_merged = topics_meta.merge(t_counts, on="topic_label", how="left")
    t_merged["filtered_papers"] = t_merged["filtered_papers"].fillna(0).astype(int)
    t_merged["filtered_share_pct"] = t_merged["filtered_share_pct"].fillna(0.0)
    t_merged = t_merged.sort_values("filtered_papers", ascending=False)

    st.dataframe(
        t_merged[
            [
                "topic_label",
                "filtered_papers",
                "filtered_share_pct",
                "change_pp",
                "slope_pp_per_yr_2010_2025",
                "top_terms",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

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
    st.subheader("Top 15 Contributing Countries (Filtered Corpus)")
    # Explode all_countries dynamically from filtered
    c_records = []
    for _, r in filtered[["crop", "all_countries"]].iterrows():
        cs = str(r["all_countries"]) if pd.notna(r["all_countries"]) else ""
        if not cs.strip():
            continue
        for c in [x.strip() for x in cs.split(";") if x.strip()]:
            c_records.append(
                {
                    "country": c,
                    "rice": 1 if r["crop"] in ("Rice", "Both") else 0,
                    "wheat": 1 if r["crop"] in ("Wheat", "Both") else 0,
                    "total": 1,
                }
            )
    if c_records:
        cdf = (
            pd.DataFrame(c_records)
            .groupby("country", as_index=False)[["rice", "wheat", "total"]]
            .sum()
            .sort_values("total", ascending=False)
        )
        top15 = cdf.head(15).sort_values("total", ascending=True)
        fig_c = px.bar(
            top15,
            x=["rice", "wheat"],
            y="country",
            orientation="h",
            barmode="stack",
            labels={"value": "Paper Mentions", "country": "Country", "variable": "Crop"},
            color_discrete_map={"rice": "#1b7837", "wheat": "#d95f02"},
        )
        st.plotly_chart(fig_c, use_container_width=True)

        st.subheader("South Asia Spotlight (Filtered Corpus)")
        sa = cdf[cdf["country"].isin(["India", "Pakistan", "Bangladesh", "Nepal"])]
        if len(sa):
            st.dataframe(sa, use_container_width=True, hide_index=True)
        else:
            st.info("No South Asia papers in the current filter selection.")
    else:
        st.info("No country affiliation data available for the current selection.")

with tab5:
    st.subheader(f"Matching PubMed Abstracts ({len(filtered):,} papers)")
    show = (
        filtered[
            [
                "year",
                "crop",
                "topic_label",
                "diseases",
                "methods",
                "first_country",
                "title",
                "pmid",
            ]
        ]
        .sort_values("year", ascending=False)
        .head(200)
        .copy()
    )
    show["pubmed_url"] = "https://pubmed.ncbi.nlm.nih.gov/" + show["pmid"].astype(str) + "/"
    st.dataframe(
        show[["year", "crop", "topic_label", "diseases", "methods", "first_country", "title", "pubmed_url"]],
        column_config={
            "pubmed_url": st.column_config.LinkColumn(
                "PubMed Link", display_text="Open on PubMed ↗"
            )
        },
        use_container_width=True,
        hide_index=True,
    )

    csv_bytes = filtered[
        ["pmid", "year", "crop", "topic_label", "diseases", "methods", "first_country", "journal", "title", "abstract"]
    ].to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download filtered papers (CSV)",
        data=csv_bytes,
        file_name="pubmed_rice_wheat_filtered.csv",
        mime="text/csv",
    )
