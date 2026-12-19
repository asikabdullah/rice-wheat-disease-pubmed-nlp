"""
Generate 6 publication-quality (300 DPI) figures for the Rice & Wheat Disease
PubMed NLP & Topic Modeling study.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Cohesive publication style
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

PALETTE = {
    "rice": "#1b7837",
    "wheat": "#d95f02",
    "combined": "#2b4c7e",
    "accent": "#7570b3",
    "pos": "#1a9850",
    "neg": "#d73027",
    "neutral": "#636363",
}


def fig01_publication_trends(annual_path: Path, out_dir: Path) -> None:
    df = pd.read_csv(annual_path)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))

    ax.fill_between(
        df["year"], df["combined_count"], alpha=0.12, color=PALETTE["combined"]
    )
    ax.plot(
        df["year"],
        df["combined_count"],
        color=PALETTE["combined"],
        linewidth=2.6,
        marker="o",
        markersize=4.5,
        label="Combined (Rice + Wheat)",
    )
    ax.plot(
        df["year"],
        df["rice_count"],
        color=PALETTE["rice"],
        linewidth=2.2,
        marker="s",
        markersize=4,
        label="Rice diseases",
    )
    ax.plot(
        df["year"],
        df["wheat_count"],
        color=PALETTE["wheat"],
        linewidth=2.2,
        marker="^",
        markersize=4.5,
        label="Wheat diseases",
    )

    total_papers = int(df["combined_count"].sum())
    peak_row = df.loc[df["combined_count"].idxmax()]
    ax.annotate(
        f"Peak: {int(peak_row['combined_count']):,} ({int(peak_row['year'])})",
        xy=(peak_row["year"], peak_row["combined_count"]),
        xytext=(peak_row["year"] - 8.2, peak_row["combined_count"] * 0.99),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2),
        fontsize=9.5,
        fontweight="bold",
        color="#222222",
    )

    ax.set_title(
        f"Annual PubMed Publications on Rice & Wheat Diseases ({df['year'].min()}–{df['year'].max()})\n"
        f"Exact PubMed Population Counts | Total = {total_papers:,} Articles",
        pad=12,
    )
    ax.set_xlabel("Publication Year")
    ax.set_ylabel("Number of Indexed Articles")
    ax.legend(frameon=True, facecolor="white", loc="upper left")
    ax.set_xlim(df["year"].min() - 0.4, df["year"].max() + 0.6)
    fig.tight_layout()
    fig.savefig(out_dir / "01_publication_trends.png", bbox_inches="tight")
    plt.close(fig)


def fig02_top_diseases_trends(disease_path: Path, out_dir: Path) -> None:
    df = pd.read_csv(disease_path)
    df = df[df["total_papers"] > 0].head(12).copy()
    df = df.sort_values("total_papers", ascending=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.5, 5.8), gridspec_kw={"width_ratios": [1.3, 1]}
    )

    bars = ax1.barh(df["disease"], df["total_papers"], color=PALETTE["combined"], alpha=0.88)
    for b, val in zip(bars, df["total_papers"]):
        ax1.text(
            val + max(df["total_papers"]) * 0.015,
            b.get_y() + b.get_height() / 2,
            f"{int(val):,}",
            va="center",
            fontsize=8.8,
            fontweight="bold",
        )
    ax1.set_title("Total Abstract Mentions (2000–2025)")
    ax1.set_xlabel("Number of Papers in Sampled Corpus")
    ax1.set_xlim(0, df["total_papers"].max() * 1.18)

    colors = [PALETTE["pos"] if v >= 0 else PALETTE["neg"] for v in df["change_pp"]]
    ax2.barh(df["disease"], df["change_pp"], color=colors, alpha=0.88)
    ax2.axvline(0, color="#333333", linewidth=1.0)
    for y_idx, val in enumerate(df["change_pp"]):
        offset = 0.08 if val >= 0 else -0.08
        ha = "left" if val >= 0 else "right"
        ax2.text(
            val + offset,
            y_idx,
            f"{val:+.2f} pp",
            va="center",
            ha=ha,
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_title("Recent Momentum (2020–2025 vs 2015–2019)")
    ax2.set_xlabel("Change in Corpus Share (Percentage Points)")
    ax2.set_yticklabels([])
    span = max(abs(df["change_pp"].min()), abs(df["change_pp"].max()), 1.0)
    ax2.set_xlim(-span * 1.35, span * 1.35)

    fig.suptitle(
        "Major Rice & Wheat Diseases in PubMed Literature: Volume vs. Recent Shift",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "02_top_diseases_trends.png", bbox_inches="tight")
    plt.close(fig)


def fig03_methods_evolution(papers_path: Path, method_path: Path, out_dir: Path) -> None:
    df = pd.read_csv(papers_path)
    msum = pd.read_csv(method_path)
    top_methods = [
        "Genomics, GWAS & QTL",
        "Transcriptomics & Multi-Omics",
        "Biocontrol & Microbiome",
        "Fungicide & Chemical Control",
        "Deep Learning & Computer Vision",
        "CRISPR & Gene Editing",
        "Remote Sensing & UAV",
        "Epidemiology & Climate Modeling",
    ]
    top_methods = [m for m in top_methods if f"meth__{m}" in df.columns]

    # 3-year rolling mean of annual % share for smooth trend lines
    yr_df = df.groupby("year")[[f"meth__{m}" for m in top_methods]].mean() * 100
    yr_smooth = yr_df.rolling(3, min_periods=1, center=True).mean()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.5), gridspec_kw={"width_ratios": [1.45, 1]}
    )
    cmap = sns.color_palette("tab10", len(top_methods))
    for m, col in zip(top_methods, cmap):
        ax1.plot(
            yr_smooth.index,
            yr_smooth[f"meth__{m}"],
            label=m,
            linewidth=2.1,
            color=col,
        )
    ax1.set_title("Methodological Share Over Time (3-Year Rolling Avg)")
    ax1.set_xlabel("Publication Year")
    ax1.set_ylabel("% of Annual Abstracts Mentioning Method")
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white")

    # Right panel: fastest growing methods (2020-2025 vs 2015-2019)
    m_sorted = msum.sort_values("change_pp", ascending=True)
    bar_colors = [PALETTE["pos"] if v >= 0 else PALETTE["neg"] for v in m_sorted["change_pp"]]
    ax2.barh(m_sorted["method"], m_sorted["change_pp"], color=bar_colors, alpha=0.88)
    ax2.axvline(0, color="#333333", linewidth=1.0)
    for idx, val in enumerate(m_sorted["change_pp"]):
        ha = "left" if val >= 0 else "right"
        off = 0.15 if val >= 0 else -0.15
        ax2.text(val + off, idx, f"{val:+.1f} pp", va="center", ha=ha, fontsize=8.4, fontweight="bold")
    ax2.set_title("Fastest-Growing Methods\n(2020–2025 vs 2015–2019)")
    ax2.set_xlabel("Change in Share (Percentage Points)")
    span = max(abs(m_sorted["change_pp"].min()), abs(m_sorted["change_pp"].max()), 1.0)
    ax2.set_xlim(-span * 1.35, span * 1.35)

    fig.suptitle(
        "Evolution of Research Methods in Rice & Wheat Pathology",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "03_methods_evolution.png", bbox_inches="tight")
    plt.close(fig)


def fig04_disease_method_heatmap(matrix_path: Path, out_dir: Path) -> None:
    df = pd.read_csv(matrix_path)
    df = df.head(12).set_index("disease")
    totals = df["total_disease_papers"]
    mat = df.drop(columns=["total_disease_papers"])

    # Normalize row-wise (% of each disease's papers using each method) to reveal gaps
    pct = mat.div(totals.replace(0, np.nan), axis=0) * 100
    pct = pct.fillna(0)

    short_cols = {
        "Deep Learning & Computer Vision": "Deep Learning\n& CV",
        "Classical Machine Learning": "Classical\nML",
        "Remote Sensing & UAV": "Remote Sensing\n& UAV",
        "Genomics, GWAS & QTL": "Genomics,\nGWAS & QTL",
        "CRISPR & Gene Editing": "CRISPR &\nEditing",
        "Transcriptomics & Multi-Omics": "Transcriptomics\n& Omics",
        "Biocontrol & Microbiome": "Biocontrol &\nMicrobiome",
        "Fungicide & Chemical Control": "Fungicides &\nChemical",
        "Epidemiology & Climate Modeling": "Epidemiology\n& Climate",
        "Molecular Diagnostics": "Molecular\nDiagnostics",
    }
    pct = pct.rename(columns=short_cols)

    fig, ax = plt.subplots(figsize=(12.2, 6.4))
    sns.heatmap(
        pct,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        linewidths=0.5,
        linecolor="#f0f0f0",
        cbar_kws={"label": "% of Disease Papers Using Method"},
        ax=ax,
    )
    ax.set_title(
        "Research Landscape & White-Space Gaps: Disease × Method Co-Occurrence (%)",
        pad=14,
    )
    ax.set_xlabel("Research Method / Technology")
    ax.set_ylabel("Major Rice & Wheat Disease")
    plt.xticks(rotation=25, ha="right", fontsize=8.8)
    plt.yticks(rotation=0, fontsize=9.2)
    fig.tight_layout()
    fig.savefig(out_dir / "04_disease_x_method_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def fig05_country_contributions(country_path: Path, out_dir: Path) -> None:
    df = pd.read_csv(country_path)
    top15 = df.head(15).sort_values("total_collaborations", ascending=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 5.8), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    y = np.arange(len(top15))
    ax1.barh(
        y,
        top15["rice_papers"],
        color=PALETTE["rice"],
        alpha=0.88,
        label="Rice papers",
    )
    ax1.barh(
        y,
        top15["wheat_papers"],
        left=top15["rice_papers"],
        color=PALETTE["wheat"],
        alpha=0.85,
        label="Wheat papers",
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels(top15["country"])
    ax1.set_title("Top 15 Contributing Countries (Rice vs. Wheat)")
    ax1.set_xlabel("Paper Mentions in Author Affiliations")
    ax1.legend(loc="lower right", frameon=True, facecolor="white")

    # Right panel: South Asia Spotlight
    sa_countries = ["India", "Pakistan", "Bangladesh", "Nepal"]
    sa = df[df["country"].isin(sa_countries)].sort_values(
        "total_collaborations", ascending=False
    )
    x = np.arange(len(sa))
    w = 0.36
    ax2.bar(
        x - w / 2,
        sa["rice_papers"],
        width=w,
        color=PALETTE["rice"],
        label="Rice",
    )
    ax2.bar(
        x + w / 2,
        sa["wheat_papers"],
        width=w,
        color=PALETTE["wheat"],
        label="Wheat",
    )
    for i, (_, r) in enumerate(sa.iterrows()):
        ax2.text(i - w / 2, r["rice_papers"] + 1, str(int(r["rice_papers"])), ha="center", fontsize=8.5, fontweight="bold")
        ax2.text(i + w / 2, r["wheat_papers"] + 1, str(int(r["wheat_papers"])), ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(sa["country"], fontweight="bold")
    ax2.set_title("South Asia Spotlight\n(Rice & Wheat Pathology Output)")
    ax2.set_ylabel("Papers in Sampled Corpus")
    ax2.legend(frameon=True, facecolor="white")

    fig.suptitle(
        "Global & South Asian Geographic Footprint in Rice and Wheat Disease Research",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "05_country_contributions.png", bbox_inches="tight")
    plt.close(fig)


def fig06_topic_modeling_trends(topics_path: Path, out_dir: Path) -> None:
    df = pd.read_csv(topics_path).sort_values("change_pp", ascending=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 6.0), gridspec_kw={"width_ratios": [1.1, 1.1]}
    )
    colors = [PALETTE["pos"] if v >= 0 else PALETTE["neg"] for v in df["change_pp"]]
    ax1.barh(df["topic_label"], df["change_pp"], color=colors, alpha=0.88)
    ax1.axvline(0, color="#333333", linewidth=1.0)
    for idx, val in enumerate(df["change_pp"]):
        ha = "left" if val >= 0 else "right"
        off = 0.08 if val >= 0 else -0.08
        ax1.text(val + off, idx, f"{val:+.2f} pp", va="center", ha=ha, fontsize=8.5, fontweight="bold")
    ax1.set_title("Emerging vs. Mature NMF Topics\n(Share Shift: 2020–2025 vs 2015–2019)")
    ax1.set_xlabel("Change in Corpus Share (Percentage Points)")
    span = max(abs(df["change_pp"].min()), abs(df["change_pp"].max()), 1.0)
    ax1.set_xlim(-span * 1.38, span * 1.38)

    bars = ax2.barh(df["topic_label"], df["paper_count"], color=PALETTE["accent"], alpha=0.85)
    for b, cnt, sh in zip(bars, df["paper_count"], df["share_all_pct"]):
        ax2.text(
            cnt + df["paper_count"].max() * 0.015,
            b.get_y() + b.get_height() / 2,
            f"{int(cnt):,} ({sh:.1f}%)",
            va="center",
            fontsize=8.3,
        )
    ax2.set_title("Total Corpus Volume by NMF Topic")
    ax2.set_xlabel("Assigned Papers")
    ax2.set_yticklabels([])
    ax2.set_xlim(0, df["paper_count"].max() * 1.28)

    fig.suptitle(
        "Unsupervised NMF Topic Modeling (k=12) on Rice & Wheat Disease Abstracts",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "06_topic_modeling_trends.png", bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path = Path("data/processed"),
    tables_dir: Path = Path("outputs/tables"),
    out_dir: Path = Path("outputs/figures"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig01_publication_trends(raw_dir / "pubmed_annual_counts.csv", out_dir)
    fig02_top_diseases_trends(tables_dir / "disease_summary.csv", out_dir)
    fig03_methods_evolution(
        processed_dir / "papers_with_topics.csv",
        tables_dir / "method_summary.csv",
        out_dir,
    )
    fig04_disease_method_heatmap(tables_dir / "disease_x_method_matrix.csv", out_dir)
    fig05_country_contributions(tables_dir / "country_summary.csv", out_dir)
    fig06_topic_modeling_trends(tables_dir / "nmf_topics.csv", out_dir)
    print(f"Generated 6 publication-ready figures in {out_dir}")


if __name__ == "__main__":
    generate_all_figures()
