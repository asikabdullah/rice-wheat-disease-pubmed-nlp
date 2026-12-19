"""
Unsupervised Topic Modeling (NMF + LDA comparison) & Temporal Trend Analysis
on PubMed rice and wheat disease abstracts.

Outputs:
- data/processed/papers_with_topics.csv (enriched corpus + dominant topic + 2D semantic coords)
- outputs/tables/nmf_topics.csv (topics, auto-labels, top terms, growth metrics)
- outputs/tables/topic_trends_by_year.csv (annual share % per topic)
- outputs/tables/model_comparison.csv (NMF vs LDA coherence proxy & sparsity)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import linregress
from sklearn.decomposition import LatentDirichletAllocation, NMF, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer

DOMAIN_STOPWORDS = set(ENGLISH_STOP_WORDS).union(
    {
        "study",
        "studies",
        "results",
        "result",
        "showed",
        "shown",
        "using",
        "used",
        "use",
        "based",
        "however",
        "also",
        "may",
        "including",
        "different",
        "significant",
        "significantly",
        "analysis",
        "data",
        "method",
        "methods",
        "high",
        "low",
        "new",
        "two",
        "three",
        "one",
        "first",
        "well",
        "important",
        "major",
        "caused",
        "cause",
        "causes",
        "causing",
        "disease",
        "diseases",
        "plant",
        "plants",
        "crop",
        "crops",
        "rice",
        "wheat",
        "oryza",
        "sativa",
        "triticum",
        "aestivum",
        "pathogen",
        "pathogens",
        "infection",
        "infected",
        "resistance",
        "resistant",
        "susceptible",
        "strain",
        "strains",
        "isolate",
        "isolates",
        "level",
        "levels",
        "effect",
        "effects",
        "associated",
        "identified",
        "found",
        "observed",
        "compared",
        "respectively",
        "total",
        "among",
        "within",
        "across",
        "under",
        "via",
        "non",
        "fig",
        "et",
        "al",
        "background",
        "conclusion",
        "conclusions",
        "objective",
        "purpose",
        "abstract",
        "present",
        "provide",
        "provides",
        "provided",
        "demonstrated",
        "revealed",
        "indicated",
        "suggested",
        "suggesting",
        "furthermore",
        "moreover",
        "thus",
        "therefore",
        "whereas",
        "potential",
        "various",
        "novel",
        "specific",
        "known",
        "play",
        "role",
        "roles",
        "key",
        "essential",
        "critical",
        "mechanism",
        "mechanisms",
        "response",
        "responses",
        "control",
        "development",
        "growth",
        "production",
        "yield",
        "global",
        "worldwide",
        "food",
        "security",
        "grain",
        "leaf",
        "leaves",
    }
)


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\-\s]", " ", text)
    text = re.sub(r"\b\d+\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_umass_coherence(
    dtm_binary: np.ndarray, top_word_indices: List[List[int]]
) -> float:
    """Compute mean UMass topic coherence across topics (higher / closer to 0 is better)."""
    doc_freq = np.asarray(dtm_binary.sum(axis=0)).ravel()
    coherences = []
    for indices in top_word_indices:
        score = 0.0
        pairs = 0
        for i in range(1, len(indices)):
            for j in range(0, i):
                wi, wj = indices[i], indices[j]
                co_doc = int(
                    dtm_binary[:, wi].multiply(dtm_binary[:, wj]).sum()
                )
                score += np.log((co_doc + 1.0) / (doc_freq[wj] + 1.0))
                pairs += 1
        coherences.append(score / max(pairs, 1))
    return float(np.mean(coherences))


def auto_label_topic(top_terms: List[str], idx: int) -> str:
    joined = " ".join(top_terms).lower()
    rules = [
        (["sheath blight", "rhizoctonia", "solani", "sheath"], "Sheath Blight (R. solani)"),
        (["powdery mildew", "blumeria", "mildew"], "Powdery Mildew (B. graminis)"),
        (["stripe rust", "striiformis", "pst"], "Stripe / Yellow Rust (P. striiformis)"),
        (["stem rust", "ug99", "puccinia graminis", "pgt"], "Stem Rust & Ug99 Virulence"),
        (["triticina", "leaf rust", "puccinia triticina"], "Leaf Rust (P. triticina) Virulence"),
        (["septoria", "zymoseptoria", "blotch", "stb"], "Septoria & Foliar Blotch (Z. tritici)"),
        (["fusarium", "graminearum", "fhb", "mycotoxin", "don", "deoxynivalenol", "head blight"], "Fusarium Head Blight & Mycotoxins"),
        (["magnaporthe", "blast", "appressorium", "pyricularia"], "Rice Blast Biology & Pathogenicity"),
        (["xanthomonas", "bacterial blight", "xoo", "pv oryzae"], "Bacterial Leaf Blight (X. oryzae)"),
        (["qtl", "gwas", "loci", "snp", "mapping", "markers", "chromosome"], "QTL Mapping & Resistance Breeding"),
        (["crispr", "editing", "cas9", "transgenic"], "Gene Editing & Transgenic Immunity"),
        (["deep learning", "cnn", "classification", "neural", "uav", "remote"], "AI, Computer Vision & Remote Sensing"),
        (["antifungal", "fungicide", "azoxystrobin", "triazole", "compounds", "inhibition"], "Antifungal Compounds & Chemical Control"),
        (["bacillus", "trichoderma", "biocontrol", "pseudomonas", "rhizosphere", "microbiome"], "Biocontrol & Beneficial Microbiomes"),
        (["expression", "transcriptome", "protein", "defense", "genes", "transcription", "salicylic"], "Defense Signaling & Transcriptomics"),
        (["virus", "viral", "tungro", "mosaic", "vector"], "Viral Diseases & Insect Vectors"),
        (["climate", "temperature", "weather", "forecast", "epidemic"], "Epidemiology & Climate Risk"),
    ]
    for keywords, label in rules:
        if any(k in joined for k in keywords):
            return label
    pretty = ", ".join(t.title() for t in top_terms[:3])
    return f"Topic {idx + 1}: {pretty}"


def deduplicate_labels(labels: List[str]) -> List[str]:
    counts: Dict[str, int] = {}
    out = []
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
        if counts[lbl] == 1:
            out.append(lbl)
        else:
            out.append(f"{lbl} ({counts[lbl]})")
    return out


def run_topic_modeling(
    in_path: Path = Path("data/processed/papers_enriched.csv"),
    out_path: Path = Path("data/processed/papers_with_topics.csv"),
    tables_dir: Path = Path("outputs/tables"),
    n_topics: int = 12,
    random_state: int = 42,
) -> pd.DataFrame:
    tables_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(in_path)
    df["clean_text"] = (df["title"].fillna("") + " " + df["abstract"].fillna("")).apply(
        clean_text
    )

    print(f"Vectorizing {len(df):,} abstracts (TF-IDF unigrams + bigrams)...")
    tfidf = TfidfVectorizer(
        max_features=8000,
        min_df=8,
        max_df=0.55,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words=list(DOMAIN_STOPWORDS),
    )
    X_tfidf = tfidf.fit_transform(df["clean_text"])
    feature_names = (
        tfidf.get_feature_names_out()
        if hasattr(tfidf, "get_feature_names_out")
        else np.array(tfidf.get_feature_names())
    )

    # Binary DTM (CSC for fast column slicing in UMass coherence)
    count_vec = CountVectorizer(vocabulary=tfidf.vocabulary_, binary=True)
    X_bin = count_vec.fit_transform(df["clean_text"]).tocsc()

    print(f"Fitting NMF (k={n_topics})...")
    nmf = NMF(
        n_components=n_topics,
        init="nndsvda",
        random_state=random_state,
        max_iter=400,
        l1_ratio=0.15,
    )
    W_nmf = nmf.fit_transform(X_tfidf)
    H_nmf = nmf.components_

    nmf_top_idx = [np.argsort(H_nmf[k])[::-1][:10].tolist() for k in range(n_topics)]
    nmf_coherence = compute_umass_coherence(X_bin, nmf_top_idx)

    # Fit LDA on count matrix for principled model comparison
    print(f"Fitting LDA (k={n_topics}) for comparison...")
    count_full = CountVectorizer(vocabulary=tfidf.vocabulary_)
    X_counts = count_full.fit_transform(df["clean_text"])
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=random_state,
        learning_method="online",
        max_iter=15,
        n_jobs=1,
    )
    W_lda = lda.fit_transform(X_counts)
    H_lda = lda.components_
    lda_top_idx = [np.argsort(H_lda[k])[::-1][:10].tolist() for k in range(n_topics)]
    lda_coherence = compute_umass_coherence(X_bin, lda_top_idx)

    # Diversity: fraction of unique words across top-10 terms of all topics
    nmf_div = len({i for row in nmf_top_idx for i in row}) / (n_topics * 10)
    lda_div = len({i for row in lda_top_idx for i in row}) / (n_topics * 10)

    comp_df = pd.DataFrame(
        [
            {
                "model": "NMF (TF-IDF, nndsvda)",
                "n_topics": n_topics,
                "umass_coherence": round(nmf_coherence, 4),
                "topic_diversity_top10": round(nmf_div, 4),
                "selected": True,
            },
            {
                "model": "LDA (Count, batch VB)",
                "n_topics": n_topics,
                "umass_coherence": round(lda_coherence, 4),
                "topic_diversity_top10": round(lda_div, 4),
                "selected": False,
            },
        ]
    )
    comp_df.to_csv(tables_dir / "model_comparison.csv", index=False)
    print(comp_df.to_string(index=False))

    # Assign dominant NMF topic & normalized topic confidence
    row_sums = W_nmf.sum(axis=1, keepdims=True)
    W_norm = np.divide(W_nmf, np.where(row_sums == 0, 1.0, row_sums))
    dom_topic = np.argmax(W_norm, axis=1)
    dom_score = np.max(W_norm, axis=1)

    raw_labels = [
        auto_label_topic([feature_names[i] for i in nmf_top_idx[k]], k)
        for k in range(n_topics)
    ]
    topic_labels = deduplicate_labels(raw_labels)

    df["topic_id"] = dom_topic
    df["topic_label"] = [topic_labels[k] for k in dom_topic]
    df["topic_confidence"] = np.round(dom_score, 4)

    # 2D semantic projection via TruncatedSVD (fast, deterministic, reproducible)
    svd = TruncatedSVD(n_components=2, random_state=random_state)
    coords = svd.fit_transform(X_tfidf)
    df["svd_x"] = np.round(coords[:, 0], 5)
    df["svd_y"] = np.round(coords[:, 1], 5)

    # Drop temporary clean_text before saving CSV to keep size compact
    df.drop(columns=["clean_text"]).to_csv(out_path, index=False)

    # Compute annual topic shares & growth trajectories
    years = sorted(df["year"].unique())
    trend_rows = []
    for yr in years:
        sub = df[df["year"] == yr]
        n_yr = len(sub)
        for k in range(n_topics):
            cnt = int((sub["topic_id"] == k).sum())
            trend_rows.append(
                {
                    "year": yr,
                    "topic_id": k,
                    "topic_label": topic_labels[k],
                    "paper_count": cnt,
                    "share_pct": round(cnt / n_yr * 100, 3) if n_yr else 0.0,
                }
            )
    trends_df = pd.DataFrame(trend_rows)
    trends_df.to_csv(tables_dir / "topic_trends_by_year.csv", index=False)

    # Summarize each topic with growth metrics (2015-2019 vs 2020-2025 + linear slope 2010-2025)
    topic_rows = []
    for k in range(n_topics):
        t_sub = trends_df[trends_df["topic_id"] == k]
        s_early = float(
            t_sub[(t_sub["year"] >= 2015) & (t_sub["year"] <= 2019)]["share_pct"].mean()
        )
        s_recent = float(
            t_sub[(t_sub["year"] >= 2020) & (t_sub["year"] <= 2025)]["share_pct"].mean()
        )
        slope_sub = t_sub[t_sub["year"] >= 2010]
        slope, _, _, p_val, _ = linregress(slope_sub["year"], slope_sub["share_pct"])

        terms = [feature_names[i] for i in nmf_top_idx[k]]
        topic_rows.append(
            {
                "topic_id": k,
                "topic_label": topic_labels[k],
                "paper_count": int((df["topic_id"] == k).sum()),
                "share_all_pct": round((df["topic_id"] == k).mean() * 100, 2),
                "share_2015_2019_pct": round(s_early, 2),
                "share_2020_2025_pct": round(s_recent, 2),
                "change_pp": round(s_recent - s_early, 2),
                "slope_pp_per_yr_2010_2025": round(float(slope), 3),
                "trend_p_value": round(float(p_val), 4),
                "top_terms": ", ".join(terms),
            }
        )
    topics_df = pd.DataFrame(topic_rows).sort_values("change_pp", ascending=False)
    topics_df.to_csv(tables_dir / "nmf_topics.csv", index=False)
    print(f"Saved NMF topic model & trends -> {tables_dir / 'nmf_topics.csv'}")
    return df


if __name__ == "__main__":
    run_topic_modeling()
