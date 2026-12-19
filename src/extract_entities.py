"""
Domain-specific NLP entity extraction for rice and wheat plant pathology abstracts.

Extracts:
- Crop focus (Rice, Wheat, Both)
- 16 major fungal, bacterial, and viral diseases
- 10 methodological / technological families (Deep Learning, CRISPR, GWAS, UAV, etc.)
- Countries from author affiliation metadata (including agricultural institutes
  such as BRRI, BARI, IRRI, CIMMYT, ICAR, USDA-ARS).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Pattern

import pandas as pd

# ---------------------------------------------------------------------------
# 1. Crop detection patterns
# ---------------------------------------------------------------------------
RICE_RE = re.compile(r"\b(rice|oryza\s+sativa|paddy)\b", re.IGNORECASE)
WHEAT_RE = re.compile(
    r"\b(wheat|triticum\s+aestivum|triticum\s+durum|bread\s+wheat|durum\s+wheat)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 2. Plant disease / pathogen taxonomy (16 major diseases)
# ---------------------------------------------------------------------------
DISEASE_PATTERNS: Dict[str, Pattern[str]] = {
    "Rice Blast": re.compile(
        r"\b(rice\s+blast|magnaporthe\s+oryzae|pyricularia\s+oryzae|magnaporthe\s+grisea|leaf\s+blast|neck\s+blast)\b",
        re.IGNORECASE,
    ),
    "Wheat Blast": re.compile(
        r"\b(wheat\s+blast|magnaporthe\s+oryzae\s+triticum|moT\b|pyricularia\s+graminis-tritici)\b",
        re.IGNORECASE,
    ),
    "Bacterial Leaf Blight": re.compile(
        r"\b(bacterial\s+(leaf\s+)?blight|xanthomonas\s+oryzae\s+pv\.?\s*oryzae|xoo\b)\b",
        re.IGNORECASE,
    ),
    "Bacterial Leaf Streak": re.compile(
        r"\b(bacterial\s+leaf\s+streak|xanthomonas\s+oryzae\s+pv\.?\s*oryzicola|xoc\b)\b",
        re.IGNORECASE,
    ),
    "Sheath Blight": re.compile(
        r"\b(sheath\s+blight|rhizoctonia\s+solani)\b", re.IGNORECASE
    ),
    "Brown Spot": re.compile(
        r"\b(brown\s+spot|bipolaris\s+oryzae|cochliobolus\s+miyabeanus)\b", re.IGNORECASE
    ),
    "Bakanae": re.compile(
        r"\b(bakanae|fusarium\s+fujikuroi|gibberella\s+fujikuroi)\b", re.IGNORECASE
    ),
    "False Smut": re.compile(
        r"\b(false\s+smut|ustilaginoidea\s+virens|villosiclava\s+virens)\b", re.IGNORECASE
    ),
    "Rice Tungro": re.compile(r"\b(tungro|rts[bv]|rice\s+tungro)\b", re.IGNORECASE),
    "Fusarium Head Blight": re.compile(
        r"\b(fusarium\s+head\s+blight|fhb\b|fusarium\s+graminearum|deoxynivalenol|head\s+scab)\b",
        re.IGNORECASE,
    ),
    "Stripe (Yellow) Rust": re.compile(
        r"\b(stripe\s+rust|yellow\s+rust|puccinia\s+striiformis)\b", re.IGNORECASE
    ),
    "Leaf (Brown) Rust": re.compile(
        r"\b(leaf\s+rust|brown\s+rust|puccinia\s+triticina|puccinia\s+recondita)\b",
        re.IGNORECASE,
    ),
    "Stem (Black) Rust": re.compile(
        r"\b(stem\s+rust|black\s+rust|puccinia\s+graminis|ug99)\b", re.IGNORECASE
    ),
    "Powdery Mildew": re.compile(
        r"\b(powdery\s+mildew|blumeria\s+graminis)\b", re.IGNORECASE
    ),
    "Septoria Tritici Blotch": re.compile(
        r"\b(septoria\s+tritici|zymoseptoria\s+tritici|stb\b|mycosphaerella\s+graminicola)\b",
        re.IGNORECASE,
    ),
    "Spot Blotch / Tan Spot": re.compile(
        r"\b(spot\s+blotch|bipolaris\s+sorokiniana|tan\s+spot|pyrenophora\s+tritici-repentis)\b",
        re.IGNORECASE,
    ),
}

# ---------------------------------------------------------------------------
# 3. Research method / technology families (10 categories)
# ---------------------------------------------------------------------------
METHOD_PATTERNS: Dict[str, Pattern[str]] = {
    "Deep Learning & Computer Vision": re.compile(
        r"\b(deep\s+learning|convolutional\s+neural|cnn\b|resnet|vgg\d*|yolo\w*|vision\s+transformer|vit\b|u-net|unet|semantic\s+segmentation|transfer\s+learning|grad-cam|image\s+classification|object\s+detection|neural\s+network)\b",
        re.IGNORECASE,
    ),
    "Classical Machine Learning": re.compile(
        r"\b(machine\s+learning|random\s+forest|support\s+vector|svm\b|xgboost|lightgbm|gradient\s+boosting|decision\s+tree|k-nearest|naive\s+bayes|logistic\s+regression)\b",
        re.IGNORECASE,
    ),
    "Remote Sensing & UAV": re.compile(
        r"\b(remote\s+sensing|uav\b|unmanned\s+aerial|drone|hyperspectral|multispectral|sentinel-2|modis|landsat|ndvi|spectral\s+index|satellite\s+imagery|thermal\s+imaging)\b",
        re.IGNORECASE,
    ),
    "Genomics, GWAS & QTL": re.compile(
        r"\b(gwas\b|genome-wide\s+association|qtl\b|quantitative\s+trait\s+loc|marker-assisted|snp\b|whole-genome|genomic\s+selection|resistance\s+gene|r-gene|nlr\b|pangenome|haplotype)\b",
        re.IGNORECASE,
    ),
    "CRISPR & Gene Editing": re.compile(
        r"\b(crispr|cas9|cas12|genome\s+editing|gene\s+editing|talen|base\s+editing|prime\s+editing|knockout\s+mutant)\b",
        re.IGNORECASE,
    ),
    "Transcriptomics & Multi-Omics": re.compile(
        r"\b(rna-seq|transcriptom\w*|proteom\w*|metabolom\w*|differentially\s+expressed|deg[s]?\b|single-cell|multi-omics|gene\s+expression\s+profil)\b",
        re.IGNORECASE,
    ),
    "Biocontrol & Microbiome": re.compile(
        r"\b(biocontrol|biological\s+control|trichoderma|bacillus\s+\w+|pseudomonas\s+\w+|endophyt\w*|rhizosphere|microbiome|antagonistic\s+bacteria|pgpr\b|plant\s+growth-promoting)\b",
        re.IGNORECASE,
    ),
    "Fungicide & Chemical Control": re.compile(
        r"\b(fungicide|triazole|strobilurin|azoxystrobin|tebuconazole|propiconazole|carbendazim|tricyclazole|fungicide\s+resistance|ec50|chemical\s+control|nanoparticle)\b",
        re.IGNORECASE,
    ),
    "Epidemiology & Climate Modeling": re.compile(
        r"\b(epidemiolog\w*|climate\s+change|weather-based|forecasting\s+model|early\s+warning|disease\s+risk|audpc|spatiotemporal|temperature\s+and\s+humidity|disease\s+severity\s+index|simulation\s+model)\b",
        re.IGNORECASE,
    ),
    "Molecular Diagnostics": re.compile(
        r"\b(qpcr|real-time\s+pcr|rt-pcr|lamp\b|loop-mediated|elisa\b|biosensor|rapid\s+detection|lateral\s+flow|multiplex\s+pcr|recombinase\s+polymerase)\b",
        re.IGNORECASE,
    ),
}

# ---------------------------------------------------------------------------
# 4. Country extraction from affiliations
# ---------------------------------------------------------------------------
COUNTRY_PATTERNS: Dict[str, Pattern[str]] = {
    "China": re.compile(
        r"\b(china|p\.?r\.?\s*china|beijing|shanghai|nanjing|wuhan|hangzhou|guangzhou|sichuan|zhejiang|huazhong|fujian|yunnan|shandong|henan|hunan|jiangsu|caas)\b",
        re.IGNORECASE,
    ),
    "USA": re.compile(
        r"\b(usa|u\.s\.a\.|united\s+states|usda|california|texas|kansas|minnesota|illinois|iowa|new\s+york|north\s+dakota|washington\s+state|cornell|purdue|uc\s+davis|missouri|nebraska|oregon|ohio|indiana|florida|michigan|wisconsin)\b",
        re.IGNORECASE,
    ),
    "India": re.compile(
        r"\b(india|new\s+delhi|icar|iari|punjab\s+agricultural|tnau|hyderabad|bengaluru|bangalore|kolkata|karnataka|maharashtra|uttar\s+pradesh|tamil\s+nadu|odisha|assam|ludhiana)\b",
        re.IGNORECASE,
    ),
    "Japan": re.compile(
        r"\b(japan|tokyo|kyoto|tsukuba|osaka|nagoya|hokkaido|kyushu|naro|riken|niigata)\b",
        re.IGNORECASE,
    ),
    "United Kingdom": re.compile(
        r"\b(united\s+kingdom|u\.k\.|uk\b|england|scotland|wales|norwich|john\s+innes|rothamsted|cambridge|oxford|exeter|nottingham|bristol|edinburgh)\b",
        re.IGNORECASE,
    ),
    "Germany": re.compile(
        r"\b(germany|deutschland|berlin|munich|bonn|gottingen|hohenheim|jki|ipk\s+gatersleben|leibniz|max\s+planck|hamburg|stuttgart|kiel)\b",
        re.IGNORECASE,
    ),
    "Australia": re.compile(
        r"\b(australia|sydney|melbourne|brisbane|perth|adelaide|canberra|csiro|queensland|curtin|murdoch)\b",
        re.IGNORECASE,
    ),
    "Canada": re.compile(
        r"\b(canada|ontario|manitoba|saskatchewan|alberta|quebec|ottawa|winnipeg|saskatoon|guelph|mcgill|aafc)\b",
        re.IGNORECASE,
    ),
    "France": re.compile(
        r"\b(france|paris|montpellier|inrae|inra\b|cirad|toulouse|lyon|bordeaux|rennes|clermont)\b",
        re.IGNORECASE,
    ),
    "South Korea": re.compile(
        r"\b(south\s+korea|republic\s+of\s+korea|korea|seoul|suwon|daejeon|busan|chonnam|gyeongsang|rda\b)\b",
        re.IGNORECASE,
    ),
    "Pakistan": re.compile(
        r"\b(pakistan|islamabad|lahore|faisalabad|karachi|peshawar|narc\b|multan|rawalpindi)\b",
        re.IGNORECASE,
    ),
    "Bangladesh": re.compile(
        r"\b(bangladesh|dhaka|gazipur|mymensingh|brri|bari\b|sher-e-bangla|bangladesh\s+agricultural\s+university|bsmrau|sylhet|rajshahi|khulna)\b",
        re.IGNORECASE,
    ),
    "Philippines": re.compile(
        r"\b(philippines|los\s+banos|irri\b|international\s+rice\s+research\s+institute|manila|philrice)\b",
        re.IGNORECASE,
    ),
    "Mexico": re.compile(
        r"\b(mexico|cimmyt|texcoco|chapingu|el\s+batan|cdmx)\b", re.IGNORECASE
    ),
    "Brazil": re.compile(
        r"\b(brazil|brasil|embrapa|sao\s+paulo|vicosa|passo\s+fundo|parana|rio\s+grande)\b",
        re.IGNORECASE,
    ),
    "Italy": re.compile(
        r"\b(italy|italia|rome|bologna|milan|turin|naples|florence|padova|bari,\s*italy)\b",
        re.IGNORECASE,
    ),
    "Netherlands": re.compile(
        r"\b(netherlands|wageningen|utrecht|amsterdam|leiden)\b", re.IGNORECASE
    ),
    "Switzerland": re.compile(
        r"\b(switzerland|zurich|eth\s+zurich|basel|bern|agroscope)\b", re.IGNORECASE
    ),
    "Spain": re.compile(
        r"\b(spain|madrid|barcelona|valencia|cordoba|sevilla|zaragoza|csic)\b",
        re.IGNORECASE,
    ),
    "Iran": re.compile(
        r"\b(iran|tehran|shiraz|tabriz|isfahan|mashhad|karaj)\b", re.IGNORECASE
    ),
    "Egypt": re.compile(
        r"\b(egypt|cairo|giza|alexandria|mansoura|kafr\s+el-sheikh)\b", re.IGNORECASE
    ),
    "Turkey": re.compile(
        r"\b(turkey|turkiye|ankara|istanbul|izmir|konya|adana)\b", re.IGNORECASE
    ),
    "Denmark": re.compile(
        r"\b(denmark|aarhus|copenhagen|slagelse)\b", re.IGNORECASE
    ),
    "Sweden": re.compile(r"\b(sweden|uppsala|slu\b|lund|stockholm)\b", re.IGNORECASE),
    "Poland": re.compile(r"\b(poland|warsaw|poznan|krakow|wroclaw)\b", re.IGNORECASE),
    "Russia": re.compile(
        r"\b(russia|russian\s+federation|moscow|st\.?\s*petersburg|novosibirsk|krasnodar)\b",
        re.IGNORECASE,
    ),
    "Argentina": re.compile(
        r"\b(argentina|buenos\s+aires|inta\b|cordoba,\s*argentina|rosario)\b",
        re.IGNORECASE,
    ),
    "Ethiopia": re.compile(
        r"\b(ethiopia|addis\s+ababa|eiar\b|hawassa|jimma)\b", re.IGNORECASE
    ),
    "Kenya": re.compile(r"\b(kenya|nairobi|kalro|njoro)\b", re.IGNORECASE),
    "Nepal": re.compile(r"\b(nepal|kathmandu|narc,\s*nepal|chitwan|pokhara)\b", re.IGNORECASE),
    "Vietnam": re.compile(r"\b(vietnam|viet\s+nam|hanoi|ho\s+chi\s+minh|can\s+tho)\b", re.IGNORECASE),
    "Thailand": re.compile(r"\b(thailand|bangkok|kasetsart|chiang\s+mai)\b", re.IGNORECASE),
    "Indonesia": re.compile(r"\b(indonesia|bogor|jakarta|yogyakarta|bandung)\b", re.IGNORECASE),
    "Malaysia": re.compile(r"\b(malaysia|putra|kuala\s+lumpur|serdang|mardi)\b", re.IGNORECASE),
    "Saudi Arabia": re.compile(r"\b(saudi\s+arabia|riyadh|jeddah|king\s+saud|kaust)\b", re.IGNORECASE),
    "Belgium": re.compile(r"\b(belgium|ghent|leuven|louvain|gembloux)\b", re.IGNORECASE),
    "Austria": re.compile(r"\b(austria|vienna|tulln|boku)\b", re.IGNORECASE),
    "Czech Republic": re.compile(r"\b(czech\s+republic|czechia|prague|olomouc|brno)\b", re.IGNORECASE),
    "South Africa": re.compile(r"\b(south\s+africa|pretoria|stellenbosch|bloemfontein)\b", re.IGNORECASE),
}


def detect_crop(text: str) -> str:
    has_rice = bool(RICE_RE.search(text))
    has_wheat = bool(WHEAT_RE.search(text))
    if has_rice and has_wheat:
        return "Both"
    if has_rice:
        return "Rice"
    if has_wheat:
        return "Wheat"
    return "Other"


def match_patterns(text: str, patterns: Dict[str, Pattern[str]]) -> List[str]:
    return [name for name, pat in patterns.items() if pat.search(text)]


def detect_first_country(affiliation: str) -> str:
    if not affiliation or not isinstance(affiliation, str):
        return "Unknown"
    for country, pat in COUNTRY_PATTERNS.items():
        if pat.search(affiliation):
            return country
    return "Other/Unknown"


def detect_all_countries(affiliations: str) -> List[str]:
    if not affiliations or not isinstance(affiliations, str):
        return []
    return [c for c, pat in COUNTRY_PATTERNS.items() if pat.search(affiliations)]


def enrich_corpus(
    raw_path: Path = Path("data/raw/pubmed_abstracts.csv"),
    out_path: Path = Path("data/processed/papers_enriched.csv"),
    tables_dir: Path = Path("outputs/tables"),
) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    df["title"] = df["title"].fillna("")
    df["abstract"] = df["abstract"].fillna("")
    df["keywords"] = df["keywords"].fillna("")
    df["mesh_terms"] = df["mesh_terms"].fillna("")
    df["first_affiliation"] = df["first_affiliation"].fillna("")
    df["all_affiliations"] = df["all_affiliations"].fillna("")

    full_text = (
        df["title"] + " " + df["abstract"] + " " + df["keywords"] + " " + df["mesh_terms"]
    )

    df["crop"] = full_text.apply(detect_crop)
    # Keep only rice/wheat relevant articles
    df = df[df["crop"].isin(["Rice", "Wheat", "Both"])].reset_index(drop=True)
    full_text = (
        df["title"] + " " + df["abstract"] + " " + df["keywords"] + " " + df["mesh_terms"]
    )

    diseases_list = full_text.apply(lambda t: match_patterns(t, DISEASE_PATTERNS))
    methods_list = full_text.apply(lambda t: match_patterns(t, METHOD_PATTERNS))

    df["diseases"] = diseases_list.apply(lambda xs: "; ".join(xs))
    df["n_diseases"] = diseases_list.apply(len)
    df["methods"] = methods_list.apply(lambda xs: "; ".join(xs))
    df["n_methods"] = methods_list.apply(len)

    df["first_country"] = df["first_affiliation"].apply(detect_first_country)
    all_countries = df["all_affiliations"].apply(detect_all_countries)
    df["all_countries"] = all_countries.apply(lambda xs: "; ".join(xs))
    df["is_international_collab"] = all_countries.apply(lambda xs: len(xs) >= 2)

    # Create binary indicator columns for clean downstream analytics
    for d in DISEASE_PATTERNS:
        col = f"dis__{d}"
        df[col] = diseases_list.apply(lambda xs, name=d: int(name in xs))
    for m in METHOD_PATTERNS:
        col = f"meth__{m}"
        df[col] = methods_list.apply(lambda xs, name=m: int(name in xs))

    df.to_csv(out_path, index=False)

    # Save summary tables
    _save_summary_tables(df, tables_dir)
    print(f"Enriched {len(df):,} rice/wheat disease papers -> {out_path}")
    return df


def _save_summary_tables(df: pd.DataFrame, tables_dir: Path) -> None:
    recent = df[df["year"] >= 2020]
    earlier = df[(df["year"] >= 2015) & (df["year"] <= 2019)]

    # 1. Disease summary & growth
    d_rows = []
    for d in DISEASE_PATTERNS:
        col = f"dis__{d}"
        total = int(df[col].sum())
        share_earlier = float(earlier[col].mean() * 100) if len(earlier) else 0.0
        share_recent = float(recent[col].mean() * 100) if len(recent) else 0.0
        growth_pp = share_recent - share_earlier
        rel_growth = (
            ((share_recent - share_earlier) / share_earlier * 100)
            if share_earlier > 0.1
            else 0.0
        )
        d_rows.append(
            {
                "disease": d,
                "total_papers": total,
                "share_all_pct": round(total / len(df) * 100, 2),
                "share_2015_2019_pct": round(share_earlier, 2),
                "share_2020_2025_pct": round(share_recent, 2),
                "change_pp": round(growth_pp, 2),
                "rel_growth_pct": round(rel_growth, 1),
            }
        )
    pd.DataFrame(d_rows).sort_values("total_papers", ascending=False).to_csv(
        tables_dir / "disease_summary.csv", index=False
    )

    # 2. Method summary & growth
    m_rows = []
    for m in METHOD_PATTERNS:
        col = f"meth__{m}"
        total = int(df[col].sum())
        share_earlier = float(earlier[col].mean() * 100) if len(earlier) else 0.0
        share_recent = float(recent[col].mean() * 100) if len(recent) else 0.0
        growth_pp = share_recent - share_earlier
        rel_growth = (
            ((share_recent - share_earlier) / share_earlier * 100)
            if share_earlier > 0.1
            else 0.0
        )
        m_rows.append(
            {
                "method": m,
                "total_papers": total,
                "share_all_pct": round(total / len(df) * 100, 2),
                "share_2015_2019_pct": round(share_earlier, 2),
                "share_2020_2025_pct": round(share_recent, 2),
                "change_pp": round(growth_pp, 2),
                "rel_growth_pct": round(rel_growth, 1),
            }
        )
    pd.DataFrame(m_rows).sort_values("total_papers", ascending=False).to_csv(
        tables_dir / "method_summary.csv", index=False
    )

    # 3. Disease x Method co-occurrence matrix
    matrix_rows = []
    for d in DISEASE_PATTERNS:
        dcol = f"dis__{d}"
        sub = df[df[dcol] == 1]
        row = {"disease": d, "total_disease_papers": len(sub)}
        for m in METHOD_PATTERNS:
            row[m] = int(sub[f"meth__{m}"].sum())
        matrix_rows.append(row)
    pd.DataFrame(matrix_rows).sort_values("total_disease_papers", ascending=False).to_csv(
        tables_dir / "disease_x_method_matrix.csv", index=False
    )

    # 4. Country summary (first author + any co-author mention)
    country_counts = []
    for c in COUNTRY_PATTERNS:
        first_n = int((df["first_country"] == c).sum())
        any_n = int(df["all_countries"].str.contains(rf"\b{re.escape(c)}\b", regex=True).sum())
        recent_n = int(
            recent["all_countries"].str.contains(rf"\b{re.escape(c)}\b", regex=True).sum()
        )
        rice_n = int(
            df[df["crop"].isin(["Rice", "Both"])]["all_countries"]
            .str.contains(rf"\b{re.escape(c)}\b", regex=True)
            .sum()
        )
        wheat_n = int(
            df[df["crop"].isin(["Wheat", "Both"])]["all_countries"]
            .str.contains(rf"\b{re.escape(c)}\b", regex=True)
            .sum()
        )
        country_counts.append(
            {
                "country": c,
                "first_author_papers": first_n,
                "total_collaborations": any_n,
                "recent_2020_2025": recent_n,
                "rice_papers": rice_n,
                "wheat_papers": wheat_n,
            }
        )
    pd.DataFrame(country_counts).sort_values(
        "total_collaborations", ascending=False
    ).to_csv(tables_dir / "country_summary.csv", index=False)


if __name__ == "__main__":
    enrich_corpus()
