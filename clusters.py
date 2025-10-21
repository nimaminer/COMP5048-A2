# === Build a single CSV for Tableau with t-SNE & clusters for EVERY year ===
# Output columns (per row): 
#   Country Name, ISO, Year, ClusterName, TSNE_1, TSNE_2,
#   Imports (% of GDP), Exports (% of GDP), GCF (% of GDP),
#   Education Expenditure (% of GDP), Unemployment (% of Labor Force), GDP per capita (US$),
#   Openness_raw, Income_z, Unemp_z, Invest_z, Edu_z, Openness_z
#
# Rules per year:
#  - keep rows with >=80% features present
#  - median-impute remaining missing values (within-year)
#  - z-score within-year (standardize)
#  - KMeans(k=4) → ClusterName from cluster mean z-scores
#  - t-SNE (2D) computed within-year
#
# Writes: VA_tsne_all_years.csv

import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

SRC = "Combined.csv"   # change if needed
df = pd.read_csv(SRC)

# --- Coerce numerics (we DO NOT recompute GDPpc; your GDP (US $) is already per-capita) ---
NUMS = ["Population","GDP (US $)","Imports (% of GDP)","GCF (% of GDP)","Exports (% of GDP)",
        "Education Expenditure (% of GDP)","Unemployment (% of Labor Force)","Year"]
for c in NUMS:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# Use provided per-capita GDP directly, but rename to a consistent feature name
df["GDP per capita (US$)"] = df["GDP (US $)"]

# Features used for clustering (Population NOT used for clustering, just exported)
FEATURES = ["Imports (% of GDP)","Exports (% of GDP)","GCF (% of GDP)",
            "Education Expenditure (% of GDP)","Unemployment (% of Labor Force)","GDP per capita (US$)"]
FEATURES = [c for c in FEATURES if c in df.columns]

# --- Helper: consistent labeling from cluster mean z-scores ---
def name_cluster(row, pos=0.6, neg=-0.6):
    tags = []
    # Income
    if   row["GDP per capita (US$)"] >= pos: tags.append("high-income")
    elif row["GDP per capita (US$)"] <= neg: tags.append("lower-income")
    # Labour
    if   row["Unemployment (% of Labor Force)"] <= neg: tags.append("job-tight")
    elif row["Unemployment (% of Labor Force)"] >= pos: tags.append("job-stressed")
    # Investment
    if   row["GCF (% of GDP)"] >= pos: tags.append("high investment")
    elif row["GCF (% of GDP)"] <= neg: tags.append("low investment")
    # Education
    if   row["Education Expenditure (% of GDP)"] >= pos: tags.append("high education")
    elif row["Education Expenditure (% of GDP)"] <= neg: tags.append("low education")
    # Openness (imports/exports treated jointly)
    if   (row["Exports (% of GDP)"] >= pos) or (row["Imports (% of GDP)"] >= pos): tags.append("open (trade)")
    elif (row["Exports (% of GDP)"] <= neg) or (row["Imports (% of GDP)"] <= neg): tags.append("inward (trade)")

    if not tags:
        return "balanced mix"
    # Prefer at most 3 tags: Income, Labour, then strongest of {Invest/Edu/Openness}
    # Reorder by our priority:
    prio = {"high-income":0,"lower-income":0,"job-tight":1,"job-stressed":1,
            "high investment":2,"low investment":2,"high education":2,"low education":2,
            "open (trade)":2,"inward (trade)":2}
    tags_sorted = sorted(tags, key=lambda t: prio.get(t, 99))
    # Make unique while preserving order and cap at 3
    seen, final = set(), []
    for t in tags_sorted:
        if t not in seen:
            final.append(t); seen.add(t)
        if len(final) == 3: break
    return " · ".join(final)

years = sorted([int(y) for y in df["Year"].dropna().unique()])
rows, skipped = [], []

for year in years:
    g = df[df["Year"] == year].copy()
    if g.empty:
        continue

    # --- Keep rows with >=80% features present ---
    ok = g[FEATURES].notna().sum(axis=1) >= int(0.8*len(FEATURES))
    g = g.loc[ok].copy()
    if len(g) < 5:
        skipped.append((year, "too few rows"))
        continue

    # --- Median-impute remaining within-year ---
    for c in FEATURES:
        g[c] = g[c].fillna(g[c].median())

    # --- Robustify per-feature per-year BEFORE standardizing ---
    # 1) winsorize at 1st/99th percentiles
    for c in FEATURES:
        q1, q99 = g[c].quantile(0.01), g[c].quantile(0.99)
        if pd.notna(q1) and pd.notna(q99) and q1 < q99:
            g[c] = g[c].clip(lower=q1, upper=q99)

    # 2) log-transform GDP per capita (right-skewed variable)
    if "GDP per capita (US$)" in g.columns:
        g["GDP per capita (US$)"] = np.log1p(g["GDP per capita (US$)"])

    # --- Standardize within-year (z-scores) ---
    X = StandardScaler().fit_transform(g[FEATURES].to_numpy())

    # --- KMeans → clusters ---
    km = KMeans(n_clusters=4, n_init=10, random_state=42)
    labels = km.fit_predict(X)
    g["ClusterID"] = labels

    # --- Cluster names from mean z-scores (consistent taxonomy) ---
    z_means = (pd.DataFrame(X, columns=FEATURES, index=g.index)
               .assign(Cluster=labels).groupby("Cluster")[FEATURES].mean())
    cluster_name = {cid: name_cluster(z_means.loc[cid]) for cid in z_means.index}
    g["ClusterName"] = g["ClusterID"].map(cluster_name)

    # --- Per-row standardized feature frame for derived scores ---
    Z = pd.DataFrame(X, index=g.index, columns=FEATURES)
    # Openness_raw and Openness_z (z of average of imports/exports)
    openness_raw = (g["Imports (% of GDP)"] + g["Exports (% of GDP)"]) / 2.0
    # z of openness (within-year)
    op_mean = float(openness_raw.mean()); op_std = float(openness_raw.std(ddof=0)) or 1.0
    openness_z = (openness_raw - op_mean) / op_std

    # Aliases for derived per-row z-scores (after our standardization/log+z)
    income_z = Z["GDP per capita (US$)"]
    unemp_z  = Z["Unemployment (% of Labor Force)"]
    invest_z = Z["GCF (% of GDP)"]
    edu_z    = Z["Education Expenditure (% of GDP)"]

    # --- t-SNE 2D (for visualization only) ---
    n = len(g)
    perp = 30 if n > 90 else max(5, min(30, (n-1)//3))
    emb = TSNE(n_components=2, random_state=42).fit_transform(X)

    # --- Assemble output (includes Population for future use) ---
    out = pd.DataFrame({
        "Country Name": g["Country Name"] if "Country Name" in g.columns else np.arange(len(g)),
        "ISO": g["ISO"] if "ISO" in g.columns else "",
        "Year": year,
        "Population": g["Population"] if "Population" in g.columns else np.nan,
        "ClusterName": g["ClusterName"],
        "TSNE_1": emb[:,0],
        "TSNE_2": emb[:,1],
        # raw features (pre-standardization values AFTER winsor/log step so they're sensible to read)
        "Imports (% of GDP)": g["Imports (% of GDP)"],
        "Exports (% of GDP)": g["Exports (% of GDP)"],
        "GCF (% of GDP)": g["GCF (% of GDP)"],
        "Education Expenditure (% of GDP)": g["Education Expenditure (% of GDP)"],
        "Unemployment (% of Labor Force)": g["Unemployment (% of Labor Force)"],
        # NOTE: this is the log1p(GDPpc). If you want the original GDPpc for display too, we can add it.
        "GDP per capita (US$) [log1p]": g["GDP per capita (US$)"],
        # derived composites
        "Openness_raw": openness_raw,
        "Income_z": income_z,
        "Unemp_z": unemp_z,
        "Invest_z": invest_z,
        "Edu_z": edu_z,
        "Openness_z": openness_z
    })
    rows.append(out.reset_index(drop=True))

final = pd.concat(rows, ignore_index=True)
final.to_csv("VA_tsne_all_years.csv", index=False)
print("Saved: VA_tsne_all_years.csv")
if skipped:
    print("Skipped years (reason):", skipped[:10], "..." if len(skipped)>10 else "")
