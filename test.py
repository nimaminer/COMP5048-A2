
# --- Test visuals from the derived CSV (no re-clustering) ---
# Inputs: VA_tsne_all_years.csv from your exporter
# Plots: cluster counts, heatmap (cluster means), heatmap (country z-scores), t-SNE scatter

import numpy as np, pandas as pd, matplotlib.pyplot as plt

DERIVED_PATH = "VA_tsne_all_years.csv"   # <-- change if needed
YEAR = 2015                       # <-- set the year to test

# Load and filter
df = pd.read_csv(DERIVED_PATH)
need = ["Country Name","ISO","Year","ClusterName","TSNE_1","TSNE_2",
        "Income_z","Unemp_z","Invest_z","Edu_z","Openness_z",
        "Imports (% of GDP)","Exports (% of GDP)","GCF (% of GDP)",
        "Education Expenditure (% of GDP)","Unemployment (% of Labor Force)","GDP per capita (US$) [log1p]"]
missing = [c for c in need if c not in df.columns]
if missing:
    raise ValueError(f"Derived CSV is missing: {missing}")

g = df[df["Year"]==YEAR].copy()
if g.empty:
    raise ValueError(f"No rows for Year == {YEAR} in {DERIVED_PATH}")

# 1) Cluster counts + exemplars (closest to cluster mean in z-space)
print(f"Year {YEAR} — countries: {len(g)}")
counts = g["ClusterName"].value_counts().sort_values(ascending=False)
print("Cluster counts:")
for k, v in counts.items():
    print(f"  {k}: {v}")

Z_FEATS = ["Income_z","Unemp_z","Invest_z","Edu_z","Openness_z"]
means = g.groupby("ClusterName")[Z_FEATS].mean()
exemplars = {}
for cname, mu in means.iterrows():
    Gc = g[g["ClusterName"]==cname]
    d = np.linalg.norm(Gc[Z_FEATS].to_numpy() - mu.values.reshape(1,-1), axis=1)
    top3 = Gc.iloc[np.argsort(d)[:min(3, len(Gc))]]["Country Name"].astype(str).tolist()
    exemplars[cname] = top3

print("\nExemplars (closest to cluster z-mean):")
for cname in means.index:
    print(f"  {cname}: {exemplars[cname]}")

# 2) Heatmap A — Cluster mean z-scores (features × clusters)
plt.figure(figsize=(8, 4.6))
mat = means.T.values
im = plt.imshow(mat, aspect='auto')
plt.colorbar(im, fraction=0.046, pad=0.04)
plt.xticks(range(len(means.index)), [str(c) for c in means.index], rotation=30, ha='right')
plt.yticks(range(len(Z_FEATS)), Z_FEATS)
plt.title(f"Cluster mean z-scores — {YEAR}")
plt.tight_layout(); plt.show()


# 4) t-SNE scatter (from CSV), colored by ClusterName, exemplar labels
plt.figure(figsize=(8,6))
for cname in means.index:
    sel = (g["ClusterName"] == cname)
    plt.scatter(g.loc[sel, "TSNE_1"], g.loc[sel, "TSNE_2"], s=24, alpha=0.9, label=cname)
# annotate exemplars
for cname, names in exemplars.items():
    for nm in names:
        row = g[(g["Country Name"]==nm) & (g["ClusterName"]==cname)]
        if not row.empty:
            plt.text(float(row["TSNE_1"]), float(row["TSNE_2"]), nm, fontsize=8)
plt.title(f"t-SNE (precomputed) — {YEAR}")
plt.xlabel("TSNE_1"); plt.ylabel("TSNE_2")
plt.legend(title="Groups", bbox_to_anchor=(1.02,1), loc="upper left")
plt.grid(True, linewidth=0.3, alpha=0.5); plt.tight_layout(); plt.show()
