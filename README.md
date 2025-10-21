
## 1) Input data (Combined.csv)

- **Identifiers**: `Country Name`, `ISO`, `Year`
- **Indicators**:
  - `Imports (% of GDP)` — trade openness (imports side)
  - `Exports (% of GDP)` — trade openness (exports side)
  - `GCF (% of GDP)` — gross fixed capital formation (investment intensity)
  - `Education Expenditure (% of GDP)` — public spend on human capital
  - `Unemployment (% of Labor Force)` — labour-market tightness/strain
  - `GDP (US $)` — **already per-capita in your file** (used directly as GDP per capita)
- **Population** — carried to output, not used for clustering


---

## 2) Cleaning & standardization (per year)

### 2.1 Row completeness
- Keep a country if **≥80%** of the six features are present that year (≥5/6).
- For those kept, **median-impute** the remaining missing values (within that year).

### 2.2 Outlier control & unit harmonization
- **Winsorize** each feature at **1st/99th percentiles** (per year) to cap extremes.
- **Log-transform** GDP per capita with `log1p` to reduce right-skew.

### 2.3 z-scores (apples-to-apples)
Standardize each feature within the year using `z = (x − mean) / std`:
- `z = 0` → exactly the **year’s average**
- `z = +1` → **one standard deviation above** average
- `z = −1` → **one standard deviation below** average

This step makes % values and (log) dollars comparable so no feature dominates by scale.

---

## 3) Clustering with K-Means (classification)

- We run **K-Means** with **k=4** on the **six z-scored features**:
  - `Imports (% of GDP)`
  - `Exports (% of GDP)`
  - `GCF (% of GDP)`
  - `Education Expenditure (% of GDP)`
  - `Unemployment (% of Labor Force)`
  - `GDP per capita (US$)`

**How K-Means works?**  
It places 4 centroids in the 6-D space and iteratively:  
(1) assigns each country to its nearest centroid, (2) recomputes centroids as the mean of their members, until stable.  
Cluster sizes can differ widely; K-Means does **not** enforce balanced sizes.

---

## 4) Cluster naming (human-readable labels)

For each cluster (per year) we compute the **mean z-score** for every feature, then convert clear signals (|z| ≥ 0.6) to short tags:

- **Income** (GDP per capita z): `high-income` / `lower-income`
- **Labour** (Unemployment z): `job-tight` (low) / `job-stressed` (high)
- **Investment** (GCF z): `high investment` / `low investment`
- **Education** (Education z): `high education` / `low education`
- **Openness** (Imports/Exports z): `open (trade)` / `inward (trade)`

We output **up to 3 tags** in a fixed priority: **Income → Labour → strongest of {Investment, Education, Openness}**.  
If nothing stands out (|z| < 0.6), we use `balanced mix`.

**Examples**  
- Income z≈+1.1, Openness z≈+0.9 → **`high-income · open (trade)`**  
- Income z≈−0.8, Unemp z≈+0.7 → **`lower-income · job-stressed`**

---

## 5) t-SNE

**t-SNE is not a classifier.** It takes the same six z-scored features and produces a **2-D layout** that preserves **neighbourhoods**:
- Nearby points ≈ similar economic profiles.
- Far apart ≈ dissimilar profiles.
- We colour points using the **K-Means clusters** to *see* group separation.
---

## 6) Output file (for Tableau): `VA_tsne_all_years.csv`


**Identifiers**  
- `Country Name`, `ISO`, `Year`, `Population`

**Classification & Coordinates**  
- `ClusterName` — human-readable label (from cluster mean z-scores)  
- `TSNE_1`, `TSNE_2` — 2-D coordinates for scatter plots

**Indicators (post-winsor/log, pre-z convenience values)**  
- `Imports (% of GDP)`, `Exports (% of GDP)`, `GCF (% of GDP)`  
- `Education Expenditure (% of GDP)`, `Unemployment (% of Labor Force)`  
- `GDP per capita (US$) [log1p]`

**Derived scores (for explanations & heatmaps)**  
- `Openness_raw` = (Imports + Exports) / 2  
- `Income_z`, `Unemp_z`, `Invest_z`, `Edu_z`, `Openness_z`  
  - z-scores: `0` = year average; `+` above-average; `−` below-average

---

## 7) How to use in Tableau

- **Map:** colour by `ClusterName`, filter on `Year` (use `ISO` for geo role).  
- **t-SNE scatter:** Columns=`TSNE_1`, Rows=`TSNE_2`, Color=`ClusterName`, Label=`Country Name`.  
- **Heatmap (cluster-means):** pivot `Income_z`, `Unemp_z`, `Invest_z`, `Edu_z`, `Openness_z` by `ClusterName` to justify labels.  
- **Temporal story:** Use a **Year slider** to show changing membership and drivers (great for “Temporal Analysis” & “Critical Moment Analysis”).

---

## 8) Interpreting numbers at a glance

- **z-score 0** = feature value at the **year’s average**.  
- **Positive z** = **above-average**; **negative z** = **below-average**.  
- Magnitudes: |z| ~ 0.6 (clear), ~1.0 (strong), ≥2 (very strong).  
- **K-Means** assigns clusters; **t-SNE** only draws the map.
