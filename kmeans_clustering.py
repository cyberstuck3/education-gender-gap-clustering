# -*- coding: utf-8 -*-
"""K-Means clustering of Mean Years of Schooling (MYS) by sex for the
regencies/cities of Java and Sumatra, 2017–2025.

Run from the repository root: python kmeans_clustering.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import os

sns.set_theme(style="whitegrid", font_scale=1.05)
OUT = "figures"
os.makedirs(OUT, exist_ok=True)

# STEP 1: DATA LOADING & PREPROCESSING

print("=" * 72)
print("  STEP 1: Data Loading & Preprocessing")
print("=" * 72)

FILE      = "data/mys_java_sumatra_2017_2025.csv"
YEAR_LIST = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]

# ── 1a. Read the BPS CSV (all 9 years) ────────────────────────────────────────
# The file starts with 4 descriptive header rows and has no usable header,
# so the column names are assigned manually.
COL_NAMES = ["Regency_City"]
for yr in YEAR_LIST:
    COL_NAMES.append(f"M_{yr}")   # male
    COL_NAMES.append(f"F_{yr}")   # female

df_all = pd.read_csv(FILE, sep=';', decimal=',', skiprows=4, header=None, names=COL_NAMES)

print(f"  Rows loaded from CSV : {len(df_all)}")

# ── 1b. Keep Java & Sumatra; exclude the Bangka-Belitung Islands, the Riau
#         Islands, and the Thousand Islands (not on the main islands) ─────────
#
# Based on the BPS province order in the file:
#   • Rows 0–153  : Sumatra (Aceh to Riau Islands)
#   • Rows 154–272: Java & Banten (Jakarta to South Tangerang City)
#
# Island regions to exclude:
EXCLUDE_KW = [
    "Bangka", "Belitung",                              # Bangka-Belitung Islands
    "Karimun", "Bintan", "Natuna", "Lingga", "Anambas",# Riau Islands (regencies)
    "Batam", "Tanjung Pinang",                         # Riau Islands (cities)
    "Kep. Seribu",                                     # Thousand Islands (Jakarta)
]

def is_target(name: str) -> bool:
    return not any(kw.lower() in name.lower() for kw in EXCLUDE_KW)

# The island split relies on the row order of the BPS export. Verify it if the
# source file is replaced.
sumatra_raw = df_all.iloc[0:154].copy();   sumatra_raw["Island"] = "Sumatra"
java_raw    = df_all.iloc[154:].copy();    java_raw["Island"]    = "Java"

df = pd.concat([
    sumatra_raw[sumatra_raw["Regency_City"].apply(is_target)],
    java_raw[java_raw["Regency_City"].apply(is_target)],
], ignore_index=True)

print(f"  After filtering Java & Sumatra : {len(df)} regions")
print(f"    • Sumatra : {(df['Island']=='Sumatra').sum()} regencies/cities")
print(f"    • Java    : {(df['Island']=='Java').sum()} regencies/cities")

# ── 1c. Handle missing values

M_COLS = [f"M_{y}" for y in YEAR_LIST]
F_COLS = [f"F_{y}" for y in YEAR_LIST]
TIME_COLS = M_COLS + F_COLS

mv_before = df[TIME_COLS].isnull().sum().sum()
# Linear interpolation along the time axis (axis=1)
df[TIME_COLS] = df[TIME_COLS].interpolate(axis=1, method="linear",
                                           limit_direction="both")
mv_after = df[TIME_COLS].isnull().sum().sum()
print(f"\n  Missing values: before={mv_before}, after={mv_after}")
print("  Imputation method : linear interpolation (along time)\n")

# STEP 2: FEATURE ENGINEERING

print("=" * 72)
print("  STEP 2: Feature Engineering")
print("=" * 72)

# Features 1 & 2: mean MYS over 2017–2025 for each sex
df["avg_male"]   = df[M_COLS].mean(axis=1)
df["avg_female"] = df[F_COLS].mean(axis=1)

# Feature 3: mean gender gap (male − female) over the 9 years
df["avg_gap"] = np.mean([df[f"M_{y}"] - df[f"F_{y}"] for y in YEAR_LIST], axis=0)

# Features 4 & 5: CAGR (compound annual growth rate), 2017 → 2025, n = 8 intervals
def cagr(start, end, n=8):
    if pd.isna(start) or pd.isna(end) or start <= 0:
        return np.nan
    return (end / start) ** (1 / n) - 1

df["cagr_male"]   = df.apply(lambda r: cagr(r["M_2017"], r["M_2025"]), axis=1)
df["cagr_female"] = df.apply(lambda r: cagr(r["F_2017"], r["F_2025"]), axis=1)

FEATURES = ["avg_male", "avg_female", "avg_gap", "cagr_male", "cagr_female"]
FEAT_LABELS = {
    "avg_male"    : "Avg MYS\nMale",
    "avg_female"  : "Avg MYS\nFemale",
    "avg_gap"     : "Avg Gender\nGap",
    "cagr_male"   : "CAGR\nMale",
    "cagr_female" : "CAGR\nFemale",
}

df_feat = df[["Regency_City", "Island"] + FEATURES].dropna().reset_index(drop=True)

print(f"  Features built ({len(FEATURES)} dimensions):")
for f in FEATURES:
    v = df_feat[f]
    print(f"    {f:<12} mean={v.mean():.4f}  std={v.std():.4f}  "
          f"min={v.min():.4f}  max={v.max():.4f}")
print(f"\n  Regions available for clustering : {len(df_feat)}\n")

# STEP 3: STANDARDIZATION & CHOOSING K

print("=" * 72)
print("  STEP 3: K-Means Clustering & Evaluation")
print("=" * 72)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(df_feat[FEATURES].values)
print("\n  Features standardized with StandardScaler (mean=0, std=1).")

# ── 3a. Elbow + silhouette for K = 2 … 10 ────────────────────────────────────
K_RANGE    = range(2, 11)
inertias   = []
sil_scores = []

print(f"\n  {'K':>3}  {'Inertia':>12}  {'Silhouette':>12}")
print("  " + "─" * 34)
for k in K_RANGE:
    km     = KMeans(n_clusters=k, init="k-means++", n_init=30,
                    max_iter=500, random_state=42)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil = silhouette_score(X_scaled, labels)
    sil_scores.append(sil)
    print(f"  {k:>3}  {km.inertia_:>12.2f}  {sil:>12.5f}")

# ── 3b. Why K = 4 ────────────────────────────────────────────────────────────
#
# The highest silhouette is at K=2 (0.316), but a two-cluster split is not
# informative enough for policy analysis: "big cities vs everywhere else" is a
# trivial generalization.
#
# K=4 was chosen because:
#  (1) Inertia still drops sharply from K=3→4 (≈93 points), while K=4→5 drops
#      only ≈65 points, so the effective elbow is at K=4.
#  (2) K=4 yields 4 substantively meaningful typologies: advanced cities with
#      high parity, middle and growing, developing but stagnant, and lagging
#      with an extreme gap, which matches the policy goal of the study.
#  (3) The silhouette at K=4 (0.278) is still > 0.25, the threshold for a
#      "weak but meaningful structure" (Kaufman & Rousseeuw, 1990).
#
K_OPT = 4
print(f"\n  ✔ Chosen K : K = {K_OPT}")
print("    Rationale: K=2 is substantively trivial; K=4 gives meaningful")
print("    policy typologies with a significant drop in inertia.")

# ── 3c. Elbow & silhouette plot ──────────────────────────────────────────────
k_list = list(K_RANGE)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Choosing the Number of Clusters", fontsize=13, fontweight="bold")

ax = axes[0]
ax.plot(k_list, inertias, marker="o", color="#1565C0", lw=2.2, markersize=7)
ax.axvline(K_OPT, color="#E53935", ls="--", lw=1.8, label=f"Chosen K = {K_OPT}")
ax.set_xlabel("Number of Clusters (K)", fontsize=11)
ax.set_ylabel("Inertia (WCSS)", fontsize=11)
ax.set_title("Elbow Method", fontsize=11, fontweight="bold")
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1]
bar_colors = ["#E53935" if k == K_OPT else "#90CAF9" for k in k_list]
ax.bar(k_list, sil_scores, color=bar_colors, edgecolor="white")
ax.set_xlabel("Number of Clusters (K)", fontsize=11)
ax.set_ylabel("Silhouette Score", fontsize=11)
ax.set_title("Silhouette Score per K", fontsize=11, fontweight="bold")
ax.axhline(sil_scores[K_OPT - 2], color="#E53935", ls="--", lw=1.5,
           label=f"K={K_OPT}: {sil_scores[K_OPT-2]:.4f}")
ax.legend(); ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(f"{OUT}/1_elbow_silhouette.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  Plot saved → 1_elbow_silhouette.png")

# ── 3d. Final K-Means fit ────────────────────────────────────────────────────
km_final = KMeans(n_clusters=K_OPT, init="k-means++", n_init=100,
                  max_iter=1000, random_state=42)
df_feat = df_feat.copy()
df_feat["Cluster"] = km_final.fit_predict(X_scaled)
final_sil = silhouette_score(X_scaled, df_feat["Cluster"])

print(f"\n  K-Means (K={K_OPT}) fitted.")
print(f"  Final inertia    : {km_final.inertia_:.2f}")
print(f"  Silhouette score : {final_sil:.4f}")
print("\n  Cluster sizes:")
print(df_feat["Cluster"].value_counts().sort_index().rename("Regions").to_string())

# STEP 4: CLUSTER PROFILING & VISUALIZATION

print("\n" + "=" * 72)
print("  STEP 4: Cluster Profiling & Visualization")
print("=" * 72)

# ── 4a. Mean feature values per cluster ──────────────────────────────────────
profile = df_feat.groupby("Cluster")[FEATURES].mean().round(4)
print("\n  Mean feature profile per cluster:")
print(profile.to_string())

# ── 4b. Semantic labels based on the profiles ────────────────────────────────
#
# From the K=4 profiles:
#   K0: avg_male=11.02, avg_female=10.49, avg_gap=0.53, low CAGR
#       → ADVANCED: high MYS for both sexes, small gap
#   K1: avg_male=8.31,  avg_female=7.46,  avg_gap=0.85, moderate CAGR
#       → MIDDLE: gap narrowing with reasonable growth
#   K2: avg_male=8.63,  avg_female=7.95,  avg_gap=0.68, slow CAGR
#       → DEVELOPING: medium MYS, slow growth
#   K3: avg_male=7.06,  avg_female=5.27,  avg_gap=1.78, high CAGR
#       → LAGGING: very low female MYS and the largest gap (>1.78 years),
#         but high CAGR because of the low starting point

LABEL_MAP = {
    0: "Advanced — High Attainment & Parity",
    1: "Middle — Moderate Growth",
    2: "Developing — Stagnant, Moderate Gap",
    3: "Lagging — Extreme Structural Inequality",
}
PALETTE_MAP = {
    0: "#1565C0",   # dark blue
    1: "#2E7D32",   # dark green
    2: "#F57F17",   # amber
    3: "#B71C1C",   # dark red
}

df_feat["Label"]    = df_feat["Cluster"].map(LABEL_MAP)
df_feat["Color"]    = df_feat["Cluster"].map(PALETTE_MAP)

print("\n  Cluster labels:")
for cid, lbl in sorted(LABEL_MAP.items()):
    n = (df_feat["Cluster"] == cid).sum()
    print(f"    K{cid} ({n:>3} regions) → {lbl}")

# ── 4c. 2D PCA scatter plot ──────────────────────────────────────────────────
pca   = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
var   = pca.explained_variance_ratio_
df_feat["PC1"] = X_pca[:, 0]
df_feat["PC2"] = X_pca[:, 1]

fig, ax = plt.subplots(figsize=(12, 7))
for cid in sorted(df_feat["Cluster"].unique()):
    m = df_feat["Cluster"] == cid
    ax.scatter(df_feat.loc[m, "PC1"], df_feat.loc[m, "PC2"],
               c=PALETTE_MAP[cid], label=f"K{cid}: {LABEL_MAP[cid]}",
               s=60, alpha=0.80, edgecolors="white", linewidths=0.4)
# centroids
c_pca = pca.transform(km_final.cluster_centers_)
ax.scatter(c_pca[:, 0], c_pca[:, 1], marker="*", s=350,
           c="black", zorder=6, label="Centroid")
for i, (cx, cy) in enumerate(c_pca):
    ax.annotate(f" K{i}", (cx, cy), fontsize=9, fontweight="bold")

ax.set_xlabel(f"PC1 ({var[0]*100:.1f}% of variance explained)", fontsize=11)
ax.set_ylabel(f"PC2 ({var[1]*100:.1f}% of variance explained)", fontsize=11)
ax.set_title("2D PCA Scatter Plot: Regional MYS Clusters\n"
             "Java & Sumatra 2017–2025 (K=4)", fontsize=13, fontweight="bold")
ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(f"{OUT}/2_scatter_pca.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  Plot saved → 2_scatter_pca.png")

# ── 4d. Feature boxplots per cluster ─────────────────────────────────────────
fig, axes = plt.subplots(1, 5, figsize=(22, 6))
fig.suptitle("Feature Distribution per Cluster: MYS in Java & Sumatra 2017–2025",
             fontsize=13, fontweight="bold")

for ax, feat in zip(axes, FEATURES):
    data_box = [df_feat.loc[df_feat["Cluster"] == k, feat].values
                for k in range(K_OPT)]
    bp = ax.boxplot(data_box, patch_artist=True,
                    medianprops=dict(color="black", linewidth=2.2))
    for patch, k in zip(bp["boxes"], range(K_OPT)):
        patch.set_facecolor(PALETTE_MAP[k])
        patch.set_alpha(0.78)
    ax.set_xticklabels([f"K{k}" for k in range(K_OPT)], fontsize=10)
    ax.set_title(FEAT_LABELS[feat], fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

handles = [mpatches.Patch(color=PALETTE_MAP[k], alpha=0.78,
                           label=f"K{k}: {LABEL_MAP[k].split('—')[0].strip()}")
           for k in range(K_OPT)]
fig.legend(handles=handles, loc="lower center", ncol=K_OPT,
           fontsize=8.5, bbox_to_anchor=(0.5, -0.04))
plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.savefig(f"{OUT}/3_boxplot_features.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot saved → 3_boxplot_features.png")

# ── 4e. Radar chart ──────────────────────────────────────────────────────────
# Scale centroids to [0, 1] for the radar chart
cp_norm = profile.copy()
for f in FEATURES:
    mn, mx = cp_norm[f].min(), cp_norm[f].max()
    cp_norm[f] = (cp_norm[f] - mn) / (mx - mn + 1e-9)

labels_r = list(FEAT_LABELS.values())
N        = len(FEATURES)
angles   = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles  += angles[:1]

fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
ax.set_facecolor("#F5F5F5")
for k in range(K_OPT):
    vals = cp_norm.loc[k, FEATURES].tolist() + [cp_norm.loc[k, FEATURES[0]]]
    ax.plot(angles, vals, lw=2.3, color=PALETTE_MAP[k],
            label=f"K{k}: {LABEL_MAP[k].split('—')[0].strip()}")
    ax.fill(angles, vals, alpha=0.10, color=PALETTE_MAP[k])
ax.set_thetagrids(np.degrees(angles[:-1]), labels_r, fontsize=10)
ax.set_ylim(0, 1)
ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8)
ax.set_title("Radar Chart: Feature Profile per Cluster (Normalized)",
             fontsize=12, fontweight="bold", pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.42, 1.12), fontsize=9)
ax.grid(alpha=0.4)
plt.tight_layout()
plt.savefig(f"{OUT}/4_radar_chart.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot saved → 4_radar_chart.png")

# ── 4f. Cluster profile heatmap ──────────────────────────────────────────────
hm = profile.copy()
hm.index   = [f"K{k} — {LABEL_MAP[k].split('—')[1].strip()[:30]}" for k in hm.index]
hm.columns = list(FEAT_LABELS.values())

fig, ax = plt.subplots(figsize=(11, 4))
sns.heatmap(hm, annot=True, fmt=".4f", cmap="YlOrRd",
            linewidths=0.5, ax=ax, cbar_kws={"label": "Mean Value"})
ax.set_title("Feature Profile Heatmap per Cluster: MYS in Java & Sumatra 2017–2025",
             fontsize=12, fontweight="bold")
ax.set_ylabel("")
plt.tight_layout()
plt.savefig(f"{OUT}/5_heatmap_profile.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot saved → 5_heatmap_profile.png")

# ── 4g. Cluster counts per island ────────────────────────────────────────────
dist = df_feat.groupby(["Island", "Cluster"]).size().unstack(fill_value=0)
dist.columns = [f"K{k}" for k in dist.columns]

fig, ax = plt.subplots(figsize=(10, 5))
dist.T.plot(kind="bar", ax=ax,
            color=["#E57373", "#64B5F6"],
            edgecolor="white", linewidth=0.5)
ax.set_title("Cluster Distribution per Island (Java vs. Sumatra)",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Cluster"); ax.set_ylabel("Number of Regencies/Cities")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(title="Island", fontsize=10); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/6_island_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot saved → 6_island_distribution.png")

# STEP 5: CLUSTER INTERPRETATION

print("\n" + "=" * 72)
print("  STEP 5: Cluster Interpretation")
print("=" * 72)

for k in range(K_OPT):
    sub  = df_feat[df_feat["Cluster"] == k]
    prof = profile.loc[k]
    print(f"\n  {'═'*68}")
    print(f"  CLUSTER {k} | {LABEL_MAP[k]}")
    print(f"  {'═'*68}")
    print(f"  Regions            : {len(sub)} regencies/cities")
    print(f"  Avg MYS male       : {prof['avg_male']:.2f} years")
    print(f"  Avg MYS female     : {prof['avg_female']:.2f} years")
    print(f"  Avg gender gap     : {prof['avg_gap']:.2f} years")
    print(f"  CAGR male          : {prof['cagr_male']*100:.3f}%/year")
    print(f"  CAGR female        : {prof['cagr_female']*100:.3f}%/year")
    print(f"  Sumatra / Java     : {(sub['Island']=='Sumatra').sum()} / "
          f"{(sub['Island']=='Java').sum()}")
    top5 = sub.nlargest(5, "avg_male")["Regency_City"].tolist()
    bot5 = sub.nsmallest(5, "avg_male")["Regency_City"].tolist()
    print(f"  Top 5 by avg_male    : {', '.join(top5)}")
    print(f"  Bottom 5 by avg_male : {', '.join(bot5)}")

# ── Export CSV ───────────────────────────────────────────────────────────────
export_cols = ["Regency_City", "Island", "Cluster", "Label"] + FEATURES
df_feat[export_cols].to_csv("data/clustering_results.csv", index=False)
print("\n  CSV saved → data/clustering_results.csv")

# ── One-table summary ────────────────────────────────────────────────────────
print("\n" + "=" * 72)
print("  CLUSTER PROFILE SUMMARY")
print("=" * 72)
print(f"\n  {'K':<2}  {'Label':<44} {'n':>4}  {'avgM':>6}  {'avgF':>6}  {'gap':>5}  {'cagrM':>7}  {'cagrF':>7}")
print("  " + "─" * 88)
for k in range(K_OPT):
    p = profile.loc[k]; sub = df_feat[df_feat["Cluster"]==k]
    print(f"  {k:<2}  {LABEL_MAP[k]:<44} {len(sub):>4}  "
          f"{p['avg_male']:>6.2f}  {p['avg_female']:>6.2f}  {p['avg_gap']:>5.2f}  "
          f"{p['cagr_male']*100:>7.3f}%  {p['cagr_female']*100:>7.3f}% ")

print("\n" + "=" * 72)
print("  PIPELINE DONE. All plots saved to:")
print(f"  {OUT}/")
print("=" * 72)
