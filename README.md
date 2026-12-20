# Mapping the Education Gender Gap in Java & Sumatra with K-Means

This project clusters 256 regencies and cities in Java and Sumatra, Indonesia, using K-Means. The clustering is based on Mean Years of Schooling (MYS) for men and women from 2017 to 2025. The goal is to map regional education typologies and gender gaps. Group project at Universitas Negeri Yogyakarta (2026).

## Problem

- **MYS is a key component of the Human Development Index (HDI).** It reflects a region's human capital and is linked to productivity and economic growth.
- **The gender gap in education persists.** In many regencies and cities, women's educational attainment still lags behind men's, especially in less economically developed areas.
- **Education policy needs data-driven mapping.** Policies are often one-size-fits-all. An objective grouping of regions allows interventions tailored to each area.

## Goals

1. Map male and female MYS across Java and Sumatra.
2. Identify regional patterns in the education gender gap.
3. Group regions into education typologies with K-Means.
4. Provide a data basis for evaluating education equity policies.

## Dataset

Mean Years of Schooling by sex for each regency/city from **Statistics Indonesia (BPS)**, 2017–2025. File: [`data/mys_java_sumatra_2017_2025.csv`](data/mys_java_sumatra_2017_2025.csv) (original BPS export, Indonesian headers).

- 18 time-series columns: 9 years × 2 sexes.
- Island regions off the main islands are excluded: the Bangka-Belitung Islands, the Riau Islands, and the Thousand Islands.
- After filtering, **256 regencies/cities** remain: 140 in Sumatra and 116 in Java.
- There are no missing values. The script still includes linear interpolation along the time axis as a safeguard.

## Method

**1. Feature engineering.** The 18 time-series columns are summarized into 5 features:

| Feature | Meaning |
|---|---|
| `avg_male`, `avg_female` | mean MYS for men and women over 2017–2025 |
| `avg_gap` | mean gap, male MYS minus female MYS |
| `cagr_male`, `cagr_female` | compound annual growth rate of MYS from 2017 to 2025 |

**2. Standardization** of all features with `StandardScaler`.

**3. Choosing the number of clusters.** K = 2 to 10 were compared with the elbow method and the silhouette score. **K = 4** was chosen. The highest silhouette is actually at K = 2, but two groups are too coarse to guide policy. K = 4 still gives a large drop in inertia and produces interpretable regional typologies.

| K | 2 | 3 | **4** | 5 | 6 |
|---|---|---|---|---|---|
| Inertia | 796.4 | 586.3 | **493.1** | 428.0 | 379.4 |
| Silhouette | 0.316 | 0.306 | **0.278** | 0.257 | 0.249 |

**4. Final model.** K-Means with k-means++ initialization and `n_init = 100`. Results are visualized with a 2D PCA plot, boxplots, a radar chart, and a profile heatmap.

## Results

### Profiles of the 4 clusters

| Cluster | Regions | MYS male | MYS female | Gap | CAGR male | CAGR female | Sumatra / Java |
|---|---|---|---|---|---|---|---|
| **K0 Advanced**: high attainment, most equal | 69 | 11.02 | 10.49 | 0.53 | 0.65% | 1.16% | 41 / 28 |
| **K1 Middle**: moderate growth | 81 | 8.31 | 7.46 | 0.85 | 1.34% | 2.03% | 31 / 50 |
| **K2 Developing**: stagnant, moderate gap | 97 | 8.63 | 7.94 | 0.68 | 0.79% | 1.32% | 64 / 33 |
| **K3 Lagging**: extreme inequality | 9 | 7.05 | 5.27 | 1.78 | 2.05% | 3.31% | 4 / 5 |

MYS is in years. Cluster quality: **silhouette 0.278**, inertia 493.14.

K3 consists of the Nias regencies (Nias, South Nias, North Nias, West Nias), Indramayu, Bondowoso, and three regencies on Madura (Sampang, Pamekasan, Sumenep).

![Cluster distribution per island](figures/6_island_distribution.png)

### Key findings

- **Regions vary widely.** Education development in Java and Sumatra is uneven, so a single uniform policy will not work everywhere.
- **The gender gap is narrowing.** In all four clusters, female MYS grows faster than male MYS, although the gap has not closed.
- **Lagging regions grow fastest (catch-up effect).** Female MYS in K3 grows 3.31% per year, the highest of any cluster. But because it starts very low (about 5.3 years), these regions still need a long time to catch up.
- **Sumatra and Java differ in composition.** Most Sumatran regions fall in K2 (stagnant), while most Javanese regions fall in K1 (moderate growth).

### Policy recommendations

| Cluster | Recommendation |
|---|---|
| K0 Advanced | Maintain quality and expand post-secondary programs |
| K1 Middle | Accelerate programs for women and enforce 12 years of compulsory schooling |
| K2 Developing | Improve school infrastructure and reduce dropout |
| K3 Lagging | Targeted interventions: scholarships, free schooling, and distance-learning campuses |

## Repository structure

```
kmeans_clustering.py                  pipeline: preprocessing, features, K-Means, evaluation, plots
data/mys_java_sumatra_2017_2025.csv   raw BPS data
data/clustering_results.csv           cluster label for each regency/city
figures/                              elbow & silhouette, PCA, boxplots, radar, heatmap, island distribution
```

## How to run

```bash
pip install -r requirements.txt
python kmeans_clustering.py
```

Run from the repository root. Plots are saved to `figures/` and cluster labels to `data/clustering_results.csv`.

## Team

Kikiyan Himmatal Ulya · Aifa Maladina Ulya · Rofi'ah 'Aisy Zukhruf · Rengganis Mutiara Savana · Dyah Ayu Agustina
