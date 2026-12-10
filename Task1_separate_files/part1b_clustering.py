# part1_PCA_clustering.py
# BME 2315 Fall 2026, Module 4, Part 1: PCA and clustering of TCGA RNA-seq data (example template)
# Example question: Do genes from the "Resisting Cell Death" hallmark separate cancer types?
# Modify this script based on your own project question (cancer type(s) and cancer hallmark of interest)

#%% Import required packages. 'pip install scikit-learn' if you don't have it yet.
import os
os.environ["OMP_NUM_THREADS"] = "1"  # limit number of threads for parallel processing (to avoid crashing on some computers)  

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV



#%% 1. Load data
 

expression = pd.read_csv('train_expression_log2TPM.csv', index_col=0)  # training TCGA expression data
metadata = pd.read_csv("train_metadata.csv", index_col=0)  # training metadata
hallmarks = pd.read_csv("hallmark_genes_core.csv") # one column per hallmark

print("Expression columns:", len(expression.columns))
print("Metadata columns:", list(metadata.columns))
print("Available hallmarks:", list(hallmarks.columns))

print("Hallmarks availible:", list(hallmarks.columns))
print(f"Expression matrix: {expression.shape[0]} samples x {expression.shape[1]} genes")

#%%  2. Filter genes based on hallmark and samples based on metadata
 

HALLMARK = "Tissue Invasion and Metastasis"           # only focuses on Tissue and Invasion column in hallmark_genes_core.csv
CANCER_TYPES = ["KIRC"]   # None = keep all cancer types, or a list like ["HNSC", "LUSC"]
genes = hallmarks[HALLMARK].dropna()        # drop the NA values in hallmark column
genes = genes[genes.isin(expression.columns)] # keep only genes in expression data
X = expression[genes]                       # expression data for selected hallmark
metadata = metadata.loc[X.index]     

if CANCER_TYPES is not None:
    keep = metadata["cancer_type"].isin(CANCER_TYPES)
    X, metadata = X[keep], metadata[keep].copy()
else:
    metadata = metadata.copy()          # match metadata rows to expression rows using the sample ID

print(f"\nHallmarks used: 1 ({HALLMARK})")
print(f"{X.shape[1]} genes, {X.shape[0]} samples")   # print the number of genes and samples
print(f"{metadata['cancer_type'].nunique()} cancer types. Patients per cancer type:\n" + metadata["cancer_type"].value_counts().to_string())
metadata["cancer_type"].value_counts().to_string()

#%% 3. Build 3-year overall survival outcome from OS and OS.time
# OS = 1 if patient died, 0 if alive/censored at last follow-up. OS,time is in days.
# Died within 3 years -> "Died <=3 yr"
# Alive at 3 years -> "Alive >3 yr"
# Censored before 3 years or missing OS data -> unknown 3-year status, "excluded"

 

THRESHOLD_YEARS = 3
t = THRESHOLD_YEARS * 365.25

died = (metadata["OS"] == 1) & (metadata["OS.time"] <= t)
alive = metadata["OS.time"] > t   # anyone followed past 3 years was alive at 3 years (even if they died later)
metadata["OS_3yr"] = np.select([died, alive], ["Died <=3 yr", "Alive at 3 yr"], default="Excluded")
labeled = metadata["OS_3yr"] != "Excluded"

print(f"\n{THRESHOLD_YEARS}-year OS outcome counts:\n" + metadata["OS_3yr"].value_counts().to_string())

OS_palette = {"Died <=3 yr": "red", "Alive at 3 yr": "green", "Excluded": "gray"}

stage = metadata["ajcc_pathologic_tumor_stage"].astype("string")

stage_group = stage.str.extract(
    r"^(Stage (?:IV|III|II|I))",
    expand=False
)

stage_map = {
    "Stage I": "Stage I/II",
    "Stage II": "Stage I/II",
    "Stage III": "Stage III/IV",
    "Stage IV": "Stage III/IV"
}

metadata["stage_group"] = stage_group.map(stage_map) # Metastasis at diagnosis: MO = none, M1 = present, MX/missing = NaN
metadata["metastasis"] = metadata["ajcc_metastasis_pathologic_pm"].map({"M0": "M0", "M1": "M1", "MX": "MX"})

print("\nTumor stage groups:\n" + metadata["stage_group"].value_counts(dropna=False).to_string())
print("\nMetastasis (M category):\n" + metadata["metastasis"].value_counts(dropna=False).to_string())

#%% 4. Perform PCA (genes are z-scored first)
 

Z = StandardScaler().fit_transform(X) # z-score each gene before PCA
n_pcs = min(10, X.shape[0], X.shape[1]) # number of principal components to keep
pca = PCA(n_components=n_pcs) # create PCA model based on selected number of principal components 
PCs = pd.DataFrame(pca.fit_transform(Z), index=X.index, columns=[f"PC{i+1}" for i in range(n_pcs)]) # get the PCA scores for each sample and store in a DataFrame
variance_explained = pca.explained_variance_ratio_ * 100   # % variance explained by each PCA

#%% 5. K-means: elbow and silhouette plots to choose K
 

ks = range(2, 11)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(PCs)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(PCs, km.labels_))

# Elbow plot
plt.plot(ks, inertia, "o-")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia (within-cluster sum of squares)")
plt.title("Elbow plot")
plt.show()

# Silhouette plot
plt.plot(ks, sil, "o-")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette score")
plt.title("Silhouette plot")
plt.show()

print("Silhouette score by k:", dict(zip(ks, np.round(sil, 3))))

# Choose K as k with the highest silhouette score (based on elbow plot)
K = list(ks)[int(np.argmax(sil))]
print(f"Chosen K = {K}")


#%% 6. Hierarchical clustering (euclidean distance, ward linkage)
 

tree = linkage(PCs, method="ward", metric="euclidean")
hier_labels = fcluster(tree, t=K, criterion="maxclust")

# Dendrogram: the dashed line shows where the tree is cut into K clusters
cut = (tree[-K, 2] + tree[-(K - 1), 2]) / 2   # height at which the tree splits into K clusters
dendrogram(tree, truncate_mode="lastp", p=30, color_threshold=cut, leaf_rotation=90, leaf_font_size=7)
plt.axhline(cut, color="k", linestyle="--", label=f"Cut at K = {K}")
plt.legend()
plt.xlabel("Samples per branch (tree truncated to 30 branches)")
plt.ylabel("Ward distance")
plt.title("Hierarchical clustering dendrogram")
plt.tight_layout()
plt.show()

# Scatterplot colored by the hierarchical clusters
plot_df = PCs[["PC1", "PC2"]].assign(cluster=hier_labels)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="cluster", palette=sns.color_palette("tab10", K), s=26, alpha=0.8)
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(title="Cluster")
plt.title(f"Hierarchical clusters, K = {K}")
plt.tight_layout()
plt.show()

#%% 7. Final k-means model
# During fitting, the centroids are updated repeatedly: samples are assigned to the nearest centroid,
# each centroid moves to the mean of its samples, and this repeats until assignments stop changing.
# After fitting, the centroids are fixed (one row per cluster, one column per PC).
 

kmeans = KMeans(n_clusters=K, n_init=10, random_state=0).fit(PCs)
km_labels = kmeans.labels_
centroids = kmeans.cluster_centers_[:, :2]   # PC1 and PC2 coordinates of each centroid, for plotting

# Scatterplot colored by the k-means clusters
plot_df = PCs[["PC1", "PC2"]].assign(cluster=km_labels)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="cluster", palette=sns.color_palette("tab10", K), s=26, alpha=0.8)
plt.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=150, color="black", edgecolor="white", label="Centroid", zorder=3)
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(title="Cluster")
plt.title(f"K-means clusters, K = {K}")
plt.tight_layout()
plt.show()


#%% 8. Do the clusters line up with tumor stage?
 

has_stage = metadata["stage_group"].notna().values
ct = pd.crosstab(km_labels[has_stage], metadata.loc[has_stage, "stage_group"], normalize="index")   # each row sums to 1
print("\nTumor stage composition of each k-means cluster:")
print(ct.round(2).to_string())
plt.figure(figsize=(5, 3.5))
sns.heatmap(ct, vmin=0, vmax=1, cmap="viridis", annot=True, fmt=".2f", cbar_kws={"label": "Fraction of cluster"})
plt.xlabel("Tumor stage")
plt.ylabel("K-means cluster")
plt.title("Tumor stage composition of each cluster")
plt.tight_layout()
plt.show()


#%% 9. Do the clusters line up with 3-year survival?
# Only samples with a known 3-year outcome (died <=3 yr or alive at 3 yr) are used here.
 

surv = pd.DataFrame({"cluster": km_labels, "OS_3yr": metadata["OS_3yr"].values}, index=metadata.index)
surv = surv[labeled.values]
surv["died"] = (surv["OS_3yr"] == "Died <=3 yr").astype(int)

summary = surv.groupby("cluster").agg(n_labeled=("died", "size"), death_rate_3yr=("died", "mean")).round(2)
print("\n3-year death rate by k-means cluster:")
print(summary.to_string())
print(f"Overall 3-year death rate: {surv['died'].mean():.2f}")

# Bar plot of 3-year death rate per cluster (dashed line = overall rate)
plt.figure(figsize=(6, 4))
sns.barplot(x=summary.index, y=summary["death_rate_3yr"], color="red")
plt.axhline(surv["died"].mean(), color="k", linestyle="--", label="Overall")
for i, (n, r) in enumerate(zip(summary["n_labeled"], summary["death_rate_3yr"])):
    plt.text(i, r + 0.01, f"n={n}", ha="center", fontsize=8)
plt.xlabel("K-means cluster")
plt.ylabel("Fraction who died within 3 years")
plt.ylim(0, 1)
plt.legend()
plt.title("3-year mortality by cluster")
plt.tight_layout()
plt.show()

#%% 10. Adjusted Rand index (0 = random, 1 = identical)
# How strongly clusters track stage vs. survival

ari_stage = adjusted_rand_score(metadata.loc[has_stage, "stage_group"], km_labels[has_stage])
ari_os = adjusted_rand_score(surv["OS_3yr"], surv["cluster"])
print(f"\nAdjusted Rand index, clusters vs. tumor stage: {ari_stage:.3f}")
print(f"Adjusted Rand index, clusters vs. 3-year OS (labeled only): {ari_os:.3f}")

# 3-year death rate by tumor stage (context for the cluster comparison above)
print("\n3-year death rate by tumor stage (labeled only):")
print(metadata.loc[labeled].groupby("stage_group")["OS_3yr"].apply(lambda s: (s == "Died <=3 yr").mean()).round(2).to_string())