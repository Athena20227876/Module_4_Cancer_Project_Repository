# part1_PCA_clustering.py
# BME 2315 Fall 2026, Module 4, Part 1: PCA and clustering of TCGA RNA-seq data (example template)
# Example question: Do genes from the "Resisting Cell Death" hallmark separate cancer types?
# Modify this script based on your own project question (cancer type(s) and cancer hallmark of interest)

#%% Import required packages. 'pip install scikit-learn' if you don't have it yet.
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


#%% 1. Load data
expression = pd.read_csv('train_expression_log2TPM.csv', index_col=0)  # training TCGA expression data
metadata = pd.read_csv("train_metadata.csv", index_col=0)  # training metadata
hallmarks = pd.read_csv("hallmark_genes_core.csv") # one column per hallmark

for header in expression.columns:
    print(header)

for header in metadata.columns:
    print(header)

for header in hallmarks.columns:
    print(header)

print("Hallmarks availible:", list(hallmarks.columns))
print(f"Expression matrix: {expression.shape[0]} samples x {expression.shape[1]} genes")

#%%  2. Filter genes based on hallmark and samples based on metadata
HALLMARK = "Tissue Invasion and Metastasis"           # only focuses on Tissue and Invasion column in hallmark_genes_core.csv
CANCER_TYPES = None   # None = keep all cancer types, or a list like ["HNSC", "LUSC"]
genes = hallmarks[HALLMARK].dropna()        # drop the NA values in hallmark column
genes = genes[genes.isin(expression.columns)] # keep only genes in expression data
X = expression[genes]                       # expression data for selected hallmark
metadata = metadata.loc[X.index]               # match metadata rows to expression rows using the sample ID

print(f"{X.shape[1]} genes, {X.shape[0]} samples") # print the number of genes and samples

if CANCER_TYPES is not None:
    keep = metadata["cancer_type"].isin(CANCER_TYPES)
    X, metadata = X[keep], metadata[keep]

print(f"\nHallmarks used: 1 ({HALLMARK})")
print(f"{X.shape[1]} genes, {X.shape[0]} samples")
print(f"{metadata['cancer_type'].nunique()} cancer types. Patients per cancer type:\n" + metadata["cancer_type"].value_counts().to_string())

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


#%% 4. Plot the top 10 most highly expressed genes across samples
top10 = X.mean().nlargest(10).index 
sns.boxplot(data=X[top10], fliersize=0.5)
plt.xlabel("Gene")
plt.ylabel("Expression (log2(TPM))")
plt.xticks(rotation=45)
plt.title("Top 10 most highly expressed genes\n(" + HALLMARK + ")")
plt.tight_layout()
plt.show()

#%% 5. Perform PCA (genes are z-scored first)
Z = StandardScaler().fit_transform(X) # z-score each gene before PCA
pca = PCA(n_components=10) # create PCA model based on selected number of principal components 
PCs = pd.DataFrame(pca.fit_transform(Z), index=X.index, columns=[f"PC{i+1}" for i in range(10)]) # get the PCA scores for each sample and store in a DataFrame
variance_explained = pca.explained_variance_ratio_ * 100   # % variance explained by each PCA

#%% 6. K-means: elbow and silhouette plots to choose K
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

# Choose K. The silhouette score is highest at k = 4 (~0.28) for the all-cancer dataset,
# and the elbow plot has no sharp elbow, so we use K = 4. Re-check this if you change CANCER_TYPES or HALLMARK.
K = 4


#%% 7. Hierarchical clustering (euclidean distance, ward linkage)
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
sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="cluster", palette=sns.color_palette("tab10", K), s=18, alpha=0.7)
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(title="Cluster")
plt.title(f"Hierarchical clusters, K = {K}")
plt.tight_layout()
plt.show()


#%% 8. Final k-means model
# During fitting, the centroids are updated repeatedly: samples are assigned to the nearest centroid,
# each centroid moves to the mean of its samples, and this repeats until assignments stop changing.
# After fitting, the centroids are fixed (one row per cluster, one column per PC).
kmeans = KMeans(n_clusters=K, n_init=10, random_state=0).fit(PCs)
km_labels = kmeans.labels_
centroids = kmeans.cluster_centers_[:, :2]   # PC1 and PC2 coordinates of each centroid, for plotting

# Scatterplot colored by the k-means clusters
plot_df = PCs[["PC1", "PC2"]].assign(cluster=km_labels)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="cluster", palette=sns.color_palette("tab10", K), s=18, alpha=0.7)
plt.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=150, color="black", edgecolor="white", label="Centroid", zorder=3)
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(title="Cluster")
plt.title(f"K-means clusters, K = {K}")
plt.tight_layout()
plt.show()


#%% 9. Do the clusters line up with cancer type?
ct = pd.crosstab(km_labels, metadata["cancer_type"], normalize="index")   # each row sums to 1
plt.figure(figsize=(10, 3.5))
sns.heatmap(ct, vmin=0, vmax=1, cmap="viridis", cbar_kws={"label": "Fraction of cluster"})
plt.xlabel("cancer_type")
plt.ylabel("K-means cluster")
plt.title("Cancer type composition of each cluster")
plt.tight_layout()
plt.show()


#%% 10. Do the clusters line up with 3-year survival?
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
sns.barplot(x=summary.index, y=summary["death_rate_3yr"], color="#d62728")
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

# How strongly do the clusters track cancer type vs. survival? (adjusted Rand index: 0 = random, 1 = identical)
ari_cancer = adjusted_rand_score(metadata["cancer_type"], km_labels)
ari_os = adjusted_rand_score(surv["OS_3yr"], surv["cluster"])
print(f"\nAdjusted Rand index, clusters vs. cancer type: {ari_cancer:.3f}")
print(f"Adjusted Rand index, clusters vs. 3-year OS (labeled only): {ari_os:.3f}")