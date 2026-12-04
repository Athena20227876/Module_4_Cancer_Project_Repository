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
from sklearn.metrics import silhouette_score
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram

OMP_NUM_THREADS=13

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

#%% 5. Perform PCA (genes are z-scoerd first)
Z = StandardScaler().fit_transform(X) # z-score each gene before PCA
pca = PCA(n_components=10) # create PCA model based on selected number of principal components 
PCs = pd.DataFrame(pca.fit_transform(Z), index=X.index, columns=[f"PC{i+1}" for i in range(10)]) # get the PCA scores for each sample and store in a DataFrame
variance_explained = pca.explained_variance_ratio_ * 100   # % variance explained by each PCA

print("\n% variance explained by each PC:\n", variance_explained.round(2))
print(f"Top 10 PCs together: {variance_explained.sum():.1f}%")

# Bar plot of % variance explained by each PC
plt.bar(PCs.columns, variance_explained)
plt.xlabel("Principal component")
plt.ylabel("% variance explained")
plt.title("Variance explained by each PC")
plt.tight_layout()
plt.show()

#%% 6a. Make scatterplot of PCA results, colored by metadata category
metadata_label = "cancer_type" # label by cancer_type
plt.figure(figsize=(8, 6))
sns.scatterplot(x=PCs["PC1"], y=PCs["PC2"], hue=metadata["cancer_type"], s=12, palette="husl") # plotting PC1 vs. PC2
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, title=metadata_label)
plt.title("PCA colored by " + metadata_label)
plt.tight_layout()
plt.show()

#%% 6b. PCA scatterplot colored by 3-year OS outcome
plt.figure(figsize=(8, 6))
order = ["Excluded", "Alive at 3 yr", "Died <=3 yr"]  # draw gray first, outcome colors on top
for label in order:
    sub = PCs[metadata["OS_3yr"] == label]
    plt.scatter(sub["PC1"], sub["PC2"], s=12, alpha=0.5 if label == "Excluded" else 0.7,
                color=OS_palette[label], label=f"{label} (n={len(sub)})")
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(title=f"{THRESHOLD_YEARS}-year OS")
plt.title(f"PCA colored by {THRESHOLD_YEARS}-year overall survival")
plt.tight_layout()
plt.show()

#%% 6c. Same PCA, only samples with a known 3-year outcome
labeled = metadata["OS_3yr"] != "Excluded"
plt.figure(figsize=(8, 6))
sns.scatterplot(x=PCs.loc[labeled, "PC1"], y=PCs.loc[labeled, "PC2"], hue=metadata.loc[labeled, "OS_3yr"],
                palette=OS_palette, hue_order=["Alive at 3 yr", "Died <=3 yr"], s=14, alpha=0.7)
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(title=f"{THRESHOLD_YEARS}-year OS")
plt.title(f"PCA of labeled samples only (n={labeled.sum()})")
plt.tight_layout()
plt.show()

#%% 7. Plot top 5 positive and top 5 negative loadings for PC1 and PC2
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, pc_index in zip(axes, [0,1]):
    loadings = pd.Series(pca.components_[pc_index], index=X.columns).sort_values()
    pd.concat([loadings.head(5), loadings.tail(5)]).plot.barh(ax=ax)
    ax.set_xlabel(f"PC{pc_index + 1} loading")
    ax.set_ylabel("Gene")
    ax.set_title(f"Genes contributing most to PC{pc_index + 1}")
plt.tight_layout()
plt.show()

#%% 8. How much of each PC explained by cancer type vs. survival
def eta_squared(values, groups):
    grand = values.mean()
    ss_between = sum(len(v) * (v.mean() - grand) ** 2 for _, v in values.groupby(groups))
    return ss_between / ((values - grand) ** 2).sum()

rows = []
for pc in ["PC1", "PC2", "PC3", "PC4"]:
    rows.append({"PC": pc, "cancer_type": eta_squared(PCs[pc], metadata["cancer_type"]), 
                 "3-yr OS (labeled only)": eta_squared(PCs.loc[labeled, pc],
                 metadata.loc[labeled, "OS_3yr"]),})

print("\nFraction of each PC's variance explained by group:")
print(pd.DataFrame(rows).set_index("PC").round(3).to_string())