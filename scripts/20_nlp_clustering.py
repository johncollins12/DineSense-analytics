
"""
DineSense Analytics
Milestone 4.2: Unsupervised Review Clustering
"""

import json
import time
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from scipy import sparse
from scipy.stats import chi2_contingency

from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score
)

# ==================================================
# 1. Configuration
# ==================================================

START = time.perf_counter()

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "reports" / "results"
MODELS = ROOT / "models"

FIGURES = ROOT / "reports" / "figures" / "clustering"

FIGURES.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

SEED = 42
CLUSTER_RANGE = range(2, 11)
STABILITY_SEEDS = [42, 123, 2026]

print("=" * 70)
print("DINESENSE CUSTOMER FEEDBACK CLUSTERING")
print("=" * 70)

# ==================================================
# 2. Load verified NLP artifacts
# ==================================================

df = pd.read_csv(
    DATA / "dinesense_text_processed.csv"
)

X = sparse.load_npz(
    DATA / "dinesense_tfidf_matrix.npz"
)

vectorizer = joblib.load(
    MODELS / "tfidf_vectorizer.pkl"
)

terms = vectorizer.get_feature_names_out()

assert X.shape[0] == len(df)
assert X.shape[1] == len(terms)
assert df["review_id"].is_unique

assert pd.to_datetime(
    df["review_date"]
).max() <= pd.Timestamp(
    "2020-02-15 22:40:54"
)

reconstructed = vectorizer.transform(
    df["processed_text"].fillna("")
)

difference = reconstructed - X

assert (
    difference.nnz == 0
    or np.max(np.abs(difference.data)) < 1e-10
)

# Remove documents with no retained vocabulary.

nonzero_mask = np.asarray(
    X.getnnz(axis=1)
).ravel() > 0

zero_vectors = int(
    (~nonzero_mask).sum()
)

X = X[nonzero_mask]

df = df.loc[
    nonzero_mask
].reset_index(drop=True)

assert len(df) >= 300

print("\nCORPUS VALIDATION")

print("Documents:", len(df))
print("Vocabulary:", X.shape[1])
print("Zero vectors excluded:", zero_vectors)
print("Matrix alignment: PASSED")

# ==================================================
# 3. Dimensionality reduction
# ==================================================

svd = TruncatedSVD(
    n_components=100,
    n_iter=7,
    random_state=SEED
)

X_svd_raw = svd.fit_transform(X)

X_svd = normalize(
    X_svd_raw,
    norm="l2"
)

explained_variance = float(
    svd.explained_variance_ratio_.sum()
)

print("\nDIMENSIONALITY REDUCTION")

print("Original dimensions:", X.shape[1])
print("Reduced dimensions:", X_svd.shape[1])

print(
    "Explained variance ratio:",
    round(explained_variance, 6)
)

# ==================================================
# 4. Compare cluster configurations
# ==================================================

representations = {
    "Direct_TFIDF": X,
    "SVD_TFIDF": X_svd
}

experiments = []

print("\nCLUSTER CONFIGURATION SEARCH")

for representation_name, matrix in representations.items():

    for k in CLUSTER_RANGE:

        fit_start = time.perf_counter()

        model = KMeans(
            n_clusters=k,
            n_init=10,
            max_iter=300,
            random_state=SEED
        )

        labels = model.fit_predict(matrix)

        counts = np.bincount(
            labels,
            minlength=k
        )

        silhouette_native = silhouette_score(
            matrix,
            labels,
            metric="cosine",
            sample_size=min(1500, len(df)),
            random_state=SEED
        )

        # Common original TF-IDF space enables
        # more comparable representation assessment.

        silhouette_common = silhouette_score(
            X,
            labels,
            metric="cosine",
            sample_size=min(1500, len(df)),
            random_state=SEED
        )

        experiments.append({

            "representation": representation_name,

            "clusters": k,

            "inertia": float(model.inertia_),

            "native_silhouette":
                float(silhouette_native),

            "common_tfidf_silhouette":
                float(silhouette_common),

            "minimum_cluster_size":
                int(counts.min()),

            "maximum_cluster_size":
                int(counts.max()),

            "minimum_cluster_fraction":
                float(counts.min() / len(df)),

            "fit_seconds":
                time.perf_counter() - fit_start
        })

        print(
            representation_name,
            "K =", k,
            "| Silhouette =",
            round(silhouette_common, 5),
            "| Smallest cluster =",
            counts.min()
        )

comparison = pd.DataFrame(experiments)

comparison.to_csv(
    RESULTS / "nlp_cluster_comparison.csv",
    index=False
)

# ==================================================
# 5. Select plausible configurations
# ==================================================

# Require at least 3% of documents per cluster.
# This is an operational heuristic, not a
# universal statistical requirement.

eligible = comparison.loc[
    comparison["minimum_cluster_fraction"] >= 0.03
].copy()

if eligible.empty:

    print(
        "WARNING: No configuration met the "
        "minimum cluster size requirement."
    )

    eligible = comparison.copy()

    size_constraint_relaxed = True

else:

    size_constraint_relaxed = False

shortlist = eligible.sort_values(

    "common_tfidf_silhouette",

    ascending=False

).head(4).copy()

# ==================================================
# 6. Cluster stability investigation
# ==================================================

stability_results = []

print("\nCLUSTER STABILITY INVESTIGATION")

for _, row in shortlist.iterrows():

    name = row["representation"]
    k = int(row["clusters"])

    matrix = representations[name]

    label_sets = []

    for seed in STABILITY_SEEDS:

        candidate = KMeans(
            n_clusters=k,
            n_init=10,
            max_iter=300,
            random_state=seed
        )

        label_sets.append(
            candidate.fit_predict(matrix)
        )

    scores = [

        adjusted_rand_score(a, b)

        for a, b in combinations(
            label_sets, 2
        )
    ]

    stability_results.append({

        "representation": name,

        "clusters": k,

        "common_tfidf_silhouette":
            float(row["common_tfidf_silhouette"]),

        "mean_adjusted_rand_index":
            float(np.mean(scores)),

        "minimum_adjusted_rand_index":
            float(np.min(scores)),

        "minimum_cluster_fraction":
            float(row["minimum_cluster_fraction"])
    })

    print(
        name,
        "K =", k,
        "| Mean ARI =",
        round(np.mean(scores), 5)
    )

stability = pd.DataFrame(
    stability_results
)

stability.to_csv(
    RESULTS / "nlp_cluster_stability.csv",
    index=False
)

# ==================================================
# 7. Provisional cluster selection
# ==================================================

# Prefer stable configurations where possible.
# Then maximize common-space silhouette.

stable_candidates = stability.loc[
    stability["mean_adjusted_rand_index"] >= 0.60
]

if stable_candidates.empty:

    selection_pool = stability

    stability_constraint_relaxed = True

else:

    selection_pool = stable_candidates

    stability_constraint_relaxed = False

selected = selection_pool.sort_values(

    [
        "common_tfidf_silhouette",
        "mean_adjusted_rand_index"
    ],

    ascending=False

).iloc[0]

selected_representation = selected[
    "representation"
]

selected_k = int(
    selected["clusters"]
)

selected_matrix = representations[
    selected_representation
]

print("\nPROVISIONAL CLUSTER SELECTION")

print("Representation:", selected_representation)
print("Number of clusters:", selected_k)

print(
    "Common-space silhouette:",
    selected["common_tfidf_silhouette"]
)

print(
    "Mean stability ARI:",
    selected["mean_adjusted_rand_index"]
)

# ==================================================
# 8. Fit selected clustering model
# ==================================================

final_model = KMeans(
    n_clusters=selected_k,
    n_init=10,
    max_iter=300,
    random_state=SEED
)

labels = final_model.fit_predict(
    selected_matrix
)

df["cluster"] = labels

assert len(np.unique(labels)) == selected_k

# ==================================================
# 9. Extract cluster-level vocabulary
# ==================================================

# Calculate mean TF-IDF in the original
# vocabulary space regardless of representation.

global_mean = np.asarray(
    X.mean(axis=0)
).ravel()

term_rows = []
cluster_rows = []

for cluster_id in range(selected_k):

    mask = labels == cluster_id

    cluster_df = df.loc[mask]

    cluster_mean = np.asarray(
        X[mask].mean(axis=0)
    ).ravel()

    top_indices = np.argsort(
        cluster_mean
    )[-15:][::-1]

    # Contrastive vocabulary:
    # emphasize terms disproportionately
    # represented in a cluster.

    contrast = (
        cluster_mean - global_mean
    )

    distinctive_indices = np.argsort(
        contrast
    )[-15:][::-1]

    for rank, index in enumerate(
        top_indices, start=1
    ):

        term_rows.append({

            "cluster": cluster_id,

            "term_type": "high_mean_tfidf",

            "rank": rank,

            "term": terms[index],

            "weight":
                float(cluster_mean[index])
        })

    for rank, index in enumerate(
        distinctive_indices, start=1
    ):

        term_rows.append({

            "cluster": cluster_id,

            "term_type": "distinctive",

            "rank": rank,

            "term": terms[index],

            "weight":
                float(contrast[index])
        })

    cluster_rows.append({

        "cluster": cluster_id,

        "documents": int(mask.sum()),

        "corpus_percentage":
            float(100 * mask.mean()),

        "restaurants":
            int(cluster_df["restaurant_id"].nunique()),

        "negative_documents":
            int(cluster_df["negative_review"].sum()),

        "negative_rate":
            float(cluster_df["negative_review"].mean()),

        "mean_stars":
            float(cluster_df["stars"].mean()),

        "mean_processed_words":
            float(cluster_df["processed_word_count"].mean())
    })

cluster_terms = pd.DataFrame(term_rows)

cluster_summary = pd.DataFrame(cluster_rows)

cluster_terms.to_csv(
    RESULTS / "nlp_cluster_terms.csv",
    index=False
)

cluster_summary.to_csv(
    RESULTS / "nlp_cluster_summary.csv",
    index=False
)

print("\nCLUSTER SUMMARY")

print(
    cluster_summary.round(4)
    .to_string(index=False)
)

# Vocabulary is saved locally for inspection.
# Do not automatically print review text,
# personal names or potentially identifying terms.

# ==================================================
# 10. Association with negative ratings
# ==================================================

contingency = pd.crosstab(
    df["cluster"],
    df["negative_review"]
)

chi2, p_value, degrees, expected = (
    chi2_contingency(contingency)
)

n = contingency.to_numpy().sum()

cramers_v = np.sqrt(

    chi2 / (
        n * min(
            contingency.shape[0] - 1,
            contingency.shape[1] - 1
        )
    )
)

association = {

    "chi_square": float(chi2),

    "degrees_of_freedom": int(degrees),

    "naive_p_value": float(p_value),

    "cramers_v": float(cramers_v),

    "minimum_expected_count":
        float(expected.min()),

    "interpretation":
        "Exploratory association only; "
        "restaurant-level dependence is not "
        "accounted for by the ordinary chi-square test."
}

print("\nEXPLORATORY CLUSTER-RATING ASSOCIATION")

print(json.dumps(
    association,
    indent=4
))

# ==================================================
# 11. Save cluster assignments locally
# ==================================================

df[[
    "review_id",
    "restaurant_id",
    "review_date",
    "stars",
    "negative_review",
    "cluster"
]].to_csv(

    DATA / "dinesense_cluster_assignments.csv",

    index=False
)

# ==================================================
# 12. Cluster selection figures
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

for name, group in comparison.groupby(
    "representation"
):

    axes[0].plot(

        group["clusters"],

        group["common_tfidf_silhouette"],

        marker="o",

        label=name
    )

    # Normalize inertia within each
    # representation for visual comparison.

    axes[1].plot(

        group["clusters"],

        group["inertia"] /
        group["inertia"].iloc[0],

        marker="o",

        label=name
    )

axes[0].set_title(
    "Common-Space Silhouette Comparison"
)

axes[0].set_ylabel("Cosine silhouette")
axes[0].set_xlabel("Number of clusters")

axes[1].set_title(
    "Relative Within-Cluster Inertia"
)

axes[1].set_ylabel("Relative inertia")
axes[1].set_xlabel("Number of clusters")

for ax in axes:

    ax.set_xticks(list(CLUSTER_RANGE))
    ax.legend()
    ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(

    FIGURES / "01_cluster_selection.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 13. Two-dimensional cluster visualization
# ==================================================

fig, ax = plt.subplots(
    figsize=(11, 7)
)

for cluster_id in range(selected_k):

    mask = labels == cluster_id

    ax.scatter(

        X_svd_raw[mask, 0],

        X_svd_raw[mask, 1],

        s=12,

        alpha=0.45,

        label=f"Cluster {cluster_id}"
    )

ax.set_xlabel("SVD component 1")
ax.set_ylabel("SVD component 2")

ax.set_title(
    "Customer Review Clusters: 2D Projection"
)

ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURES / "02_cluster_visualization.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 14. Cluster sizes
# ==================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.bar(

    cluster_summary["cluster"].astype(str),

    cluster_summary["documents"]
)

ax.set_xlabel("Cluster")
ax.set_ylabel("Number of documents")
ax.set_title("Customer Feedback Cluster Sizes")

fig.tight_layout()

fig.savefig(

    FIGURES / "03_cluster_sizes.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 15. Negative rating prevalence by cluster
# ==================================================

plot_data = cluster_summary.sort_values(
    "negative_rate",
    ascending=False
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.bar(

    plot_data["cluster"].astype(str),

    plot_data["negative_rate"] * 100
)

ax.axhline(

    df["negative_review"].mean() * 100,

    linestyle="--",

    label="Overall corpus prevalence"
)

ax.set_xlabel("Cluster")
ax.set_ylabel("Negative reviews (%)")

ax.set_title(
    "Negative Rating Prevalence by Review Cluster"
)

ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURES / "04_cluster_negative_rates.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 16. Cluster stability figure
# ==================================================

stability_plot = stability.copy()

stability_plot["configuration"] = (

    stability_plot["representation"]

    + " K="

    + stability_plot["clusters"].astype(str)
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.barh(

    stability_plot["configuration"],

    stability_plot["mean_adjusted_rand_index"]
)

ax.set_xlabel("Mean adjusted Rand index")

ax.set_title(
    "Cluster Stability Across Random Seeds"
)

fig.tight_layout()

fig.savefig(

    FIGURES / "05_cluster_stability.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 17. Save clustering artifacts
# ==================================================

bundle = {

    "model_type": "unsupervised_clustering",

    "algorithm": "KMeans",

    "representation":
        selected_representation,

    "number_of_clusters":
        selected_k,

    "model": final_model,

    "svd": svd,

    "vectorizer": vectorizer,

    "random_seed": SEED,

    "selection_status":
        "Provisional pending semantic review",

    "integration_strategy":
        "Indirect contextual integration"
}

model_path = (
    MODELS / "dinesense_nlp_clustering.pkl"
)

joblib.dump(bundle, model_path)

loaded = joblib.load(model_path)

verification_matrix = X[:20]

if selected_representation == "SVD_TFIDF":

    verification_matrix = normalize(

        loaded["svd"].transform(
            verification_matrix
        ),

        norm="l2"
    )

verified_labels = loaded[
    "model"
].predict(
    verification_matrix
)

np.testing.assert_array_equal(

    verified_labels,

    labels[:20]
)

print("\nSaved clustering model: VERIFIED")

# ==================================================
# 18. Final summary
# ==================================================

summary = {

    "documents": len(df),

    "restaurants":
        int(df["restaurant_id"].nunique()),

    "zero_vectors_excluded":
        zero_vectors,

    "original_dimensions":
        X.shape[1],

    "svd_dimensions":
        X_svd.shape[1],

    "svd_explained_variance":
        explained_variance,

    "configurations_evaluated":
        len(comparison),

    "stability_configurations":
        len(stability),

    "selected_representation":
        selected_representation,

    "selected_clusters":
        selected_k,

    "common_tfidf_silhouette":
        float(selected["common_tfidf_silhouette"]),

    "mean_adjusted_rand_index":
        float(selected["mean_adjusted_rand_index"]),

    "minimum_cluster_fraction":
        float(selected["minimum_cluster_fraction"]),

    "size_constraint_relaxed":
        size_constraint_relaxed,

    "stability_constraint_relaxed":
        stability_constraint_relaxed,

    "selection_status":
        "Provisional pending semantic interpretation",

    "overall_negative_rate":
        float(df["negative_review"].mean()),

    "cluster_rating_association":
        association,

    "saved_model_verified":
        True,

    "final_holdout_text_used":
        False,

    "predictive_models_modified":
        False,

    "processing_seconds":
        round(time.perf_counter() - START, 2)
}

with (

    RESULTS / "nlp_clustering_summary.json"

).open("w", encoding="utf-8") as file:

    json.dump(
        summary,
        file,
        indent=4
    )

print("\n" + "=" * 70)
print("FINAL NLP CLUSTERING SUMMARY")
print("=" * 70)

print(json.dumps(
    summary,
    indent=4
))

print("\nFive clustering figures generated.")
print("Cluster vocabulary saved for local inspection.")
print("Cluster assignments saved locally.")
print("Predictive models remain unchanged.")
print("\nNLP CLUSTERING COMPLETE")
