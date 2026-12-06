
"""
DineSense Analytics
Milestone 4.3:
NLP Interpretation and Indirect Predictive Integration
"""

import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==================================================
# 1. Configuration
# ==================================================

START = time.perf_counter()

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "reports" / "results"
MODELS = ROOT / "models"

FIGURES = ROOT / "reports" / "figures" / "nlp_integration"

FIGURES.mkdir(parents=True, exist_ok=True)

SEED = 42
BOOTSTRAP_REPETITIONS = 1000

CUTOFF = pd.Timestamp("2020-02-15 22:40:54")

print("=" * 70)
print("DINESENSE NLP INTERPRETATION AND INTEGRATION")
print("=" * 70)

# ==================================================
# 2. Protect frozen predictive models
# ==================================================

def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


protected_models = [

    MODELS / "dinesense_Stat_model.pkl",

    MODELS / "dinesense_ML_model.pkl",

    MODELS / "dinesense_recommended_model.pkl"
]

for path in protected_models:

    assert path.exists(), f"Missing model: {path}"


original_hashes = {

    path.name: file_hash(path)

    for path in protected_models
}

# ==================================================
# 3. Load development-period cluster assignments
# ==================================================

assignments = pd.read_csv(

    DATA / "dinesense_cluster_assignments.csv"
)

assignments["review_date"] = pd.to_datetime(

    assignments["review_date"]
)

assert assignments["review_id"].is_unique

assert assignments["review_date"].max() <= CUTOFF

assert set(assignments["cluster"].unique()) == set(range(9))

assert (

    assignments["negative_review"]

    == (assignments["stars"] <= 2).astype(int)

).all()

overall_rate = float(

    assignments["negative_review"].mean()
)

print("\nCORPUS VALIDATION")

print("Documents:", len(assignments))

print(
    "Restaurants:",
    assignments["restaurant_id"].nunique()
)

print(
    "Overall negative prevalence:",
    round(overall_rate, 6)
)

# ==================================================
# 4. Human interpretation of cluster vocabulary
# ==================================================

theme_metadata = {

    0: {

        "theme": "Bar, beverages and nightlife",

        "evidence": "bar, drink, cocktail, bartender, music",

        "confidence": "High",

        "recommendation":
            "Monitor beverage service, staffing and "
            "customer experience during busy periods."
    },

    1: {

        "theme": "Service delays and complaint handling",

        "evidence": "order, wait, minute, ask, manager",

        "confidence": "High",

        "recommendation":
            "Investigate order turnaround times, "
            "customer communication and complaint "
            "escalation procedures."
    },

    2: {

        "theme": "Burgers and fast-food experiences",

        "evidence": "burger, fry, milkshake, bun, patty",

        "confidence": "High",

        "recommendation":
            "Monitor preparation consistency, "
            "order accuracy and service speed."
    },

    3: {

        "theme": "Mexican cuisine",

        "evidence": "taco, salsa, tortilla, guacamole",

        "confidence": "High",

        "recommendation":
            "Monitor menu consistency and customer "
            "feedback on food preparation."
    },

    4: {

        "theme": "General food and menu experiences",

        "evidence": "chicken, meat, bread, sauce, flavor",

        "confidence": "Moderate",

        "recommendation":
            "Review food consistency, menu quality "
            "and customer feedback across dishes."
    },

    5: {

        "theme": "Specialty dining and tasting menus",

        "evidence": "hummus, lamb, menu, course, dessert",

        "confidence": "Moderate",

        "recommendation":
            "Investigate successful dining practices "
            "without assuming they generalise across "
            "all restaurants."
    },

    6: {

        "theme": "Pizza dining experiences",

        "evidence": "pizza, crust, slice, pepperoni",

        "confidence": "High",

        "recommendation":
            "Investigate pizza preparation consistency, "
            "order accuracy and customer expectations."
    },

    7: {

        "theme": "Positive service and dining experiences",

        "evidence": "friendly, staff, excellent, service",

        "confidence": "High",

        "recommendation":
            "Identify and reinforce practices associated "
            "with positive customer experiences."
    },

    8: {

        "theme": "Breakfast and brunch experiences",

        "evidence": "breakfast, egg, bacon, brunch, toast",

        "confidence": "High",

        "recommendation":
            "Maintain breakfast quality and monitor "
            "service performance during peak periods."
    }
}

# ==================================================
# 5. Calculate theme statistics
# ==================================================

rows = []

for cluster, metadata in theme_metadata.items():

    subset = assignments.loc[

        assignments["cluster"] == cluster
    ]

    count = len(subset)

    negative_count = int(

        subset["negative_review"].sum()
    )

    negative_rate = float(

        subset["negative_review"].mean()
    )

    restaurant_shares = (

        subset["restaurant_id"]

        .value_counts(normalize=True)
    )

    concentration_hhi = float(

        (restaurant_shares ** 2).sum()
    )

    largest_restaurant_share = float(

        restaurant_shares.max()
    )

    rows.append({

        "cluster": cluster,

        **metadata,

        "documents": count,

        "restaurants":
            subset["restaurant_id"].nunique(),

        "negative_documents": negative_count,

        "negative_rate": negative_rate,

        "mean_stars": float(subset["stars"].mean()),

        "corpus_share": count / len(assignments),

        "share_of_negative_documents":

            negative_count /

            assignments["negative_review"].sum(),

        "relative_prevalence":

            negative_rate / overall_rate,

        "prevalence_difference":

            negative_rate - overall_rate,

        "largest_restaurant_share":

            largest_restaurant_share,

        "restaurant_concentration_hhi":

            concentration_hhi,

        "effective_restaurant_count":

            1 / concentration_hhi
    })

themes = pd.DataFrame(rows)

# ==================================================
# 6. Restaurant-cluster bootstrap
# ==================================================

# Resample restaurants rather than individual
# reviews to account for within-restaurant dependence.
#
# These intervals are conditional on the fitted
# clustering solution. They do not capture
# uncertainty from refitting K-Means.

restaurant_ids = sorted(

    assignments["restaurant_id"].unique()
)

cluster_ids = list(range(9))

document_counts = pd.crosstab(

    assignments["restaurant_id"],

    assignments["cluster"]

).reindex(

    index=restaurant_ids,

    columns=cluster_ids,

    fill_value=0

).to_numpy()

negative_counts = pd.crosstab(

    assignments.loc[

        assignments["negative_review"] == 1,

        "restaurant_id"
    ],

    assignments.loc[

        assignments["negative_review"] == 1,

        "cluster"
    ]

).reindex(

    index=restaurant_ids,

    columns=cluster_ids,

    fill_value=0

).to_numpy()

rng = np.random.default_rng(SEED)

bootstrap_rates = np.full(

    (BOOTSTRAP_REPETITIONS, 9),

    np.nan
)

bootstrap_relative = np.full(

    (BOOTSTRAP_REPETITIONS, 9),

    np.nan
)

for iteration in range(BOOTSTRAP_REPETITIONS):

    sampled = rng.integers(

        0,

        len(restaurant_ids),

        size=len(restaurant_ids)
    )

    total = document_counts[sampled].sum(axis=0)

    negatives = negative_counts[sampled].sum(axis=0)

    rates = np.divide(

        negatives,

        total,

        out=np.full(9, np.nan),

        where=total > 0
    )

    sampled_overall_rate = (

        negatives.sum() / total.sum()
    )

    bootstrap_rates[iteration] = rates

    if sampled_overall_rate > 0:

        bootstrap_relative[iteration] = (

            rates / sampled_overall_rate
        )

themes["negative_rate_lower_95"] = np.nanpercentile(

    bootstrap_rates, 2.5, axis=0
)

themes["negative_rate_upper_95"] = np.nanpercentile(

    bootstrap_rates, 97.5, axis=0
)

themes["relative_prevalence_lower_95"] = np.nanpercentile(

    bootstrap_relative, 2.5, axis=0
)

themes["relative_prevalence_upper_95"] = np.nanpercentile(

    bootstrap_relative, 97.5, axis=0
)

print("\nBOOTSTRAP COMPLETED")

print("Repetitions:", BOOTSTRAP_REPETITIONS)

print("Resampling unit: restaurant")

# ==================================================
# 7. Management priority
# ==================================================

# Priority rules are operational heuristics,
# not validated causal or statistical thresholds.

def assign_priority(row):

    if row["relative_prevalence"] >= 2:

        return "High investigation priority"

    if row["relative_prevalence"] > 1:

        return "Targeted investigation"

    if row["relative_prevalence"] < 0.5:

        return "Potential positive benchmark"

    return "Routine monitoring"


themes["management_priority"] = themes.apply(

    assign_priority,

    axis=1
)

themes = themes.sort_values(

    "negative_rate",

    ascending=False
).reset_index(drop=True)

print("\nINTERPRETED CUSTOMER FEEDBACK THEMES")

display_columns = [

    "cluster",

    "theme",

    "documents",

    "negative_rate",

    "negative_rate_lower_95",

    "negative_rate_upper_95",

    "relative_prevalence"
]

print(

    themes[display_columns]

    .round(4)

    .to_string(index=False)
)

themes.to_csv(

    RESULTS / "nlp_interpreted_themes.csv",

    index=False
)

# ==================================================
# 8. Restaurant concentration assessment
# ==================================================

print("\nRESTAURANT CONCENTRATION")

concentration_columns = [

    "cluster",

    "restaurants",

    "largest_restaurant_share",

    "restaurant_concentration_hhi",

    "effective_restaurant_count"
]

print(

    themes[concentration_columns]

    .round(4)

    .to_string(index=False)
)

themes[concentration_columns].to_csv(

    RESULTS / "nlp_restaurant_concentration.csv",

    index=False
)

# ==================================================
# 9. Link text with structured development data
# ==================================================

train = pd.read_csv(

    DATA / "dinesense_train.csv"
)

validation = pd.read_csv(

    DATA / "dinesense_validation.csv"
)

structured = pd.concat(

    [train, validation],

    ignore_index=True
)

assert structured["review_id"].is_unique

structured["review_date"] = pd.to_datetime(

    structured["review_date"]
)

assert structured["review_date"].max() <= CUTOFF

predictors = [

    "historical_mean_rating",

    "historical_negative_rate",

    "recent_mean_rating",

    "recent_negative_rate",

    "historical_rating_std",

    "rating_trend",

    "prior_review_count"
]

structured_columns = [

    "review_id",

    "restaurant_id",

    "review_date",

    "negative_review"

] + predictors

linked = assignments.merge(

    structured[structured_columns],

    on="review_id",

    how="inner",

    suffixes=("_text", "_structured"),

    validate="one_to_one"
)

assert len(linked) > 0

assert (

    linked["restaurant_id_text"]

    == linked["restaurant_id_structured"]

).all()

assert (

    linked["review_date_text"]

    == linked["review_date_structured"]

).all()

assert (

    linked["negative_review_text"]

    == linked["negative_review_structured"]

).all()

linkage_rate = len(linked) / len(assignments)

print("\nSTRUCTURED-TEXT LINKAGE")

print("Text documents:", len(assignments))

print("Successfully linked:", len(linked))

print(

    "Linkage percentage:",

    round(linkage_rate * 100, 2)
)

print(

    "Unmatched text documents:",

    len(assignments) - len(linked)
)

# ==================================================
# 10. Contextual relationship with historical risk
# ==================================================

# The cluster describes the current review.
# Historical predictors precede that review.
#
# This is retrospective contextual analysis,
# not the addition of future text to a model.

context = linked.groupby("cluster").agg(

    linked_documents=("review_id", "count"),

    observed_negative_rate=(

        "negative_review_text", "mean"
    ),

    historical_mean_rating=(

        "historical_mean_rating", "mean"
    ),

    historical_negative_rate=(

        "historical_negative_rate", "mean"
    ),

    recent_mean_rating=(

        "recent_mean_rating", "mean"
    ),

    recent_negative_rate=(

        "recent_negative_rate", "mean"
    ),

    historical_rating_std=(

        "historical_rating_std", "mean"
    ),

    mean_rating_trend=(

        "rating_trend", "mean"
    )

).reset_index()

context = context.merge(

    themes[["cluster", "theme"]],

    on="cluster",

    validate="one_to_one"
)

print("\nHISTORICAL RISK AND NLP CONTEXT")

print(

    context.round(4).to_string(index=False)
)

context.to_csv(

    RESULTS / "nlp_structured_context.csv",

    index=False
)

# ==================================================
# 11. Figure: theme risk with confidence intervals
# ==================================================

plot_data = themes.sort_values("negative_rate")

values = plot_data["negative_rate"].to_numpy()

lower = plot_data["negative_rate_lower_95"].to_numpy()

upper = plot_data["negative_rate_upper_95"].to_numpy()

errors = np.vstack([

    np.maximum(values - lower, 0),

    np.maximum(upper - values, 0)
]) * 100

fig, ax = plt.subplots(figsize=(12, 7))

ax.barh(

    plot_data["theme"],

    values * 100,

    xerr=errors,

    capsize=4
)

ax.axvline(

    overall_rate * 100,

    linestyle="--",

    label="Overall corpus prevalence"
)

ax.set_xlabel("Negative review prevalence (%)")

ax.set_title(

    "Customer Feedback Themes with "
    "Restaurant-Cluster Confidence Intervals"
)

ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURES / "01_theme_risk_intervals.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 12. Figure: negative review contribution
# ==================================================

plot_data = themes.sort_values(

    "negative_documents"
)

fig, ax = plt.subplots(figsize=(12, 7))

ax.barh(

    plot_data["theme"],

    plot_data["negative_documents"]
)

ax.set_xlabel("Number of negative reviews")

ax.set_title(

    "Contribution of Each Theme to Negative Feedback"
)

fig.tight_layout()

fig.savefig(

    FIGURES / "02_negative_feedback_contribution.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 13. Figure: restaurant concentration
# ==================================================

plot_data = themes.sort_values(

    "largest_restaurant_share"
)

fig, ax = plt.subplots(figsize=(12, 7))

ax.barh(

    plot_data["theme"],

    plot_data["largest_restaurant_share"] * 100
)

ax.set_xlabel(

    "Share of cluster documents from largest restaurant (%)"
)

ax.set_title(

    "Restaurant Concentration Across Review Themes"
)

fig.tight_layout()

fig.savefig(

    FIGURES / "03_restaurant_concentration.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 14. Figure: historical rating context
# ==================================================

fig, ax = plt.subplots(figsize=(11, 7))

ax.scatter(

    context["historical_mean_rating"],

    context["observed_negative_rate"] * 100,

    s=np.sqrt(context["linked_documents"]) * 12,

    alpha=0.7
)

for _, row in context.iterrows():

    ax.annotate(

        f"Cluster {int(row['cluster'])}",

        (

            row["historical_mean_rating"],

            row["observed_negative_rate"] * 100
        ),

        xytext=(5, 5),

        textcoords="offset points"
    )

ax.set_xlabel("Mean historical restaurant rating")

ax.set_ylabel("Observed negative reviews (%)")

ax.set_title(

    "Historical Rating Context of Customer Feedback Themes"
)

fig.tight_layout()

fig.savefig(

    FIGURES / "04_historical_rating_context.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 15. Dashboard-ready aggregate recommendations
# ==================================================

dashboard_columns = [

    "cluster",

    "theme",

    "documents",

    "restaurants",

    "negative_rate",

    "negative_rate_lower_95",

    "negative_rate_upper_95",

    "relative_prevalence",

    "management_priority",

    "recommendation",

    "confidence"
]

themes[dashboard_columns].to_csv(

    RESULTS / "dashboard_nlp_insights.csv",

    index=False
)

print("\nSTAKEHOLDER RECOMMENDATIONS")

for _, row in themes.iterrows():

    print("\nTheme:", row["theme"])

    print("Priority:", row["management_priority"])

    print("Action:", row["recommendation"])

# ==================================================
# 16. Verify frozen model integrity
# ==================================================

final_hashes = {

    path.name: file_hash(path)

    for path in protected_models
}

assert original_hashes == final_hashes

print("\nFrozen predictive model integrity: PASSED")

# ==================================================
# 17. Final summary
# ==================================================

highest_risk = themes.iloc[0]

summary = {

    "documents": len(assignments),

    "interpreted_clusters": len(themes),

    "overall_negative_rate": overall_rate,

    "highest_risk_cluster":

        int(highest_risk["cluster"]),

    "highest_risk_theme":

        highest_risk["theme"],

    "highest_risk_negative_rate":

        float(highest_risk["negative_rate"]),

    "highest_risk_relative_prevalence":

        float(highest_risk["relative_prevalence"]),

    "highest_risk_share_of_negative_documents":

        float(highest_risk["share_of_negative_documents"]),

    "structured_text_matches": len(linked),

    "structured_text_linkage_rate": linkage_rate,

    "unmatched_text_documents":

        len(assignments) - len(linked),

    "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,

    "bootstrap_unit": "restaurant",

    "bootstrap_limitation":

        "Intervals are conditional on the fitted "
        "clustering solution.",

    "integration_strategy":

        "Indirect contextual integration",

    "theme_interpretation":

        "Human interpretation of distinctive vocabulary",

    "clustering_limitation":

        "Very weak silhouette separation; "
        "themes are exploratory and overlapping.",

    "concentration_limitation":

        "Some clusters may be influenced by "
        "individual restaurants.",

    "causal_claims_made": False,

    "final_test_partition_loaded": False,

    "predictive_models_modified": False,

    "predictive_accuracy_improvement_claimed": False,

    "frozen_model_integrity_verified": True,

    "processing_seconds":

        round(time.perf_counter() - START, 2)
}

with (

    RESULTS / "nlp_integration_summary.json"

).open("w", encoding="utf-8") as file:

    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)

print("FINAL NLP INTEGRATION SUMMARY")

print("=" * 70)

print(json.dumps(summary, indent=4))

print("\nFour integration figures generated.")

print("Dashboard-ready recommendations saved.")

print("Predictive models remain unchanged.")

print("\nNLP INTEGRATION COMPLETE")
