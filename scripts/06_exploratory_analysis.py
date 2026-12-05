
"""
DineSense Analytics
Stage 6: Exploratory Data Analysis

Detailed analysis of training observations only.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "reports" / "results"
FIGURES_DIR = ROOT / "reports" / "figures" / "eda"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

sns.set_theme(style="whitegrid", context="notebook")

df = pd.read_csv(
    DATA_DIR / "dinesense_train.csv",
    parse_dates=["review_date"]
)

FEATURES = [
    "log_prior_review_count",
    "historical_mean_rating",
    "historical_negative_rate",
    "recent_mean_rating",
    "recent_negative_rate",
    "previous_rating",
    "historical_rating_std",
    "rating_trend"
]

TARGET = "negative_review"


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


print("=" * 65)
print("DINESENSE EXPLORATORY DATA ANALYSIS")
print("=" * 65)

print("\nTraining observations:", len(df))

# --------------------------------------------------
# 1. Descriptive statistics
# --------------------------------------------------

descriptive = df[FEATURES].describe().T

descriptive["skewness"] = df[FEATURES].skew()
descriptive["kurtosis"] = df[FEATURES].kurtosis()

descriptive.to_csv(
    RESULTS_DIR / "eda_descriptive_statistics.csv"
)

print("\nDESCRIPTIVE STATISTICS")
print(descriptive.round(4).to_string())

# --------------------------------------------------
# 2. Target distribution
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 5))

sns.countplot(
    data=df,
    x=TARGET,
    ax=ax
)

ax.set_title("Training Outcome Distribution")
ax.set_xticks([0, 1])
ax.set_xticklabels(["Non-negative", "Negative"])
ax.set_xlabel("Customer rating outcome")
ax.set_ylabel("Number of reviews")

save_figure(fig, "01_target_distribution.png")

# --------------------------------------------------
# 3. Feature distributions
# --------------------------------------------------

fig, axes = plt.subplots(4, 2, figsize=(14, 16))

for feature, ax in zip(FEATURES, axes.flat):

    sns.histplot(
        data=df,
        x=feature,
        bins=30,
        ax=ax
    )

    ax.set_title(feature.replace("_", " ").title())

save_figure(fig, "02_feature_distributions.png")

# --------------------------------------------------
# 4. Q-Q plots and normality
# --------------------------------------------------

continuous_features = [
    "log_prior_review_count",
    "historical_mean_rating",
    "historical_rating_std",
    "rating_trend"
]

normality_results = []

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for feature, ax in zip(
    continuous_features, axes.flat
):

    values = df[feature].dropna()

    sample = values.sample(
        n=min(5000, len(values)),
        random_state=SEED
    )

    statistic, p_value = stats.shapiro(sample)

    normality_results.append({
        "feature": feature,
        "sample_size": len(sample),
        "shapiro_statistic": statistic,
        "p_value": p_value,
        "skewness": values.skew()
    })

    stats.probplot(
        sample,
        dist="norm",
        plot=ax
    )

    ax.set_title(feature.replace("_", " ").title())

save_figure(fig, "03_qq_plots.png")

normality = pd.DataFrame(normality_results)

normality.to_csv(
    RESULTS_DIR / "eda_normality_tests.csv",
    index=False
)

print("\nNORMALITY TESTS")
print(normality.to_string(index=False))

# --------------------------------------------------
# 5. Count variable analysis
# --------------------------------------------------

count_results = []

count_variables = [
    "prior_review_count",
    "useful_votes",
    "funny_votes",
    "cool_votes"
]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for column, ax in zip(count_variables, axes.flat):

    values = df[column].dropna()

    mean = values.mean()
    variance = values.var()

    count_results.append({
        "variable": column,
        "mean": mean,
        "variance": variance,
        "variance_mean_ratio": (
            variance / mean if mean > 0 else np.nan
        ),
        "zero_percentage": values.eq(0).mean() * 100,
        "maximum": values.max()
    })

    sns.histplot(
        np.log1p(values),
        bins=30,
        ax=ax
    )

    ax.set_title(column.replace("_", " ").title())
    ax.set_xlabel("log(1 + count)")

save_figure(fig, "04_count_distributions.png")

count_summary = pd.DataFrame(count_results)

count_summary.to_csv(
    RESULTS_DIR / "eda_count_statistics.csv",
    index=False
)

print("\nCOUNT VARIABLE STATISTICS")
print(count_summary.round(4).to_string(index=False))

# --------------------------------------------------
# 6. Correlation analysis
# --------------------------------------------------

pearson = df[FEATURES + [TARGET]].corr(
    method="pearson"
)

spearman = df[FEATURES + [TARGET]].corr(
    method="spearman"
)

pearson.to_csv(
    RESULTS_DIR / "eda_pearson_correlation.csv"
)

spearman.to_csv(
    RESULTS_DIR / "eda_spearman_correlation.csv"
)

fig, ax = plt.subplots(figsize=(13, 11))

sns.heatmap(
    spearman,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    ax=ax
)

ax.set_title("Spearman Correlation Matrix")

save_figure(fig, "05_correlation_matrix.png")

print("\nCORRELATION WITH NEGATIVE OUTCOME")

print(
    spearman[TARGET]
    .drop(TARGET)
    .sort_values()
    .round(4)
    .to_string()
)

# --------------------------------------------------
# 7. Multicollinearity assessment
# --------------------------------------------------

# rating_trend is an exact linear combination
# of recent_mean_rating and historical_mean_rating.

vif_features = [
    feature for feature in FEATURES
    if feature != "rating_trend"
]

X = df[vif_features].copy()

X.insert(0, "intercept", 1.0)

vif = pd.DataFrame({
    "feature": X.columns,
    "VIF": [
        variance_inflation_factor(
            X.to_numpy(), i
        )
        for i in range(X.shape[1])
    ]
})

vif.to_csv(
    RESULTS_DIR / "eda_vif.csv",
    index=False
)

print("\nVARIANCE INFLATION FACTORS")
print(vif.round(4).to_string(index=False))

# --------------------------------------------------
# 8. Outlier investigation
# --------------------------------------------------

outlier_results = []

fig, axes = plt.subplots(4, 2, figsize=(14, 16))

for feature, ax in zip(FEATURES, axes.flat):

    q1 = df[feature].quantile(0.25)
    q3 = df[feature].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    flagged = (
        (df[feature] < lower)
        | (df[feature] > upper)
    )

    outlier_results.append({
        "feature": feature,
        "lower_fence": lower,
        "upper_fence": upper,
        "flagged_observations": int(flagged.sum()),
        "flagged_percentage": flagged.mean() * 100
    })

    sns.boxplot(
        data=df,
        x=TARGET,
        y=feature,
        ax=ax
    )

    ax.set_title(feature.replace("_", " ").title())
    ax.set_xlabel("Negative outcome")

save_figure(fig, "06_outlier_boxplots.png")

outliers = pd.DataFrame(outlier_results)

outliers.to_csv(
    RESULTS_DIR / "eda_outliers.csv",
    index=False
)

print("\nIQR OUTLIER INVESTIGATION")
print(outliers.round(4).to_string(index=False))

# --------------------------------------------------
# 9. Outcome relationships
# --------------------------------------------------

relationship = df.groupby(TARGET)[FEATURES].mean().T

relationship.columns = [
    "non_negative_mean",
    "negative_mean"
]

relationship["difference"] = (
    relationship["negative_mean"]
    - relationship["non_negative_mean"]
)

relationship.to_csv(
    RESULTS_DIR / "eda_outcome_relationships.csv"
)

print("\nFEATURE MEANS BY OUTCOME")
print(relationship.round(4).to_string())

# --------------------------------------------------
# 10. Preliminary hypothesis tests
# --------------------------------------------------

# Restaurant-level aggregation reduces the
# independence problem of repeated reviews.

restaurant_summary = df.groupby(
    "restaurant_id"
).agg(
    mean_historical_rating=(
        "historical_mean_rating", "mean"
    ),
    mean_historical_negative_rate=(
        "historical_negative_rate", "mean"
    ),
    observed_negative_rate=(
        TARGET, "mean"
    ),
    observations=(TARGET, "size")
).reset_index()

restaurant_summary = restaurant_summary.loc[
    restaurant_summary["observations"] >= 10
].copy()

hypothesis_results = []

hypothesis_features = [
    "mean_historical_rating",
    "mean_historical_negative_rate"
]

for feature in hypothesis_features:

    x = restaurant_summary[feature]
    y = restaurant_summary["observed_negative_rate"]

    pearson_r, pearson_p = stats.pearsonr(x, y)

    spearman_r, spearman_p = stats.spearmanr(x, y)

    hypothesis_results.append({
        "feature": feature,
        "restaurants": len(restaurant_summary),
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p
    })

hypotheses = pd.DataFrame(hypothesis_results)

hypotheses.to_csv(
    RESULTS_DIR / "eda_hypothesis_tests.csv",
    index=False
)

print("\nPRELIMINARY HYPOTHESIS TESTS")
print(hypotheses.to_string(index=False))

# --------------------------------------------------
# 11. Temporal trends
# --------------------------------------------------

df["year"] = df["review_date"].dt.year

annual = df.groupby("year").agg(
    reviews=(TARGET, "size"),
    negative_rate=(TARGET, "mean")
).reset_index()

annual["negative_percentage"] = (
    annual["negative_rate"] * 100
)

annual.to_csv(
    RESULTS_DIR / "eda_annual_trends.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(11, 5))

sns.lineplot(
    data=annual,
    x="year",
    y="negative_percentage",
    marker="o",
    ax=ax
)

ax.set_title("Annual Negative Review Prevalence")
ax.set_ylabel("Negative reviews (%)")

save_figure(fig, "07_annual_negative_trend.png")

print("\nANNUAL REVIEW TRENDS")
print(annual.round(4).to_string(index=False))

# --------------------------------------------------
# 12. Historical rating and negative risk
# --------------------------------------------------

df["historical_rating_band"] = pd.cut(
    df["historical_mean_rating"],
    bins=[0, 2, 3, 4, 5],
    labels=["1-2", ">2-3", ">3-4", ">4-5"],
    include_lowest=True
)

risk = df.groupby(
    "historical_rating_band",
    observed=True
).agg(
    observations=(TARGET, "size"),
    negative_rate=(TARGET, "mean")
).reset_index()

risk["negative_percentage"] = (
    risk["negative_rate"] * 100
)

risk.to_csv(
    RESULTS_DIR / "eda_rating_risk.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(8, 5))

sns.barplot(
    data=risk,
    x="historical_rating_band",
    y="negative_percentage",
    ax=ax
)

ax.set_title("Negative Risk by Historical Rating")
ax.set_xlabel("Historical average rating")
ax.set_ylabel("Negative reviews (%)")

save_figure(fig, "08_historical_rating_risk.png")

print("\nHISTORICAL RATING RISK")
print(risk.round(4).to_string(index=False))

print("\nFigures saved:", FIGURES_DIR)
print("Tables saved:", RESULTS_DIR)

print("\nEXPLORATORY DATA ANALYSIS COMPLETE")
