
"""
DineSense Analytics
Milestone 3.5: Final Held-Out Model Evaluation

Evaluate frozen baseline, statistical and ML models
on the same chronological test observations.

No model fitting or threshold tuning is performed.
"""

import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from scipy.special import expit, logit

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

from sklearn.calibration import calibration_curve

# ==================================================
# 1. Configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "reports" / "results"

FIGURES = (
    ROOT / "reports" / "figures"
    / "final_evaluation"
)

for folder in [RESULTS, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
BOOTSTRAP_REPETITIONS = 1000

TARGET = "negative_review"
GROUP = "restaurant_id"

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

start_time = time.perf_counter()

print("=" * 70)
print("DINESENSE FINAL HELD-OUT MODEL EVALUATION")
print("=" * 70)

# ==================================================
# 2. Verify previous audit
# ==================================================

with (
    RESULTS / "feature_timing_audit_summary.json"
).open(encoding="utf-8") as file:

    audit = json.load(file)

assert audit["audit_status"] == "PASS"
assert audit["total_feature_mismatches"] == 0

print("\nDevelopment feature audit: PASSED")

# ==================================================
# 3. Load frozen models
# ==================================================

model_paths = {

    "Baseline":
        MODELS / "baseline_model.pkl",

    "Enhanced_Logistic_Regression":
        MODELS / "dinesense_Stat_model.pkl",

    "Random_Forest":
        MODELS / "dinesense_ML_model.pkl"
}


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


original_hashes = {

    name: file_hash(path)

    for name, path in model_paths.items()
}

baseline = joblib.load(
    model_paths["Baseline"]
)

statistical = joblib.load(
    model_paths["Enhanced_Logistic_Regression"]
)

machine_learning = joblib.load(
    model_paths["Random_Forest"]
)

thresholds = {

    "Baseline": 0.50,

    "Enhanced_Logistic_Regression":
        statistical["classification_threshold"],

    "Random_Forest":
        machine_learning["classification_threshold"]
}

print("\nFROZEN MODEL THRESHOLDS")

print(
    json.dumps(
        thresholds,
        indent=4
    )
)

# ==================================================
# 4. Load common test partition
# ==================================================

train = pd.read_csv(
    DATA / "dinesense_train.csv",
    parse_dates=["review_date"]
)

validation = pd.read_csv(
    DATA / "dinesense_validation.csv",
    parse_dates=["review_date"]
)

test = pd.read_csv(
    DATA / "dinesense_test.csv",
    parse_dates=[
        "review_date",
        "previous_review_date"
    ]
)

test = test.sort_values(
    ["review_date", "review_id"]
).reset_index(drop=True)

assert len(test) == 7671
assert test["review_id"].is_unique

assert (
    train["review_date"].max()
    < validation["review_date"].min()
)

assert (
    validation["review_date"].max()
    < test["review_date"].min()
)

assert not (
    set(train["review_id"])
    & set(test["review_id"])
)

assert not (
    set(validation["review_id"])
    & set(test["review_id"])
)

assert (
    test["previous_review_date"]
    < test["review_date"]
).all()

assert (
    test["prior_review_count"] >= 5
).all()

assert np.isfinite(
    test[FEATURES].to_numpy()
).all()

assert (
    test[TARGET]
    == (test["stars"] <= 2).astype(int)
).all()

y_test = test[TARGET].to_numpy()

assert len(np.unique(y_test)) == 2

print("\nFINAL TEST DATASET")

print("Observations:", len(test))
print("Restaurants:", test[GROUP].nunique())
print("Start:", test["review_date"].min())
print("End:", test["review_date"].max())

print(
    "Negative reviews:",
    int(y_test.sum())
)

print(
    "Negative prevalence:",
    round(y_test.mean(), 6)
)

# ==================================================
# 5. Prediction functions
# ==================================================

def safe_probability(probabilities):

    return np.clip(
        np.asarray(probabilities, dtype=float),
        1e-10,
        1 - 1e-10
    )


def predict_statistical(bundle, frame):

    design = frame[
        bundle["features"]
    ].copy()

    design["const"] = 1.0

    design["previous_rating_squared"] = (

        design["previous_rating"]

        - bundle["previous_rating_center"]

    ) ** 2

    columns = bundle["design_columns"]

    design = design[columns]

    coefficients = np.array([

        bundle["coefficients"][column]

        for column in columns
    ])

    linear_predictor = (
        design.to_numpy() @ coefficients
    )

    probabilities = expit(

        bundle["calibration_intercept"]

        + bundle["calibration_slope"]
        * linear_predictor
    )

    return safe_probability(probabilities)


def predict_ml(bundle, frame):

    raw = safe_probability(

        bundle["pipeline"].predict_proba(

            frame[bundle["input_features"]]

        )[:, 1]
    )

    probabilities = expit(

        bundle["calibration_intercept"]

        + bundle["calibration_slope"]
        * logit(raw)
    )

    return safe_probability(probabilities)


# ==================================================
# 6. Generate frozen predictions
# ==================================================

probabilities = {

    "Baseline": safe_probability(

        baseline.predict_proba(

            test[list(baseline.feature_names_in_)]

        )[:, 1]
    ),

    "Enhanced_Logistic_Regression":

        predict_statistical(
            statistical,
            test
        ),

    "Random_Forest":

        predict_ml(
            machine_learning,
            test
        )
}

for name, values in probabilities.items():

    assert len(values) == len(test)
    assert np.isfinite(values).all()

    print(
        "\nPredictions generated:",
        name
    )

# ==================================================
# 7. Evaluation metrics
# ==================================================

def evaluate(y, p, threshold):

    predictions = (
        p >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(

        y,
        predictions,
        labels=[0, 1]

    ).ravel()

    both_classes = (
        len(np.unique(y)) == 2
    )

    return {

        "observations": len(y),

        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y, predictions
            )
        ) if both_classes else np.nan,

        "precision": float(
            precision_score(
                y, predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y, predictions,
                zero_division=0
            )
        ),

        "specificity": float(
            tn / (tn + fp)
        ) if tn + fp else np.nan,

        "f1_score": float(
            f1_score(
                y, predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y, p)
        ) if both_classes else np.nan,

        "average_precision": float(
            average_precision_score(y, p)
        ) if both_classes else np.nan,

        "log_loss": float(
            log_loss(y, p, labels=[0, 1])
        ),

        "brier_score": float(
            brier_score_loss(y, p)
        ),

        "mean_predicted_risk": float(
            p.mean()
        ),

        "observed_negative_rate": float(
            y.mean()
        ),

        "alert_rate": float(
            predictions.mean()
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),

        "illustrative_cost": int(
            3 * fn + fp
        )
    }


# ==================================================
# 8. Common model comparison
# ==================================================

comparison_rows = []

for name, p in probabilities.items():

    row = {

        "model": name,

        **evaluate(
            y_test,
            p,
            thresholds[name]
        ),

        "model_size_bytes":
            model_paths[name].stat().st_size
    }

    comparison_rows.append(row)

comparison = pd.DataFrame(
    comparison_rows
).sort_values(
    "log_loss"
).reset_index(drop=True)

baseline_loss = float(

    comparison.loc[

        comparison["model"] == "Baseline",

        "log_loss"

    ].iloc[0]
)

comparison["log_loss_reduction_vs_baseline_pct"] = (

    100 * (

        baseline_loss
        - comparison["log_loss"]

    ) / baseline_loss
)

comparison.to_csv(

    RESULTS / "final_test_model_comparison.csv",

    index=False
)

print("\n" + "=" * 70)
print("FINAL TEST MODEL COMPARISON")
print("=" * 70)

display_columns = [

    "model",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "average_precision",
    "log_loss",
    "brier_score",
    "illustrative_cost"
]

print(

    comparison[display_columns]

    .round(6)

    .to_string(index=False)
)

print("\nCONFUSION MATRIX COUNTS")

print(

    comparison[[

        "model",
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
        "alert_rate"

    ]].round(6).to_string(index=False)
)

# ==================================================
# 9. Restaurant-cluster bootstrap
# ==================================================

# Resample entire restaurants rather than
# individual reviews to preserve clustering.

rng = np.random.default_rng(SEED)

restaurant_groups = [

    np.asarray(indices, dtype=int)

    for indices in test.groupby(GROUP).indices.values()
]

number_of_groups = len(restaurant_groups)

bootstrap_metrics = [

    "roc_auc",
    "average_precision",
    "log_loss",
    "brier_score",
    "f1_score",
    "recall"
]

bootstrap_results = {

    name: {

        metric: []

        for metric in bootstrap_metrics
    }

    for name in probabilities
}

paired_differences = {

    "log_loss_ml_minus_statistical": [],

    "auc_ml_minus_statistical": []
}

successful_repetitions = 0

print("\nRUNNING RESTAURANT-CLUSTER BOOTSTRAP")

for repetition in range(BOOTSTRAP_REPETITIONS):

    sampled_groups = rng.integers(

        0,

        number_of_groups,

        size=number_of_groups
    )

    indices = np.concatenate([

        restaurant_groups[index]

        for index in sampled_groups
    ])

    y = y_test[indices]

    if len(np.unique(y)) < 2:
        continue

    replicate_metrics = {}

    for name, p in probabilities.items():

        metrics = evaluate(

            y,

            p[indices],

            thresholds[name]
        )

        replicate_metrics[name] = metrics

        for metric in bootstrap_metrics:

            bootstrap_results[name][metric].append(

                metrics[metric]
            )

    stat_metrics = replicate_metrics[
        "Enhanced_Logistic_Regression"
    ]

    ml_metrics = replicate_metrics[
        "Random_Forest"
    ]

    paired_differences[
        "log_loss_ml_minus_statistical"
    ].append(

        ml_metrics["log_loss"]

        - stat_metrics["log_loss"]
    )

    paired_differences[
        "auc_ml_minus_statistical"
    ].append(

        ml_metrics["roc_auc"]

        - stat_metrics["roc_auc"]
    )

    successful_repetitions += 1

    if (repetition + 1) % 200 == 0:

        print(

            f"Bootstrap progress: "

            f"{repetition + 1}/"

            f"{BOOTSTRAP_REPETITIONS}"
        )

assert successful_repetitions >= 950

# ==================================================
# 10. Bootstrap confidence intervals
# ==================================================

interval_rows = []

for name, metrics in bootstrap_results.items():

    for metric, values in metrics.items():

        estimate = float(

            comparison.loc[

                comparison["model"] == name,

                metric

            ].iloc[0]
        )

        lower, upper = np.percentile(

            values,

            [2.5, 97.5]
        )

        interval_rows.append({

            "model": name,

            "metric": metric,

            "estimate": estimate,

            "lower_95": float(lower),

            "upper_95": float(upper)
        })

intervals = pd.DataFrame(
    interval_rows
)

intervals.to_csv(

    RESULTS / "final_test_confidence_intervals.csv",

    index=False
)

print("\n95% RESTAURANT-CLUSTER CONFIDENCE INTERVALS")

print(

    intervals.round(6)

    .to_string(index=False)
)

# ==================================================
# 11. Paired model comparison
# ==================================================

paired_rows = []

for metric, values in paired_differences.items():

    lower, upper = np.percentile(

        values,

        [2.5, 97.5]
    )

    original_metric = (

        "log_loss"

        if metric.startswith("log_loss")

        else "roc_auc"
    )

    ml_estimate = float(

        comparison.loc[

            comparison["model"] == "Random_Forest",

            original_metric

        ].iloc[0]
    )

    stat_estimate = float(

        comparison.loc[

            comparison["model"]
            == "Enhanced_Logistic_Regression",

            original_metric

        ].iloc[0]
    )

    paired_rows.append({

        "comparison": metric,

        "observed_difference":
            ml_estimate - stat_estimate,

        "bootstrap_mean_difference":
            float(np.mean(values)),

        "lower_95": float(lower),

        "upper_95": float(upper),

        "interval_contains_zero":
            bool(lower <= 0 <= upper)
    })

paired = pd.DataFrame(paired_rows)

paired.to_csv(

    RESULTS / "paired_model_comparison.csv",

    index=False
)

print("\nPAIRED MODEL DIFFERENCES")

print(

    paired.round(6)

    .to_string(index=False)
)

# ==================================================
# 12. Seen versus unseen restaurants
# ==================================================

training_restaurants = set(
    train[GROUP]
)

seen_mask = test[GROUP].isin(

    training_restaurants

).to_numpy()

subgroup_rows = []

for subgroup, mask in [

    ("Seen_during_training", seen_mask),

    ("Unseen_during_training", ~seen_mask)

]:

    if mask.sum() == 0:
        continue

    for name, p in probabilities.items():

        subgroup_rows.append({

            "subgroup": subgroup,

            "model": name,

            "restaurants":
                test.loc[mask, GROUP].nunique(),

            **evaluate(

                y_test[mask],

                p[mask],

                thresholds[name]
            )
        })

subgroups = pd.DataFrame(subgroup_rows)

subgroups.to_csv(

    RESULTS / "restaurant_generalisation_results.csv",

    index=False
)

print("\nRESTAURANT GENERALISATION")

print(

    subgroups[[

        "subgroup",
        "model",
        "restaurants",
        "observations",
        "roc_auc",
        "log_loss",
        "f1_score",
        "recall"

    ]].round(6).to_string(index=False)
)

# ==================================================
# 13. Temporal performance monitoring
# ==================================================

years = test["review_date"].dt.year

temporal_rows = []

for year in sorted(years.unique()):

    mask = (
        years == year
    ).to_numpy()

    for name, p in probabilities.items():

        temporal_rows.append({

            "year": int(year),

            "model": name,

            **evaluate(

                y_test[mask],

                p[mask],

                thresholds[name]
            )
        })

temporal = pd.DataFrame(temporal_rows)

temporal.to_csv(

    RESULTS / "temporal_test_performance.csv",

    index=False
)

print("\nTEMPORAL PERFORMANCE")

print(

    temporal[[

        "year",
        "model",
        "observations",
        "observed_negative_rate",
        "mean_predicted_risk",
        "roc_auc",
        "log_loss"

    ]].round(6).to_string(index=False)
)

# ==================================================
# 14. ROC comparison
# ==================================================

fig, ax = plt.subplots(figsize=(8, 7))

for name, p in probabilities.items():

    fpr, tpr, _ = roc_curve(y_test, p)

    auc = roc_auc_score(y_test, p)

    ax.plot(

        fpr,

        tpr,

        label=f"{name}: {auc:.3f}"
    )

ax.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    label="Chance"
)

ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("Final Test ROC Comparison")
ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURES / "01_final_roc_comparison.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 15. Precision-recall comparison
# ==================================================

fig, ax = plt.subplots(figsize=(8, 7))

for name, p in probabilities.items():

    precision, recall, _ = (

        precision_recall_curve(y_test, p)
    )

    ap = average_precision_score(y_test, p)

    ax.plot(

        recall,

        precision,

        label=f"{name}: AP={ap:.3f}"
    )

ax.axhline(

    y_test.mean(),

    linestyle="--",

    label="Negative review prevalence"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Final Test Precision-Recall Comparison")
ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURES / "02_final_precision_recall.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 16. Calibration comparison
# ==================================================

fig, ax = plt.subplots(figsize=(8, 7))

ax.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    label="Perfect calibration"
)

for name, p in probabilities.items():

    observed, predicted = calibration_curve(

        y_test,

        p,

        n_bins=10,

        strategy="quantile"
    )

    ax.plot(

        predicted,

        observed,

        marker="o",

        label=name
    )

ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed negative review proportion")
ax.set_title("Final Test Probability Calibration")
ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURES / "03_final_calibration.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 17. Confusion matrices
# ==================================================

fig, axes = plt.subplots(

    1, 3,

    figsize=(15, 5)
)

for ax, (name, p) in zip(

    axes,

    probabilities.items()
):

    predictions = (

        p >= thresholds[name]

    ).astype(int)

    matrix = confusion_matrix(

        y_test,

        predictions,

        labels=[0, 1]
    )

    ax.imshow(matrix, cmap="Blues")

    for i in range(2):

        for j in range(2):

            ax.text(

                j, i,

                str(matrix[i, j]),

                ha="center",

                va="center",

                color=(

                    "white"

                    if matrix[i, j] > matrix.max() / 2

                    else "black"
                ),

                fontsize=13
            )

    ax.set_xticks([0, 1])

    ax.set_xticklabels([

        "Non-negative",

        "Negative"
    ])

    ax.set_yticks([0, 1])

    ax.set_yticklabels([

        "Non-negative",

        "Negative"
    ])

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    ax.set_title(

        name.replace("_", " "),

        fontsize=10
    )

fig.tight_layout()

fig.savefig(

    FIGURES / "04_final_confusion_matrices.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 18. Confidence interval figure
# ==================================================

auc_intervals = intervals.loc[

    intervals["metric"] == "roc_auc"

].copy()

estimates = auc_intervals["estimate"].to_numpy()

lower_errors = np.maximum(

    estimates - auc_intervals["lower_95"].to_numpy(),

    0
)

upper_errors = np.maximum(

    auc_intervals["upper_95"].to_numpy() - estimates,

    0
)

fig, ax = plt.subplots(figsize=(10, 6))

ax.errorbar(

    estimates,

    np.arange(len(auc_intervals)),

    xerr=[lower_errors, upper_errors],

    fmt="o",

    capsize=5
)

ax.set_yticks(

    np.arange(len(auc_intervals))
)

ax.set_yticklabels(

    auc_intervals["model"]
)

ax.set_xlabel("ROC-AUC with 95% cluster bootstrap CI")
ax.set_title("Final Model Discrimination and Uncertainty")

ax.axvline(

    0.5,

    linestyle="--"
)

fig.tight_layout()

fig.savefig(

    FIGURES / "05_auc_confidence_intervals.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 19. Log loss comparison
# ==================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(

    comparison["model"],

    comparison["log_loss"]
)

ax.set_ylabel("Test log loss")
ax.set_title("Final Probability Accuracy Comparison")
ax.tick_params(axis="x", rotation=15)

fig.tight_layout()

fig.savefig(

    FIGURES / "06_final_log_loss.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 20. Temporal monitoring figure
# ==================================================

fig, ax = plt.subplots(figsize=(10, 6))

for name, group in temporal.groupby("model"):

    ax.plot(

        group["year"],

        group["mean_predicted_risk"],

        marker="o",

        label=name
    )

actual = temporal.loc[

    temporal["model"] == "Baseline"
]

ax.plot(

    actual["year"],

    actual["observed_negative_rate"],

    marker="s",

    linestyle="--",

    label="Observed negative prevalence"
)

ax.set_xlabel("Year")
ax.set_ylabel("Negative review probability")
ax.set_title("Temporal Probability Monitoring")
ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURES / "07_temporal_monitoring.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 21. Confirm frozen models were not modified
# ==================================================

final_hashes = {

    name: file_hash(path)

    for name, path in model_paths.items()
}

assert original_hashes == final_hashes

print("\nFrozen model integrity: PASSED")

# ==================================================
# 22. Final evaluation summary
# ==================================================

summary = {

    "test_observations": len(test),

    "test_restaurants":
        int(test[GROUP].nunique()),

    "test_start":
        str(test["review_date"].min()),

    "test_end":
        str(test["review_date"].max()),

    "negative_reviews":
        int(y_test.sum()),

    "negative_prevalence":
        float(y_test.mean()),

    "models_evaluated":
        len(probabilities),

    "same_test_observations":
        True,

    "thresholds":
        thresholds,

    "bootstrap_repetitions":
        successful_repetitions,

    "bootstrap_unit":
        "restaurant",

    "seen_restaurants":

        int(
            test.loc[seen_mask, GROUP].nunique()
        ),

    "unseen_restaurants":

        int(
            test.loc[~seen_mask, GROUP].nunique()
        ),

    "best_test_log_loss_model":

        str(comparison.iloc[0]["model"]),

    "best_test_roc_auc_model":

        str(

            comparison.loc[

                comparison["roc_auc"].idxmax(),

                "model"
            ]
        ),

    "best_test_f1_model":

        str(

            comparison.loc[

                comparison["f1_score"].idxmax(),

                "model"
            ]
        ),

    "model_hashes":
        final_hashes,

    "frozen_models_unchanged":
        True,

    "test_set_accessed":
        True,

    "test_set_used_for_training":
        False,

    "test_set_used_for_threshold_tuning":
        False,

    "test_set_used_for_calibration":
        False,

    "recommendation_status":

        "Pending comparative operational assessment",

    "processing_seconds":

        round(
            time.perf_counter() - start_time,
            2
        )
}

with (

    RESULTS / "final_test_evaluation_summary.json"

).open(

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        summary,

        file,

        indent=4
    )

print("\n" + "=" * 70)
print("FINAL EVALUATION SUMMARY")
print("=" * 70)

print(

    json.dumps(

        summary,

        indent=4
    )
)

print("\nFinal comparison tables saved.")
print("Bootstrap confidence intervals saved.")
print("Paired model differences saved.")
print("Restaurant generalisation results saved.")
print("Temporal monitoring results saved.")
print("Seven final evaluation figures generated.")

print("\nFINAL TEST EVALUATION COMPLETE")
