
"""
DineSense Analytics
Milestone 3.3: ML Calibration, Threshold Selection,
Feature Ablation and Permutation Importance.

The final test dataset remains reserved.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import joblib

from scipy.special import expit, logit

from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    confusion_matrix
)

# ==================================================
# 1. Configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "reports" / "results"

FIGURES = (
    ROOT / "reports" / "figures"
    / "ml_calibration_ablation"
)

for folder in [MODELS, RESULTS, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET = "negative_review"
GROUP = "restaurant_id"

start_time = time.perf_counter()

print("=" * 70)
print("DINESENSE ML CALIBRATION AND ABLATION")
print("=" * 70)

# ==================================================
# 2. Load optimized machine learning model
# ==================================================

candidate = joblib.load(
    MODELS / "ml_optimized_candidate.pkl"
)

pipeline = candidate["pipeline"]

FEATURES = candidate["input_features"]

SELECTED = candidate["selected_features"]

algorithm = candidate["algorithm"]

print("\nSelected algorithm:", algorithm)
print("Original predictors:", len(FEATURES))
print("Retained predictors:", len(SELECTED))

print("\nBest parameters:")

print(
    json.dumps(
        candidate["best_parameters"],
        indent=4
    )
)

# ==================================================
# 3. Load development data only
# ==================================================

train = pd.read_csv(
    DATA / "dinesense_train.csv",
    parse_dates=["review_date"]
)

validation = pd.read_csv(
    DATA / "dinesense_validation.csv",
    parse_dates=["review_date"]
)

validation = validation.sort_values(
    ["review_date", "review_id"]
).reset_index(drop=True)

assert (
    train["review_date"].max()
    < validation["review_date"].min()
)

assert not (
    set(train["review_id"])
    & set(validation["review_id"])
)

cutoff = validation.loc[
    len(validation) // 2,
    "review_date"
]

calibration = validation.loc[
    validation["review_date"] < cutoff
].copy()

assessment = validation.loc[
    validation["review_date"] >= cutoff
].copy()

X_train = train[FEATURES]
y_train = train[TARGET]

X_calibration = calibration[FEATURES]
y_calibration = calibration[TARGET]

X_assessment = assessment[FEATURES]
y_assessment = assessment[TARGET]

assert y_calibration.nunique() == 2
assert y_assessment.nunique() == 2

assert np.isfinite(X_train.to_numpy()).all()
assert np.isfinite(X_calibration.to_numpy()).all()
assert np.isfinite(X_assessment.to_numpy()).all()

print("\nDEVELOPMENT PARTITIONS")

print("Training:", len(train))
print("Calibration:", len(calibration))
print("Assessment:", len(assessment))

# ==================================================
# 4. Evaluation functions
# ==================================================

def safe_probability(probabilities):

    return np.clip(
        np.asarray(probabilities),
        1e-10,
        1 - 1e-10
    )


def probability_metrics(y, probabilities):

    probabilities = safe_probability(
        probabilities
    )

    return {

        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),

        "average_precision": float(
            average_precision_score(
                y, probabilities
            )
        ),

        "log_loss": float(
            log_loss(y, probabilities)
        ),

        "brier_score": float(
            brier_score_loss(y, probabilities)
        )
    }


def classification_metrics(
    y,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {

        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y, predictions
            )
        ),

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

        "f1_score": float(
            f1_score(
                y, predictions,
                zero_division=0
            )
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
# 5. Original model probabilities
# ==================================================

calibration_prob = safe_probability(
    pipeline.predict_proba(
        X_calibration
    )[:, 1]
)

assessment_prob = safe_probability(
    pipeline.predict_proba(
        X_assessment
    )[:, 1]
)

calibration_logit = logit(
    calibration_prob
)

assessment_logit = logit(
    assessment_prob
)

# ==================================================
# 6. Intercept-only calibration
# ==================================================

intercept_model = sm.GLM(

    y_calibration.to_numpy(),

    np.ones(
        (len(calibration), 1)
    ),

    offset=calibration_logit,

    family=sm.families.Binomial()

).fit(
    cov_type="cluster",
    cov_kwds={
        "groups": calibration[GROUP].to_numpy()
    }
)

assert intercept_model.converged

# ==================================================
# 7. Intercept and slope calibration
# ==================================================

recalibration_model = sm.GLM(

    y_calibration.to_numpy(),

    sm.add_constant(
        calibration_logit,
        has_constant="add"
    ),

    family=sm.families.Binomial()

).fit(
    cov_type="cluster",
    cov_kwds={
        "groups": calibration[GROUP].to_numpy()
    }
)

assert recalibration_model.converged

calibration_options = {

    "uncalibrated": {
        "intercept": 0.0,
        "slope": 1.0
    },

    "intercept_only": {
        "intercept": float(
            intercept_model.params[0]
        ),
        "slope": 1.0
    },

    "intercept_and_slope": {
        "intercept": float(
            recalibration_model.params[0]
        ),
        "slope": float(
            recalibration_model.params[1]
        )
    }
}

# ==================================================
# 8. Compare calibration methods
# ==================================================

calibration_rows = []
probability_options = {}

for name, parameters in (
    calibration_options.items()
):

    if parameters["slope"] <= 0:

        print(
            "Rejected nonpositive slope:",
            name
        )

        continue

    probabilities = safe_probability(
        expit(
            parameters["intercept"]
            + parameters["slope"]
            * assessment_logit
        )
    )

    probability_options[name] = probabilities

    row = {

        "method": name,

        "intercept":
            parameters["intercept"],

        "slope":
            parameters["slope"],

        "mean_predicted_risk":
            float(probabilities.mean()),

        "observed_negative_rate":
            float(y_assessment.mean())
    }

    row.update(
        probability_metrics(
            y_assessment,
            probabilities
        )
    )

    calibration_rows.append(row)

calibration_comparison = pd.DataFrame(
    calibration_rows
).sort_values(
    "log_loss"
).reset_index(drop=True)

print("\nML CALIBRATION COMPARISON")

print(
    calibration_comparison.round(6)
    .to_string(index=False)
)

calibration_comparison.to_csv(
    RESULTS / "ml_calibration_comparison.csv",
    index=False
)

selected_method = str(
    calibration_comparison.iloc[0]["method"]
)

selected_parameters = (
    calibration_options[selected_method]
)

selected_probabilities = (
    probability_options[selected_method]
)

print(
    "\nSelected calibration:",
    selected_method
)

# ==================================================
# 9. Threshold optimization
# ==================================================

threshold_rows = []

for threshold in np.arange(5, 96) / 100:

    threshold_rows.append(
        classification_metrics(
            y_assessment,
            selected_probabilities,
            threshold
        )
    )

threshold_table = pd.DataFrame(
    threshold_rows
)

best_threshold_row = threshold_table.loc[
    threshold_table["f1_score"].idxmax()
]

selected_threshold = float(
    best_threshold_row["threshold"]
)

threshold_table.to_csv(
    RESULTS / "ml_threshold_analysis.csv",
    index=False
)

threshold_comparison = pd.DataFrame([

    classification_metrics(
        y_assessment,
        selected_probabilities,
        0.50
    ),

    classification_metrics(
        y_assessment,
        selected_probabilities,
        selected_threshold
    )
])

threshold_comparison.insert(
    0,
    "strategy",
    ["Default", "Maximum_F1"]
)

print("\nTHRESHOLD COMPARISON")

print(
    threshold_comparison.round(6)
    .to_string(index=False)
)

threshold_comparison.to_csv(
    RESULTS / "ml_threshold_comparison.csv",
    index=False
)

# ==================================================
# 10. Prepare feature ablation
# ==================================================

# Freeze the feature selector fitted on training data.
# Each ablation model is retrained using the same
# optimized Random Forest hyperparameters.
#
# This isolates removal of an individual retained
# predictor without reselecting other predictors.

selector = pipeline.named_steps["select"]

if isinstance(selector, str):

    transformed_train = X_train.to_numpy()

    transformed_assessment = (
        X_assessment.to_numpy()
    )

else:

    transformed_train = selector.transform(
        X_train
    )

    transformed_assessment = selector.transform(
        X_assessment
    )

assert (
    transformed_train.shape[1]
    == len(SELECTED)
)

assert (
    transformed_assessment.shape[1]
    == len(SELECTED)
)

reference_model = pipeline.named_steps["model"]

reference_probabilities = safe_probability(
    reference_model.predict_proba(
        transformed_assessment
    )[:, 1]
)

assert np.allclose(
    reference_probabilities,
    assessment_prob,
    atol=1e-10
)

reference_metrics = probability_metrics(
    y_assessment,
    reference_probabilities
)

print("\nREFERENCE ABLATION PERFORMANCE")

print(
    json.dumps(
        reference_metrics,
        indent=4
    )
)

# ==================================================
# 11. Retrain after removing each feature
# ==================================================

ablation_rows = []

for index, feature in enumerate(SELECTED):

    print("\nRemoving feature:", feature)

    keep_indices = [

        i for i in range(len(SELECTED))

        if i != index
    ]

    reduced_train = (
        transformed_train[:, keep_indices]
    )

    reduced_assessment = (
        transformed_assessment[:, keep_indices]
    )

    ablated_model = clone(
        reference_model
    )

    fit_start = time.perf_counter()

    ablated_model.fit(
        reduced_train,
        y_train
    )

    fit_seconds = (
        time.perf_counter() - fit_start
    )

    ablated_probabilities = (
        ablated_model.predict_proba(
            reduced_assessment
        )[:, 1]
    )

    metrics = probability_metrics(
        y_assessment,
        ablated_probabilities
    )

    row = {

        "removed_feature": feature,

        "remaining_features":
            len(keep_indices),

        "roc_auc":
            metrics["roc_auc"],

        "log_loss":
            metrics["log_loss"],

        "average_precision":
            metrics["average_precision"],

        "brier_score":
            metrics["brier_score"],

        "auc_deterioration": (
            reference_metrics["roc_auc"]
            - metrics["roc_auc"]
        ),

        "log_loss_increase": (
            metrics["log_loss"]
            - reference_metrics["log_loss"]
        ),

        "average_precision_deterioration": (
            reference_metrics["average_precision"]
            - metrics["average_precision"]
        ),

        "fit_seconds": fit_seconds
    }

    ablation_rows.append(row)

    print(
        "AUC after removal:",
        round(metrics["roc_auc"], 6)
    )

    print(
        "Log loss after removal:",
        round(metrics["log_loss"], 6)
    )

ablation = pd.DataFrame(
    ablation_rows
).sort_values(
    "log_loss_increase",
    ascending=False
).reset_index(drop=True)

ablation.insert(
    0,
    "importance_rank",
    np.arange(1, len(ablation) + 1)
)

print("\n" + "=" * 70)
print("FEATURE ABLATION RESULTS")
print("=" * 70)

print(
    ablation.round(6)
    .to_string(index=False)
)

ablation.to_csv(
    RESULTS / "feature_ablation_results.csv",
    index=False
)

# ==================================================
# 12. Permutation importance
# ==================================================

# Unlike ablation, permutation importance does not
# retrain the model. It disrupts one predictor at a
# time and measures the resulting performance loss.

permutation = permutation_importance(

    pipeline,

    X_assessment,

    y_assessment,

    scoring="neg_log_loss",

    n_repeats=10,

    random_state=SEED,

    n_jobs=1
)

importance = pd.DataFrame({

    "feature": FEATURES,

    "mean_log_loss_increase":
        permutation.importances_mean,

    "importance_std":
        permutation.importances_std

}).sort_values(
    "mean_log_loss_increase",
    ascending=False
)

print("\nPERMUTATION FEATURE IMPORTANCE")

print(
    importance.round(6)
    .to_string(index=False)
)

importance.to_csv(
    RESULTS / "ml_permutation_importance.csv",
    index=False
)

# ==================================================
# 13. Native Random Forest importance
# ==================================================

if hasattr(
    reference_model,
    "feature_importances_"
):

    native_importance = pd.DataFrame({

        "feature": SELECTED,

        "impurity_importance":
            reference_model.feature_importances_

    }).sort_values(
        "impurity_importance",
        ascending=False
    )

    print("\nRANDOM FOREST IMPURITY IMPORTANCE")

    print(
        native_importance.round(6)
        .to_string(index=False)
    )

    native_importance.to_csv(
        RESULTS / "ml_native_feature_importance.csv",
        index=False
    )

# ==================================================
# 14. Calibration comparison figure
# ==================================================

fig, ax = plt.subplots(
    figsize=(8, 7)
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect calibration"
)

for name, probabilities in (
    probability_options.items()
):

    observed, predicted = calibration_curve(

        y_assessment,

        probabilities,

        n_bins=10,

        strategy="quantile"
    )

    ax.plot(
        predicted,
        observed,
        marker="o",
        label=name
    )

ax.set_xlabel(
    "Mean predicted probability"
)

ax.set_ylabel(
    "Observed negative review proportion"
)

ax.set_title(
    "Random Forest Probability Calibration"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES / "01_ml_calibration.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 15. Threshold comparison figure
# ==================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

for metric in [
    "precision",
    "recall",
    "f1_score",
    "balanced_accuracy"
]:

    ax.plot(

        threshold_table["threshold"],

        threshold_table[metric],

        label=metric
    )

ax.axvline(

    selected_threshold,

    linestyle="--",

    label=(
        f"Selected threshold: "
        f"{selected_threshold:.2f}"
    )
)

ax.set_xlabel(
    "Classification threshold"
)

ax.set_ylabel(
    "Metric value"
)

ax.set_title(
    "Random Forest Threshold Optimization"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES / "02_ml_threshold_analysis.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 16. Ablation figure
# ==================================================

plot_ablation = ablation.sort_values(
    "log_loss_increase"
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.barh(

    plot_ablation["removed_feature"],

    plot_ablation["log_loss_increase"]
)

ax.axvline(
    0,
    linestyle="--",
    linewidth=1
)

ax.set_xlabel(
    "Increase in assessment log loss"
)

ax.set_title(
    "Feature Ablation: Retraining After Removal"
)

fig.tight_layout()

fig.savefig(
    FIGURES / "03_feature_ablation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 17. Permutation importance figure
# ==================================================

plot_importance = importance.sort_values(
    "mean_log_loss_increase"
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.barh(

    plot_importance["feature"],

    plot_importance["mean_log_loss_increase"],

    xerr=plot_importance["importance_std"],

    capsize=3
)

ax.axvline(
    0,
    linestyle="--",
    linewidth=1
)

ax.set_xlabel(
    "Mean increase in log loss"
)

ax.set_title(
    "Random Forest Permutation Importance"
)

fig.tight_layout()

fig.savefig(
    FIGURES / "04_permutation_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 18. Save final machine learning bundle
# ==================================================

bundle = {

    "model_type": "machine_learning",

    "algorithm": algorithm,

    "pipeline": pipeline,

    "input_features": FEATURES,

    "selected_features": SELECTED,

    "best_parameters":
        candidate["best_parameters"],

    "calibration_method":
        selected_method,

    "calibration_intercept":
        selected_parameters["intercept"],

    "calibration_slope":
        selected_parameters["slope"],

    "classification_threshold":
        selected_threshold,

    "minimum_prior_reviews": 5,

    "target_definition": (
        "1 for one-star or two-star reviews; "
        "0 for three-star to five-star reviews"
    ),

    "random_seed": SEED,

    "test_set_accessed": False
}

model_path = (
    MODELS / "dinesense_ML_model.pkl"
)

joblib.dump(
    bundle,
    model_path
)

# ==================================================
# 19. Verify saved model
# ==================================================

loaded = joblib.load(
    model_path
)

loaded_raw_probabilities = safe_probability(

    loaded["pipeline"].predict_proba(
        X_assessment
    )[:, 1]
)

loaded_probabilities = expit(

    loaded["calibration_intercept"]

    + loaded["calibration_slope"]

    * logit(loaded_raw_probabilities)
)

assert np.allclose(

    loaded_probabilities,

    selected_probabilities,

    atol=1e-8
)

print("\nSaved ML model verification: PASSED")

# ==================================================
# 20. Statistical versus calibrated ML comparison
# ==================================================

with (
    RESULTS / "final_statistical_summary.json"
).open(
    "r",
    encoding="utf-8"
) as file:

    statistical = json.load(file)

ml_metrics = probability_metrics(
    y_assessment,
    selected_probabilities
)

benchmark = pd.DataFrame([

    {
        "model": "Enhanced_Logistic_Regression",

        "roc_auc":
            statistical["assessment_roc_auc"],

        "average_precision":
            statistical["assessment_average_precision"],

        "log_loss":
            statistical["assessment_log_loss"],

        "brier_score":
            statistical["assessment_brier_score"],

        "f1_score":
            statistical["assessment_f1_score"],

        "recall":
            statistical["assessment_recall"],

        "precision":
            statistical["assessment_precision"],

        "threshold":
            statistical["classification_threshold"]
    },

    {
        "model": algorithm,

        **ml_metrics,

        "f1_score":
            float(best_threshold_row["f1_score"]),

        "recall":
            float(best_threshold_row["recall"]),

        "precision":
            float(best_threshold_row["precision"]),

        "threshold": selected_threshold
    }
])

print("\nSTATISTICAL VS CALIBRATED ML")

print(
    benchmark.round(6)
    .to_string(index=False)
)

benchmark.to_csv(
    RESULTS / "calibrated_model_benchmark.csv",
    index=False
)

# ==================================================
# 21. Final summary
# ==================================================

summary = {

    "algorithm": algorithm,

    "training_observations": len(train),

    "calibration_observations": len(calibration),

    "assessment_observations": len(assessment),

    "selected_features": SELECTED,

    "excluded_by_feature_selection": [

        feature for feature in FEATURES

        if feature not in SELECTED
    ],

    "calibration_method": selected_method,

    "calibration_intercept":
        selected_parameters["intercept"],

    "calibration_slope":
        selected_parameters["slope"],

    "classification_threshold":
        selected_threshold,

    "assessment_roc_auc":
        ml_metrics["roc_auc"],

    "assessment_average_precision":
        ml_metrics["average_precision"],

    "assessment_log_loss":
        ml_metrics["log_loss"],

    "assessment_brier_score":
        ml_metrics["brier_score"],

    "assessment_f1_score":
        float(best_threshold_row["f1_score"]),

    "assessment_recall":
        float(best_threshold_row["recall"]),

    "assessment_precision":
        float(best_threshold_row["precision"]),

    "ablation_experiments": len(ablation),

    "highest_ranked_ablation_feature":
        str(ablation.iloc[0]["removed_feature"]),

    "highest_ranked_permutation_feature":
        str(importance.iloc[0]["feature"]),

    "ablation_probability_calibration":
        "uncalibrated_for_reference_and_ablated_models",

    "saved_model_verified": True,

    "test_set_accessed": False,

    "processing_seconds": round(
        time.perf_counter() - start_time,
        2
    )
}

with (
    RESULTS / "ml_calibration_ablation_summary.json"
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

print("FINAL ML CALIBRATION AND ABLATION SUMMARY")

print("=" * 70)

print(
    json.dumps(
        summary,
        indent=4
    )
)

print("\nFinal ML model saved:", model_path)

print("Calibration tables saved.")
print("Threshold comparison saved.")
print("Feature ablation results saved.")
print("Feature importance results saved.")
print("Four figures generated.")
print("Final test dataset remains reserved.")

print("\nML CALIBRATION AND ABLATION COMPLETE")
