
"""
DineSense Analytics
Milestone 2.5: Final Statistical Model Preparation

Enhanced logistic regression, probability recalibration,
uncertainty estimation and threshold selection.

Final test data remains reserved.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import joblib

from scipy.special import expit, logit

from sklearn.calibration import calibration_curve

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

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "reports" / "results"

FIGURES_DIR = (
    ROOT / "reports" / "figures" / "final_statistical"
)

for directory in [
    MODELS_DIR,
    RESULTS_DIR,
    FIGURES_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

TARGET = "negative_review"
GROUP = "restaurant_id"

FEATURES = [
    "historical_mean_rating",
    "rating_trend",
    "log_prior_review_count",
    "previous_rating",
    "historical_rating_std"
]

SEED = 42

# --------------------------------------------------
# 2. Load development datasets
# --------------------------------------------------

train = pd.read_csv(
    DATA_DIR / "dinesense_train.csv",
    parse_dates=["review_date"]
)

validation = pd.read_csv(
    DATA_DIR / "dinesense_validation.csv",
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

print("=" * 70)
print("DINESENSE FINAL STATISTICAL MODEL")
print("=" * 70)

# --------------------------------------------------
# 3. Divide validation chronologically
# --------------------------------------------------

midpoint = len(validation) // 2

cutoff = validation.loc[
    midpoint, "review_date"
]

calibration = validation.loc[
    validation["review_date"] < cutoff
].copy()

assessment = validation.loc[
    validation["review_date"] >= cutoff
].copy()

assert len(calibration) > 0
assert len(assessment) > 0

assert (
    calibration["review_date"].max()
    < assessment["review_date"].min()
)

assert calibration[TARGET].nunique() == 2
assert assessment[TARGET].nunique() == 2

print("\nDEVELOPMENT DATA PARTITIONS")

print("Training:", len(train))
print("Calibration:", len(calibration))
print("Assessment:", len(assessment))
print("Calibration cutoff:", cutoff)

print(
    "Calibration negative prevalence:",
    round(calibration[TARGET].mean(), 6)
)

print(
    "Assessment negative prevalence:",
    round(assessment[TARGET].mean(), 6)
)

# --------------------------------------------------
# 4. Enhanced model design
# --------------------------------------------------

previous_rating_center = float(
    train["previous_rating"].mean()
)


def design_matrix(data):

    X = data[FEATURES].copy()

    X["previous_rating_squared"] = (
        data["previous_rating"]
        - previous_rating_center
    ) ** 2

    X = sm.add_constant(
        X,
        has_constant="add"
    )

    assert np.isfinite(
        X.to_numpy()
    ).all()

    return X


X_train = design_matrix(train)

X_calibration = design_matrix(
    calibration
)

X_assessment = design_matrix(
    assessment
)

# --------------------------------------------------
# 5. Fit enhanced logistic regression
# --------------------------------------------------

model = sm.GLM(
    train[TARGET],
    X_train,
    family=sm.families.Binomial()
).fit(
    cov_type="cluster",
    cov_kwds={
        "groups": train[GROUP]
    }
)

assert model.converged

print("\nENHANCED REGRESSION MODEL")

print(model.summary())

confidence_intervals = model.conf_int()

coefficients = pd.DataFrame({

    "feature": model.params.index,

    "coefficient": model.params.values,

    "cluster_robust_se": model.bse.values,

    "p_value": model.pvalues.values,

    "ci_lower": (
        confidence_intervals.iloc[:, 0].values
    ),

    "ci_upper": (
        confidence_intervals.iloc[:, 1].values
    )
})

coefficients.to_csv(
    RESULTS_DIR / "final_statistical_coefficients.csv",
    index=False
)

# --------------------------------------------------
# 6. Recheck multicollinearity
# --------------------------------------------------

vif = pd.DataFrame({

    "feature": X_train.columns[1:],

    "VIF": [

        variance_inflation_factor(
            X_train.to_numpy(),
            i
        )

        for i in range(
            1,
            X_train.shape[1]
        )
    ]
})

print("\nENHANCED MODEL VIF")

print(
    vif.round(6).to_string(index=False)
)

vif.to_csv(
    RESULTS_DIR / "enhanced_model_vif.csv",
    index=False
)

# --------------------------------------------------
# 7. Original probability predictions
# --------------------------------------------------

def safe_probability(values):

    return np.clip(
        np.asarray(values),
        1e-10,
        1 - 1e-10
    )


calibration_prob = safe_probability(
    model.predict(X_calibration)
)

assessment_prob = safe_probability(
    model.predict(X_assessment)
)

calibration_logit = logit(
    calibration_prob
)

assessment_logit = logit(
    assessment_prob
)

# --------------------------------------------------
# 8. Intercept-only recalibration
# --------------------------------------------------

intercept_model = sm.GLM(

    calibration[TARGET].to_numpy(),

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

intercept_adjustment = float(
    intercept_model.params[0]
)

# --------------------------------------------------
# 9. Intercept and slope recalibration
# --------------------------------------------------

recalibration_X = sm.add_constant(
    calibration_logit,
    has_constant="add"
)

recalibration_model = sm.GLM(

    calibration[TARGET].to_numpy(),

    recalibration_X,

    family=sm.families.Binomial()

).fit(
    cov_type="cluster",
    cov_kwds={
        "groups": calibration[GROUP].to_numpy()
    }
)

assert recalibration_model.converged

recalibration_intercept = float(
    recalibration_model.params[0]
)

recalibration_slope = float(
    recalibration_model.params[1]
)

calibration_options = {

    "uncalibrated": {
        "intercept": 0.0,
        "slope": 1.0
    },

    "intercept_only": {
        "intercept": intercept_adjustment,
        "slope": 1.0
    },

    "intercept_and_slope": {
        "intercept": recalibration_intercept,
        "slope": recalibration_slope
    }
}

# --------------------------------------------------
# 10. Compare calibration approaches
# --------------------------------------------------

comparison = []

probability_options = {}

y_assessment = assessment[TARGET]

for name, parameters in (
    calibration_options.items()
):

    if parameters["slope"] <= 0:

        print(
            "Rejected nonpositive calibration slope:",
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

    comparison.append({

        "method": name,

        "intercept": parameters["intercept"],

        "slope": parameters["slope"],

        "roc_auc": roc_auc_score(
            y_assessment,
            probabilities
        ),

        "average_precision": (
            average_precision_score(
                y_assessment,
                probabilities
            )
        ),

        "brier_score": brier_score_loss(
            y_assessment,
            probabilities
        ),

        "log_loss": log_loss(
            y_assessment,
            probabilities
        ),

        "mean_predicted_risk": float(
            probabilities.mean()
        ),

        "observed_negative_rate": float(
            y_assessment.mean()
        )
    })

comparison_df = pd.DataFrame(
    comparison
).sort_values(
    "log_loss"
).reset_index(drop=True)

print("\nCALIBRATION METHOD COMPARISON")

print(
    comparison_df.round(6)
    .to_string(index=False)
)

comparison_df.to_csv(
    RESULTS_DIR / "recalibration_comparison.csv",
    index=False
)

selected_method = str(
    comparison_df.iloc[0]["method"]
)

selected_calibration = (
    calibration_options[selected_method]
)

selected_probabilities = (
    probability_options[selected_method]
)

print(
    "\nSelected calibration:",
    selected_method
)

# --------------------------------------------------
# 11. Classification threshold selection
# --------------------------------------------------

threshold_results = []

for threshold in np.arange(
    5, 96
) / 100:

    predictions = (
        selected_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_assessment,
        predictions,
        labels=[0, 1]
    ).ravel()

    threshold_results.append({

        "threshold": float(threshold),

        "accuracy": accuracy_score(
            y_assessment,
            predictions
        ),

        "balanced_accuracy": (
            balanced_accuracy_score(
                y_assessment,
                predictions
            )
        ),

        "precision": precision_score(
            y_assessment,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_assessment,
            predictions,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_assessment,
            predictions,
            zero_division=0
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
    })

threshold_df = pd.DataFrame(
    threshold_results
)

best_threshold_row = threshold_df.loc[
    threshold_df["f1_score"].idxmax()
]

selected_threshold = float(
    best_threshold_row["threshold"]
)

threshold_df.to_csv(
    RESULTS_DIR / "final_statistical_thresholds.csv",
    index=False
)

print("\nSELECTED CLASSIFICATION THRESHOLD")

print(
    best_threshold_row.round(6)
    .to_string()
)

# --------------------------------------------------
# 12. Estimate probability uncertainty
# --------------------------------------------------

# Cluster-robust covariance of the regression
# coefficients is used to construct approximate
# confidence intervals for estimated probabilities.
#
# Recalibration parameters are treated as fixed.
# Their estimation uncertainty is not included.
#
# These are confidence intervals for probabilities,
# not prediction intervals for binary outcomes.

X_array = X_assessment.to_numpy(
    dtype=float
)

beta = model.params.to_numpy(
    dtype=float
)

covariance = model.cov_params().to_numpy(
    dtype=float
)

linear_predictor = X_array @ beta

linear_variance = np.einsum(
    "ij,jk,ik->i",
    X_array,
    covariance,
    X_array
)

linear_se = np.sqrt(
    np.maximum(
        linear_variance,
        0
    )
)

lower_logit = (
    linear_predictor
    - 1.96 * linear_se
)

upper_logit = (
    linear_predictor
    + 1.96 * linear_se
)

a = selected_calibration["intercept"]
b = selected_calibration["slope"]

lower_probability = expit(
    a + b * lower_logit
)

upper_probability = expit(
    a + b * upper_logit
)

interval_width = (
    upper_probability
    - lower_probability
)

uncertainty_summary = {

    "mean_interval_width": float(
        interval_width.mean()
    ),

    "median_interval_width": float(
        np.median(interval_width)
    ),

    "minimum_interval_width": float(
        interval_width.min()
    ),

    "maximum_interval_width": float(
        interval_width.max()
    ),

    "threshold_inside_interval_percentage": float(

        (
            (lower_probability <= selected_threshold)
            & (upper_probability >= selected_threshold)
        ).mean() * 100

    ),

    "interval_type": (
        "Approximate conditional 95% confidence "
        "interval for estimated probability"
    ),

    "calibration_parameter_uncertainty_included": False
}

print("\nPREDICTION UNCERTAINTY SUMMARY")

print(
    json.dumps(
        uncertainty_summary,
        indent=4
    )
)

# --------------------------------------------------
# 13. Calibration comparison figure
# --------------------------------------------------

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
    "Probability Recalibration Comparison"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "01_recalibration_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------------
# 14. Probability uncertainty figure
# --------------------------------------------------

order = np.argsort(
    selected_probabilities
)

positions = np.linspace(
    0,
    len(order) - 1,
    100
).astype(int)

selected_indices = order[positions]

fig, ax = plt.subplots(
    figsize=(11, 6)
)

ax.plot(
    selected_probabilities[selected_indices],
    label="Estimated probability"
)

ax.fill_between(

    np.arange(len(selected_indices)),

    lower_probability[selected_indices],

    upper_probability[selected_indices],

    alpha=0.25,

    label="Conditional 95% confidence interval"
)

ax.axhline(
    selected_threshold,
    linestyle="--",
    label="Classification threshold"
)

ax.set_xlabel(
    "Selected assessment observations ordered by risk"
)

ax.set_ylabel(
    "Negative review probability"
)

ax.set_title(
    "Estimated Probability Uncertainty"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "02_probability_uncertainty.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------------
# 15. Examine nonlinear previous-rating association
# --------------------------------------------------

rating_values = np.arange(
    1, 6
)

representative = pd.DataFrame([

    {
        feature: float(
            train[feature].median()
        )

        for feature in FEATURES
    }

    for _ in rating_values
])

representative["previous_rating"] = (
    rating_values
)

representative_X = design_matrix(
    representative
)

representative_probability = safe_probability(
    model.predict(representative_X)
)

adjusted_probability = expit(

    a + b * logit(
        representative_probability
    )
)

rating_profile = pd.DataFrame({

    "previous_rating": rating_values,

    "estimated_negative_probability": (
        adjusted_probability
    )
})

print("\nILLUSTRATIVE PREVIOUS-RATING PROFILE")

print(
    rating_profile.round(6)
    .to_string(index=False)
)

rating_profile.to_csv(
    RESULTS_DIR / "nonlinear_rating_profile.csv",
    index=False
)

fig, ax = plt.subplots(
    figsize=(8, 5)
)

ax.plot(
    rating_values,
    adjusted_probability,
    marker="o"
)

ax.set_xticks(
    rating_values
)

ax.set_xlabel(
    "Previous customer rating"
)

ax.set_ylabel(
    "Estimated negative review probability"
)

ax.set_title(
    "Nonlinear Previous-Rating Association"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "03_nonlinear_rating_effect.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------------
# 16. Save statistical model bundle
# --------------------------------------------------

# Save prediction parameters rather than the complete
# fitted statsmodels object, which may retain
# training observations internally.

bundle = {

    "model_type": "binary_logistic_regression",

    "model_name": "M5_enhanced_logistic",

    "features": FEATURES,

    "design_columns": list(
        X_train.columns
    ),

    "coefficients": {
        str(key): float(value)

        for key, value in model.params.items()
    },

    "covariance_matrix": covariance,

    "previous_rating_center": (
        previous_rating_center
    ),

    "calibration_method": selected_method,

    "calibration_intercept": float(a),

    "calibration_slope": float(b),

    "classification_threshold": (
        selected_threshold
    ),

    "minimum_prior_reviews": 5,

    "target_definition": (
        "1 for one-star or two-star reviews; "
        "0 for three-star to five-star reviews"
    ),

    "random_seed": SEED,

    "test_set_accessed": False
}

model_path = (
    MODELS_DIR / "dinesense_Stat_model.pkl"
)

joblib.dump(
    bundle,
    model_path
)

# --------------------------------------------------
# 17. Verify saved model reproducibility
# --------------------------------------------------

loaded = joblib.load(
    model_path
)

loaded_beta = np.array([

    loaded["coefficients"][column]

    for column in loaded["design_columns"]
])

reproduced_probability = expit(

    loaded["calibration_intercept"]

    + loaded["calibration_slope"]

    * (X_array @ loaded_beta)
)

assert np.allclose(

    reproduced_probability,

    selected_probabilities,

    atol=1e-8
)

# --------------------------------------------------
# 18. Final development summary
# --------------------------------------------------

summary = {

    "model_name": "M5_enhanced_logistic",

    "training_observations": len(train),

    "calibration_observations": len(calibration),

    "assessment_observations": len(assessment),

    "training_restaurants": int(
        train[GROUP].nunique()
    ),

    "model_converged": bool(
        model.converged
    ),

    "AIC": float(model.aic),

    "maximum_predictor_VIF": float(
        vif["VIF"].max()
    ),

    "quadratic_term_p_value": float(
        model.pvalues[
            "previous_rating_squared"
        ]
    ),

    "calibration_method": selected_method,

    "calibration_intercept": float(a),

    "calibration_slope": float(b),

    "classification_threshold": (
        selected_threshold
    ),

    "assessment_roc_auc": float(
        roc_auc_score(
            y_assessment,
            selected_probabilities
        )
    ),

    "assessment_average_precision": float(
        average_precision_score(
            y_assessment,
            selected_probabilities
        )
    ),

    "assessment_log_loss": float(
        log_loss(
            y_assessment,
            selected_probabilities
        )
    ),

    "assessment_brier_score": float(
        brier_score_loss(
            y_assessment,
            selected_probabilities
        )
    ),

    "assessment_f1_score": float(
        best_threshold_row["f1_score"]
    ),

    "assessment_recall": float(
        best_threshold_row["recall"]
    ),

    "assessment_precision": float(
        best_threshold_row["precision"]
    ),

    "uncertainty": uncertainty_summary,

    "saved_model_verified": True,

    "test_set_accessed": False
}

with (
    RESULTS_DIR / "final_statistical_summary.json"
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

print("FINAL STATISTICAL DEVELOPMENT SUMMARY")

print("=" * 70)

print(
    json.dumps(
        summary,
        indent=4
    )
)

print("\nModel saved to:", model_path)

print("Saved model reproducibility verified.")

print("Three statistical figures generated.")

print("Final test dataset remains reserved.")

print("\nSTATISTICAL MODEL PREPARATION COMPLETE")
