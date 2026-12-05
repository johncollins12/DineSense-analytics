
"""
DineSense Analytics
Milestone 2.3: Statistical Model Diagnostics

Investigates model assumptions, calibration,
influence, dependence and classification thresholds.

The final test dataset remains reserved.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import joblib

from scipy.stats import chi2, spearmanr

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
    confusion_matrix,
    ConfusionMatrixDisplay
)

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "reports" / "results"

FIGURES_DIR = (
    ROOT / "reports" / "figures" / "diagnostics"
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TARGET = "negative_review"
GROUP = "restaurant_id"

SEED = 42

# --------------------------------------------------
# 2. Load development datasets and candidate
# --------------------------------------------------

train = pd.read_csv(
    DATA_DIR / "dinesense_train.csv",
    parse_dates=["review_date"]
)

validation = pd.read_csv(
    DATA_DIR / "dinesense_validation.csv",
    parse_dates=["review_date"]
)

bundle = joblib.load(
    MODELS_DIR / "statistical_candidate.pkl"
)

features = bundle["features"]

model_name = bundle["model_name"]

assert model_name == "M3_rating_trend"

X_train = sm.add_constant(
    train[features],
    has_constant="add"
)

X_validation = sm.add_constant(
    validation[features],
    has_constant="add"
)

y_train = train[TARGET]
y_validation = validation[TARGET]

# Refit using the original specification.

model = sm.GLM(
    y_train,
    X_train,
    family=sm.families.Binomial()
).fit(
    cov_type="cluster",
    cov_kwds={
        "groups": train[GROUP]
    }
)

assert model.converged

train_prob = np.asarray(
    model.predict(X_train)
)

validation_prob = np.asarray(
    model.predict(X_validation)
)

train_prob = np.clip(
    train_prob,
    1e-10,
    1 - 1e-10
)

validation_prob = np.clip(
    validation_prob,
    1e-10,
    1 - 1e-10
)

print("=" * 70)
print("DINESENSE STATISTICAL MODEL DIAGNOSTICS")
print("=" * 70)

print("\nModel:", model_name)
print("Training observations:", len(train))
print("Validation observations:", len(validation))
print("Restaurant clusters:", train[GROUP].nunique())


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# --------------------------------------------------
# 3. Goodness-of-fit diagnostics
# --------------------------------------------------

pearson_chi_square = float(
    model.pearson_chi2
)

deviance = float(
    model.deviance
)

residual_df = float(
    model.df_resid
)

gof = {
    "deviance": deviance,
    "pearson_chi_square": pearson_chi_square,
    "residual_degrees_of_freedom": residual_df,
    "pearson_dispersion": (
        pearson_chi_square / residual_df
    ),
    "deviance_per_df": (
        deviance / residual_df
    ),
    "AIC": float(model.aic),
    "mcfadden_pseudo_r2": float(
        1 - model.llf / model.llnull
    )
}

print("\nGOODNESS-OF-FIT DIAGNOSTICS")

print(
    json.dumps(gof, indent=4)
)

# --------------------------------------------------
# 4. Pearson and deviance residuals
# --------------------------------------------------

pearson_residuals = np.asarray(
    model.resid_pearson
)

deviance_residuals = np.asarray(
    model.resid_deviance
)

residual_summary = {

    "pearson_mean": float(
        pearson_residuals.mean()
    ),

    "pearson_std": float(
        pearson_residuals.std()
    ),

    "deviance_mean": float(
        deviance_residuals.mean()
    ),

    "absolute_pearson_above_3": int(
        (np.abs(pearson_residuals) > 3).sum()
    ),

    "absolute_deviance_above_3": int(
        (np.abs(deviance_residuals) > 3).sum()
    )
}

print("\nRESIDUAL SUMMARY")

print(
    json.dumps(
        residual_summary,
        indent=4
    )
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5)
)

axes[0].scatter(
    train_prob,
    pearson_residuals,
    alpha=0.12,
    s=5
)

axes[0].axhline(
    0,
    linestyle="--"
)

axes[0].set_title(
    "Pearson Residuals vs Fitted Probability"
)

axes[0].set_xlabel(
    "Fitted probability"
)

axes[0].set_ylabel(
    "Pearson residual"
)

axes[1].scatter(
    train_prob,
    deviance_residuals,
    alpha=0.12,
    s=5
)

axes[1].axhline(
    0,
    linestyle="--"
)

axes[1].set_title(
    "Deviance Residuals vs Fitted Probability"
)

axes[1].set_xlabel(
    "Fitted probability"
)

axes[1].set_ylabel(
    "Deviance residual"
)

save_figure(
    fig,
    "01_regression_residuals.png"
)

# Binned residual plot

residual_df_table = pd.DataFrame({
    "probability": train_prob,
    "raw_residual": (
        y_train.to_numpy() - train_prob
    )
})

residual_df_table["bin"] = pd.qcut(
    residual_df_table["probability"],
    q=20,
    duplicates="drop"
)

binned = residual_df_table.groupby(
    "bin",
    observed=True
).agg(
    mean_probability=("probability", "mean"),
    mean_residual=("raw_residual", "mean"),
    observations=("raw_residual", "size")
).reset_index(drop=True)

fig, ax = plt.subplots(
    figsize=(9, 5)
)

ax.plot(
    binned["mean_probability"],
    binned["mean_residual"],
    marker="o"
)

ax.axhline(
    0,
    linestyle="--"
)

ax.set_xlabel(
    "Mean fitted probability"
)

ax.set_ylabel(
    "Mean raw residual"
)

ax.set_title(
    "Binned Logistic Regression Residuals"
)

save_figure(
    fig,
    "02_binned_residuals.png"
)

binned.to_csv(
    RESULTS_DIR / "binned_residuals.csv",
    index=False
)

# --------------------------------------------------
# 5. Multicollinearity
# --------------------------------------------------

vif = pd.DataFrame({

    "feature": features,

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

print("\nVARIANCE INFLATION FACTORS")

print(
    vif.round(4).to_string(index=False)
)

vif.to_csv(
    RESULTS_DIR / "final_candidate_vif.csv",
    index=False
)

# --------------------------------------------------
# 6. Logit linearity investigation
# --------------------------------------------------

# Test quadratic departures from linearity.
# Centre each feature using its training mean.
# Fit one additional quadratic term at a time.

linearity_results = []

for feature in features:

    X_augmented = X_train.copy()

    centered = (
        train[feature]
        - train[feature].mean()
    )

    quadratic_name = feature + "_squared"

    X_augmented[quadratic_name] = (
        centered ** 2
    )

    augmented = sm.GLM(
        y_train,
        X_augmented,
        family=sm.families.Binomial()
    ).fit(
        cov_type="cluster",
        cov_kwds={
            "groups": train[GROUP]
        }
    )

    linearity_results.append({

        "feature": feature,

        "quadratic_coefficient": float(
            augmented.params[quadratic_name]
        ),

        "cluster_robust_p_value": float(
            augmented.pvalues[quadratic_name]
        ),

        "original_AIC": float(
            model.aic
        ),

        "augmented_AIC": float(
            augmented.aic
        ),

        "AIC_change": float(
            augmented.aic - model.aic
        )
    })

linearity = pd.DataFrame(
    linearity_results
)

# Holm correction for multiple testing.

from statsmodels.stats.multitest import (
    multipletests
)

linearity["holm_adjusted_p"] = (
    multipletests(
        linearity["cluster_robust_p_value"],
        method="holm"
    )[1]
)

print("\nLOGIT LINEARITY INVESTIGATION")

print(
    linearity.round(6).to_string(
        index=False
    )
)

linearity.to_csv(
    RESULTS_DIR / "logit_linearity_tests.csv",
    index=False
)

# --------------------------------------------------
# 7. Influence diagnostics
# --------------------------------------------------

influence = model.get_influence(
    observed=True
)

cooks_distance = np.asarray(
    influence.cooks_distance[0]
)

leverage = np.asarray(
    influence.hat_matrix_diag
)

cook_threshold = 4 / len(train)

leverage_threshold = (
    2 * X_train.shape[1] / len(train)
)

influence_summary = {

    "cook_threshold": float(
        cook_threshold
    ),

    "cook_flagged_observations": int(
        (cooks_distance > cook_threshold).sum()
    ),

    "maximum_cooks_distance": float(
        cooks_distance.max()
    ),

    "leverage_threshold": float(
        leverage_threshold
    ),

    "high_leverage_observations": int(
        (leverage > leverage_threshold).sum()
    ),

    "maximum_leverage": float(
        leverage.max()
    )
}

print("\nINFLUENCE DIAGNOSTICS")

print(
    json.dumps(
        influence_summary,
        indent=4
    )
)

fig, ax = plt.subplots(
    figsize=(11, 5)
)

ax.scatter(
    np.arange(len(train)),
    cooks_distance,
    s=4,
    alpha=0.35
)

ax.axhline(
    cook_threshold,
    linestyle="--",
    label="4/n screening threshold"
)

ax.set_yscale("symlog", linthresh=1e-5)

ax.set_title(
    "Cook's Distance Screening"
)

ax.set_xlabel(
    "Observation index"
)

ax.set_ylabel(
    "Cook's distance"
)

ax.legend()

save_figure(
    fig,
    "03_cooks_distance.png"
)

# --------------------------------------------------
# 8. Within-restaurant residual dependence
# --------------------------------------------------

dependence = train[
    [GROUP, "review_date"]
].copy()

dependence["residual"] = (
    pearson_residuals
)

dependence = dependence.sort_values(
    [GROUP, "review_date"]
)

dependence["lagged_residual"] = (
    dependence.groupby(GROUP)["residual"]
    .shift(1)
)

pairs = dependence.dropna(
    subset=["lagged_residual"]
)

pooled_lag_correlation = (
    pairs["residual"].corr(
        pairs["lagged_residual"]
    )
)

restaurant_correlations = []

for restaurant, group in (
    pairs.groupby(GROUP)
):

    if len(group) >= 10:

        correlation = group[
            "residual"
        ].corr(
            group["lagged_residual"]
        )

        if np.isfinite(correlation):

            restaurant_correlations.append(
                correlation
            )

dependence_summary = {

    "within_restaurant_residual_pairs": len(pairs),

    "pooled_lag_one_correlation": float(
        pooled_lag_correlation
    ),

    "restaurants_with_eligible_pairs": len(
        restaurant_correlations
    ),

    "median_restaurant_lag_correlation": (
        float(np.median(restaurant_correlations))
        if restaurant_correlations
        else None
    )
}

print("\nRESIDUAL DEPENDENCE")

print(
    json.dumps(
        dependence_summary,
        indent=4
    )
)

# --------------------------------------------------
# 9. Validation calibration
# --------------------------------------------------

observed_fraction, mean_prediction = (
    calibration_curve(
        y_validation,
        validation_prob,
        n_bins=10,
        strategy="quantile"
    )
)

calibration_table = pd.DataFrame({

    "mean_predicted_probability": (
        mean_prediction
    ),

    "observed_negative_fraction": (
        observed_fraction
    )
})

calibration_table.to_csv(
    RESULTS_DIR / "statistical_calibration.csv",
    index=False
)

print("\nVALIDATION CALIBRATION TABLE")

print(
    calibration_table.round(6)
    .to_string(index=False)
)

# Calibration intercept and slope.
# Ideal intercept = 0; ideal slope = 1.

logit_probability = np.log(
    validation_prob / (1 - validation_prob)
)

calibration_X = sm.add_constant(
    logit_probability
)

calibration_model = sm.GLM(
    y_validation,
    calibration_X,
    family=sm.families.Binomial()
).fit(
    cov_type="cluster",
    cov_kwds={
        "groups": validation[GROUP]
    }
)

calibration_parameters = np.asarray(
    calibration_model.params
)

calibration_ci = np.asarray(
    calibration_model.conf_int()
)

calibration_summary = {

    "calibration_intercept": float(
        calibration_parameters[0]
    ),

    "calibration_intercept_ci": (
        calibration_ci[0].tolist()
    ),

    "calibration_slope": float(
        calibration_parameters[1]
    ),

    "calibration_slope_ci": (
        calibration_ci[1].tolist()
    ),

    "brier_score": float(
        brier_score_loss(
            y_validation,
            validation_prob
        )
    ),

    "log_loss": float(
        log_loss(
            y_validation,
            validation_prob
        )
    )
}

print("\nCALIBRATION SUMMARY")

print(
    json.dumps(
        calibration_summary,
        indent=4
    )
)

fig, ax = plt.subplots(
    figsize=(7, 7)
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect calibration"
)

ax.plot(
    mean_prediction,
    observed_fraction,
    marker="o",
    label="M3 validation"
)

ax.set_xlabel(
    "Mean predicted probability"
)

ax.set_ylabel(
    "Observed negative fraction"
)

ax.set_title(
    "Validation Calibration Curve"
)

ax.legend()

save_figure(
    fig,
    "04_calibration_curve.png"
)

# --------------------------------------------------
# 10. Threshold optimisation
# --------------------------------------------------

# Select thresholds using validation data only.

threshold_results = []

for threshold in np.arange(
    0.05,
    0.951,
    0.01
):

    predictions = (
        validation_prob >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1]
    ).ravel()

    threshold_results.append({

        "threshold": round(
            float(threshold), 2
        ),

        "accuracy": accuracy_score(
            y_validation,
            predictions
        ),

        "balanced_accuracy": (
            balanced_accuracy_score(
                y_validation,
                predictions
            )
        ),

        "precision": precision_score(
            y_validation,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_validation,
            predictions,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_validation,
            predictions,
            zero_division=0
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),

        "alert_percentage": float(
            predictions.mean() * 100
        ),

        # Illustrative business cost assumptions.
        # Missing a negative review costs three
        # times as much as a false warning.

        "illustrative_cost": int(
            3 * fn + fp
        )
    })

thresholds = pd.DataFrame(
    threshold_results
)

thresholds.to_csv(
    RESULTS_DIR / "threshold_analysis.csv",
    index=False
)

default = thresholds.loc[
    thresholds["threshold"] == 0.5
].iloc[0]

best_f1 = thresholds.loc[
    thresholds["f1_score"].idxmax()
]

best_balanced = thresholds.loc[
    thresholds["balanced_accuracy"].idxmax()
]

best_cost = thresholds.loc[
    thresholds["illustrative_cost"].idxmin()
]

threshold_comparison = pd.DataFrame([

    default.to_dict(),

    best_f1.to_dict(),

    best_balanced.to_dict(),

    best_cost.to_dict()

], index=[

    "Default threshold",

    "Maximum F1",

    "Maximum balanced accuracy",

    "Minimum illustrative cost"

])

print("\nTHRESHOLD COMPARISON")

print(
    threshold_comparison[[
        "threshold",
        "precision",
        "recall",
        "f1_score",
        "balanced_accuracy",
        "alert_percentage",
        "illustrative_cost"
    ]].round(6).to_string()
)

threshold_comparison.to_csv(
    RESULTS_DIR / "threshold_comparison.csv"
)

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
        thresholds["threshold"],
        thresholds[metric],
        label=metric
    )

ax.axvline(
    0.5,
    linestyle="--",
    label="Default threshold"
)

ax.axvline(
    best_f1["threshold"],
    linestyle=":",
    label="Maximum F1 threshold"
)

ax.set_title(
    "Validation Threshold Analysis"
)

ax.set_xlabel(
    "Classification threshold"
)

ax.set_ylabel(
    "Metric value"
)

ax.legend()

save_figure(
    fig,
    "05_threshold_analysis.png"
)

# --------------------------------------------------
# 11. Optimised confusion matrix
# --------------------------------------------------

selected_threshold = float(
    best_f1["threshold"]
)

predictions = (
    validation_prob >= selected_threshold
).astype(int)

cm = confusion_matrix(
    y_validation,
    predictions,
    labels=[0, 1]
)

print("\nMAXIMUM-F1 CONFUSION MATRIX")

print(cm)

fig, ax = plt.subplots(
    figsize=(7, 6)
)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Non-negative",
        "Negative"
    ]
).plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

ax.set_title(
    f"Validation Confusion Matrix "
    f"(Threshold={selected_threshold:.2f})"
)

save_figure(
    fig,
    "06_optimised_confusion_matrix.png"
)

# --------------------------------------------------
# 12. Save diagnostics summary
# --------------------------------------------------

summary = {

    "model_name": model_name,

    "goodness_of_fit": gof,

    "residual_summary": residual_summary,

    "influence_summary": influence_summary,

    "dependence_summary": dependence_summary,

    "calibration_summary": calibration_summary,

    "maximum_predictor_VIF": float(
        vif["VIF"].max()
    ),

    "quadratic_departures_detected": (
        linearity.loc[
            linearity["holm_adjusted_p"] < 0.05,
            "feature"
        ].tolist()
    ),

    "default_threshold": 0.5,

    "maximum_f1_threshold": selected_threshold,

    "maximum_f1": float(
        best_f1["f1_score"]
    ),

    "maximum_f1_recall": float(
        best_f1["recall"]
    ),

    "maximum_f1_precision": float(
        best_f1["precision"]
    ),

    "minimum_cost_threshold": float(
        best_cost["threshold"]
    ),

    "illustrative_false_negative_cost": 3,

    "illustrative_false_positive_cost": 1,

    "test_set_accessed": False
}

with (
    RESULTS_DIR / "statistical_diagnostics.json"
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

print("FINAL DIAGNOSTICS SUMMARY")

print("=" * 70)

print(
    json.dumps(
        summary,
        indent=4
    )
)

print("\nDiagnostic tables saved.")

print("Six diagnostic figures generated.")

print("Final test dataset remains reserved.")

print("\nSTATISTICAL DIAGNOSTICS COMPLETE")
