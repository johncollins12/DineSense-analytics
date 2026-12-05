
"""
DineSense Analytics
Milestone 2.4: Sensitivity Analysis and Leakage Audit

Investigates the robustness of statistical findings
under alternative modelling assumptions.

The final test set remains reserved.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupKFold

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "reports" / "results"

FIGURES_DIR = (
    ROOT / "reports" / "figures" / "sensitivity"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TARGET = "negative_review"
GROUP = "restaurant_id"
SEED = 42

FEATURES = [
    "historical_mean_rating",
    "rating_trend",
    "log_prior_review_count",
    "previous_rating",
    "historical_rating_std"
]

# --------------------------------------------------
# 2. Load development data
# --------------------------------------------------

train = pd.read_csv(
    DATA_DIR / "dinesense_train.csv",
    parse_dates=["review_date"]
)

validation = pd.read_csv(
    DATA_DIR / "dinesense_validation.csv",
    parse_dates=["review_date"]
)

print("=" * 70)
print("DINESENSE SENSITIVITY ANALYSIS")
print("=" * 70)

# --------------------------------------------------
# 3. Leakage audit
# --------------------------------------------------

forbidden_features = {
    "stars",
    "negative_review",
    "review_text",
    "review_id",
    "restaurant_id",
    "review_date",
    "useful_votes",
    "funny_votes",
    "cool_votes"
}

audit = {
    "training_unique_review_ids": bool(
        train["review_id"].is_unique
    ),

    "validation_unique_review_ids": bool(
        validation["review_id"].is_unique
    ),

    "overlapping_review_ids": len(
        set(train["review_id"])
        & set(validation["review_id"])
    ),

    "chronological_order": bool(
        train["review_date"].max()
        < validation["review_date"].min()
    ),

    "forbidden_predictors": sorted(
        set(FEATURES) & forbidden_features
    ),

    "training_missing_predictors": int(
        train[FEATURES].isna().sum().sum()
    ),

    "validation_missing_predictors": int(
        validation[FEATURES].isna().sum().sum()
    ),

    "shared_restaurants": len(
        set(train[GROUP])
        & set(validation[GROUP])
    ),

    "validation_unseen_restaurants": len(
        set(validation[GROUP])
        - set(train[GROUP])
    ),

    "test_set_accessed": False
}

assert audit["training_unique_review_ids"]
assert audit["validation_unique_review_ids"]
assert audit["overlapping_review_ids"] == 0
assert audit["chronological_order"]
assert not audit["forbidden_predictors"]
assert audit["training_missing_predictors"] == 0
assert audit["validation_missing_predictors"] == 0

print("\nLEAKAGE AUDIT")
print(json.dumps(audit, indent=4))

# --------------------------------------------------
# 4. Reusable model functions
# --------------------------------------------------

def design_matrix(
    data,
    quadratic=False,
    center=0
):

    X = data[FEATURES].copy()

    if quadratic:

        X["previous_rating_squared"] = (
            data["previous_rating"] - center
        ) ** 2

    return sm.add_constant(
        X,
        has_constant="add"
    )


def fit_model(
    data,
    quadratic=False,
    robust=True
):

    center = float(
        data["previous_rating"].mean()
    )

    X = design_matrix(
        data,
        quadratic,
        center
    )

    glm = sm.GLM(
        data[TARGET],
        X,
        family=sm.families.Binomial()
    )

    if robust:

        model = glm.fit(
            cov_type="cluster",
            cov_kwds={
                "groups": data[GROUP]
            }
        )

    else:

        model = glm.fit()

    assert model.converged

    return model, center


def evaluate(
    model,
    center,
    data,
    quadratic=False,
    threshold=0.21
):

    X = design_matrix(
        data,
        quadratic,
        center
    )

    probabilities = np.clip(
        model.predict(X),
        1e-10,
        1 - 1e-10
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    y = data[TARGET]

    return {
        "roc_auc": roc_auc_score(
            y, probabilities
        ),

        "average_precision": (
            average_precision_score(
                y, probabilities
            )
        ),

        "brier_score": brier_score_loss(
            y, probabilities
        ),

        "log_loss": log_loss(
            y, probabilities
        ),

        "precision": precision_score(
            y, predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y, predictions,
            zero_division=0
        ),

        "f1_score": f1_score(
            y, predictions,
            zero_division=0
        ),

        "balanced_accuracy": (
            balanced_accuracy_score(
                y, predictions
            )
        )
    }


results = []
coefficient_results = []


def run_scenario(
    name,
    training_data,
    quadratic=False,
    robust=True
):

    model, center = fit_model(
        training_data,
        quadratic,
        robust
    )

    metrics = evaluate(
        model,
        center,
        validation,
        quadratic
    )

    row = {
        "scenario": name,
        "training_observations": len(
            training_data
        ),
        "training_restaurants": (
            training_data[GROUP].nunique()
        ),
        "AIC": float(model.aic),
        **metrics
    }

    results.append(row)

    intervals = model.conf_int()

    for feature in model.params.index:

        coefficient_results.append({
            "scenario": name,
            "feature": feature,
            "coefficient": float(
                model.params[feature]
            ),
            "standard_error": float(
                model.bse[feature]
            ),
            "p_value": float(
                model.pvalues[feature]
            ),
            "ci_lower": float(
                intervals.loc[feature].iloc[0]
            ),
            "ci_upper": float(
                intervals.loc[feature].iloc[1]
            )
        })

    print("\nSCENARIO:", name)
    print("Training rows:", len(training_data))
    print("ROC-AUC:", round(metrics["roc_auc"], 6))
    print("Log loss:", round(metrics["log_loss"], 6))
    print("F1-score:", round(metrics["f1_score"], 6))

    return model, center

# --------------------------------------------------
# 5. Reference model
# --------------------------------------------------

reference, reference_center = run_scenario(
    "Reference_M3",
    train
)

# --------------------------------------------------
# 6. Sensitivity to inference assumptions
# --------------------------------------------------

run_scenario(
    "Conventional_standard_errors",
    train,
    robust=False
)

# --------------------------------------------------
# 7. Sensitivity to influential observations
# --------------------------------------------------

influence = reference.get_influence(
    observed=True
)

cooks = np.asarray(
    influence.cooks_distance[0]
)

cook_threshold = 4 / len(train)

keep = cooks <= cook_threshold

reduced_train = train.loc[
    keep
].copy()

print(
    "\nCook-flagged observations:",
    int((~keep).sum())
)

run_scenario(
    "Exclude_Cook_flagged",
    reduced_train
)

# --------------------------------------------------
# 8. Sensitivity to minimum review history
# --------------------------------------------------

# log_prior_review_count = log(1 + prior count)

prior_count = np.expm1(
    train["log_prior_review_count"]
)

history_10 = train.loc[
    prior_count >= 10 - 1e-6
].copy()

run_scenario(
    "Minimum_10_prior_reviews",
    history_10
)

# --------------------------------------------------
# 9. Sensitivity to training period
# --------------------------------------------------

cutoff = pd.Timestamp("2015-01-01")

recent_train = train.loc[
    train["review_date"] >= cutoff
].copy()

assert recent_train[TARGET].nunique() == 2

run_scenario(
    "Training_from_2015",
    recent_train
)

# --------------------------------------------------
# 10. Nonlinear model specification
# --------------------------------------------------

quadratic_model, quadratic_center = run_scenario(
    "M3_quadratic_previous_rating",
    train,
    quadratic=True
)

# --------------------------------------------------
# 11. Grouped cross-validation
# --------------------------------------------------

# Restaurant-disjoint folds investigate
# generalisation to restaurants not used for fitting.
# This is complementary to chronological validation,
# not a substitute for prospective temporal testing.

group_cv = GroupKFold(
    n_splits=5
)

cv_results = []

for fold, (fit_idx, val_idx) in enumerate(
    group_cv.split(
        train,
        train[TARGET],
        groups=train[GROUP]
    ),
    start=1
):

    fold_train = train.iloc[fit_idx].copy()
    fold_validation = train.iloc[val_idx].copy()

    overlap = (
        set(fold_train[GROUP])
        & set(fold_validation[GROUP])
    )

    assert len(overlap) == 0

    fold_model, fold_center = fit_model(
        fold_train
    )

    metrics = evaluate(
        fold_model,
        fold_center,
        fold_validation
    )

    cv_results.append({
        "fold": fold,
        "training_observations": len(
            fold_train
        ),
        "validation_observations": len(
            fold_validation
        ),
        "restaurant_overlap": len(overlap),
        **metrics
    })

    print(
        f"\nGrouped fold {fold}: "
        f"AUC={metrics['roc_auc']:.6f}, "
        f"Log loss={metrics['log_loss']:.6f}"
    )

cv_df = pd.DataFrame(cv_results)

cv_df.to_csv(
    RESULTS_DIR / "statistical_group_cv.csv",
    index=False
)

print("\nGROUPED CROSS-VALIDATION SUMMARY")

print(
    cv_df[
        ["roc_auc", "log_loss", "f1_score"]
    ].agg(["mean", "std"])
    .round(6)
    .to_string()
)

# --------------------------------------------------
# 12. Compare sensitivity scenarios
# --------------------------------------------------

sensitivity = pd.DataFrame(results)

reference_loss = float(
    sensitivity.iloc[0]["log_loss"]
)

reference_auc = float(
    sensitivity.iloc[0]["roc_auc"]
)

sensitivity["log_loss_change"] = (
    sensitivity["log_loss"] - reference_loss
)

sensitivity["auc_change"] = (
    sensitivity["roc_auc"] - reference_auc
)

coefficients = pd.DataFrame(
    coefficient_results
)

sensitivity.to_csv(
    RESULTS_DIR / "statistical_sensitivity.csv",
    index=False
)

coefficients.to_csv(
    RESULTS_DIR / "sensitivity_coefficients.csv",
    index=False
)

print("\n" + "=" * 70)
print("SENSITIVITY COMPARISON")
print("=" * 70)

print(
    sensitivity[[
        "scenario",
        "training_observations",
        "roc_auc",
        "log_loss",
        "f1_score",
        "log_loss_change"
    ]].round(6).to_string(index=False)
)

# --------------------------------------------------
# 13. Coefficient stability
# --------------------------------------------------

stability = coefficients.loc[
    coefficients["feature"].isin(FEATURES)
].pivot(
    index="feature",
    columns="scenario",
    values="coefficient"
)

print("\nCOEFFICIENT STABILITY")

print(
    stability.round(6).to_string()
)

stability.to_csv(
    RESULTS_DIR / "coefficient_stability.csv"
)

# --------------------------------------------------
# 14. Sensitivity figures
# --------------------------------------------------

fig, ax = plt.subplots(
    figsize=(11, 6)
)

ax.barh(
    sensitivity["scenario"],
    sensitivity["roc_auc"]
)

ax.axvline(
    reference_auc,
    linestyle="--",
    label="Reference M3"
)

ax.set_xlabel("Validation ROC-AUC")
ax.set_title("Statistical Model Sensitivity")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "01_sensitivity_auc.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

fig, ax = plt.subplots(
    figsize=(11, 6)
)

ax.barh(
    sensitivity["scenario"],
    sensitivity["log_loss"]
)

ax.axvline(
    reference_loss,
    linestyle="--",
    label="Reference M3"
)

ax.set_xlabel("Validation log loss")
ax.set_title("Sensitivity of Probability Predictions")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "02_sensitivity_log_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------------
# 15. Save summary
# --------------------------------------------------

summary = {
    "leakage_audit": audit,

    "scenarios_evaluated": len(sensitivity),

    "cook_flagged_excluded": int(
        (~keep).sum()
    ),

    "reference_roc_auc": reference_auc,

    "reference_log_loss": reference_loss,

    "quadratic_previous_rating_p_value": float(
        quadratic_model.pvalues[
            "previous_rating_squared"
        ]
    ),

    "quadratic_model_log_loss": float(
        sensitivity.loc[
            sensitivity["scenario"]
            == "M3_quadratic_previous_rating",
            "log_loss"
        ].iloc[0]
    ),

    "group_cv_mean_auc": float(
        cv_df["roc_auc"].mean()
    ),

    "group_cv_std_auc": float(
        cv_df["roc_auc"].std()
    ),

    "group_cv_mean_log_loss": float(
        cv_df["log_loss"].mean()
    ),

    "test_set_accessed": False
}

with (
    RESULTS_DIR / "sensitivity_summary.json"
).open("w", encoding="utf-8") as file:

    json.dump(
        summary,
        file,
        indent=4
    )

print("\nFINAL SENSITIVITY SUMMARY")
print(json.dumps(summary, indent=4))

print("\nSensitivity tables saved.")
print("Grouped validation results saved.")
print("Sensitivity figures generated.")
print("Final test dataset remains reserved.")

print("\nSENSITIVITY ANALYSIS COMPLETE")
