
"""
DineSense Analytics
Milestone 2.2: Binary Logistic Regression

Alternative statistical specifications,
interaction effects and cluster-robust inference.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import joblib

from scipy.stats import chi2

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
    roc_curve,
    precision_recall_curve
)

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "reports" / "results"
MODELS_DIR = ROOT / "models"

FIGURES_DIR = (
    ROOT / "reports" / "figures" / "statistical"
)

for directory in [
    RESULTS_DIR,
    MODELS_DIR,
    FIGURES_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

TARGET = "negative_review"

GROUP = "restaurant_id"

# --------------------------------------------------
# 2. Load development datasets
# --------------------------------------------------

train = pd.read_csv(
    DATA_DIR / "dinesense_train.csv"
)

validation = pd.read_csv(
    DATA_DIR / "dinesense_validation.csv"
)

y_train = train[TARGET]

y_validation = validation[TARGET]

print("=" * 70)
print("DINESENSE BINARY LOGISTIC REGRESSION")
print("=" * 70)

print("\nTraining observations:", len(train))

print(
    "Validation observations:",
    len(validation)
)

print(
    "Training restaurant clusters:",
    train[GROUP].nunique()
)

# --------------------------------------------------
# 3. Centre interaction variables
# --------------------------------------------------

interaction_variables = [
    "historical_negative_rate",
    "historical_rating_std"
]

centering_means = {}

for column in interaction_variables:

    mean_value = float(train[column].mean())

    centering_means[column] = mean_value

    train[column + "_centered"] = (
        train[column] - mean_value
    )

    validation[column + "_centered"] = (
        validation[column] - mean_value
    )

for dataset in [train, validation]:

    dataset["negative_variability_interaction"] = (
        dataset["historical_negative_rate_centered"]
        * dataset["historical_rating_std_centered"]
    )

# --------------------------------------------------
# 4. Alternative model specifications
# --------------------------------------------------

specifications = {

    "M1_historical_rating": [
        "historical_mean_rating",
        "log_prior_review_count",
        "previous_rating",
        "historical_rating_std"
    ],

    "M2_negative_history": [
        "historical_negative_rate_centered",
        "log_prior_review_count",
        "recent_negative_rate",
        "historical_rating_std_centered"
    ],

    "M3_rating_trend": [
        "historical_mean_rating",
        "rating_trend",
        "log_prior_review_count",
        "previous_rating",
        "historical_rating_std"
    ],

    "M4_interaction": [
        "historical_negative_rate_centered",
        "log_prior_review_count",
        "recent_negative_rate",
        "historical_rating_std_centered",
        "negative_variability_interaction"
    ]
}

# --------------------------------------------------
# 5. Evaluation function
# --------------------------------------------------

def evaluate(y, probabilities, threshold=0.5):

    probabilities = np.clip(
        np.asarray(probabilities),
        1e-10,
        1 - 1e-10
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {

        "accuracy": accuracy_score(
            y, predictions
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y, predictions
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

        "roc_auc": roc_auc_score(
            y, probabilities
        ),

        "average_precision": average_precision_score(
            y, probabilities
        ),

        "brier_score": brier_score_loss(
            y, probabilities
        ),

        "log_loss": log_loss(
            y, probabilities
        )
    }

# --------------------------------------------------
# 6. Fit alternative logistic models
# --------------------------------------------------

models = {}

comparison_rows = []

coefficient_tables = []

vif_tables = []

validation_probabilities = {}

for name, features in specifications.items():

    print("\n" + "=" * 70)

    print("FITTING:", name)

    print("=" * 70)

    X_train = sm.add_constant(
        train[features],
        has_constant="add"
    )

    X_validation = sm.add_constant(
        validation[features],
        has_constant="add"
    )

    assert np.isfinite(
        X_train.to_numpy()
    ).all()

    assert np.isfinite(
        X_validation.to_numpy()
    ).all()

    # Binomial GLM with logit link.
    # Cluster-robust standard errors account
    # for repeated reviews within restaurants.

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

    assert model.converged, (
        f"{name} did not converge"
    )

    models[name] = model

    train_prob = model.predict(
        X_train
    )

    validation_prob = model.predict(
        X_validation
    )

    validation_probabilities[name] = (
        validation_prob
    )

    train_metrics = evaluate(
        y_train,
        train_prob
    )

    validation_metrics = evaluate(
        y_validation,
        validation_prob
    )

    # McFadden pseudo R-squared

    pseudo_r2 = (
        1 - model.llf / model.llnull
    )

    comparison = {
        "model": name,
        "number_of_predictors": len(features),
        "converged": bool(model.converged),
        "AIC": float(model.aic),
        "log_likelihood": float(model.llf),
        "mcfadden_pseudo_r2": float(pseudo_r2),
        "training_roc_auc": train_metrics["roc_auc"],
        "training_log_loss": train_metrics["log_loss"]
    }

    for metric, value in validation_metrics.items():

        comparison[
            "validation_" + metric
        ] = float(value)

    comparison_rows.append(comparison)

    # --------------------------------------------------
    # 7. Coefficients and odds ratios
    # --------------------------------------------------

    confidence_intervals = model.conf_int()

    coefficients = pd.DataFrame({

        "model": name,

        "feature": model.params.index,

        "coefficient": model.params.values,

        "cluster_robust_se": model.bse.values,

        "p_value": model.pvalues.values,

        "odds_ratio": np.exp(
            model.params.values
        ),

        "odds_ratio_ci_lower": np.exp(
            confidence_intervals.iloc[:, 0].values
        ),

        "odds_ratio_ci_upper": np.exp(
            confidence_intervals.iloc[:, 1].values
        )
    })

    coefficient_tables.append(coefficients)

    print("\nCOEFFICIENTS AND ODDS RATIOS")

    print(
        coefficients.round(6).to_string(
            index=False
        )
    )

    # --------------------------------------------------
    # 8. Variance inflation factors
    # --------------------------------------------------

    vif = pd.DataFrame({

        "model": name,

        "feature": X_train.columns,

        "VIF": [

            variance_inflation_factor(
                X_train.to_numpy(),
                i
            )

            for i in range(
                X_train.shape[1]
            )
        ]
    })

    vif_tables.append(vif)

    print("\nVARIANCE INFLATION FACTORS")

    print(
        vif.round(4).to_string(
            index=False
        )
    )

    print("\nVALIDATION PERFORMANCE")

    for metric, value in validation_metrics.items():

        print(
            f"{metric}: {value:.6f}"
        )

    # Save provisional fitted model

    joblib.dump(
        model,
        MODELS_DIR / f"{name}.pkl"
    )

# --------------------------------------------------
# 9. Compare all specifications
# --------------------------------------------------

comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df = comparison_df.sort_values(
    "validation_log_loss"
).reset_index(drop=True)

coefficients_df = pd.concat(
    coefficient_tables,
    ignore_index=True
)

vif_df = pd.concat(
    vif_tables,
    ignore_index=True
)

comparison_df.to_csv(
    RESULTS_DIR / "logistic_model_comparison.csv",
    index=False
)

coefficients_df.to_csv(
    RESULTS_DIR / "logistic_coefficients.csv",
    index=False
)

vif_df.to_csv(
    RESULTS_DIR / "logistic_vif.csv",
    index=False
)

print("\n" + "=" * 70)
print("STATISTICAL MODEL COMPARISON")
print("=" * 70)

display_columns = [
    "model",
    "AIC",
    "mcfadden_pseudo_r2",
    "validation_accuracy",
    "validation_recall",
    "validation_f1_score",
    "validation_roc_auc",
    "validation_average_precision",
    "validation_brier_score",
    "validation_log_loss"
]

print(
    comparison_df[display_columns]
    .round(6)
    .to_string(index=False)
)

# --------------------------------------------------
# 10. Interaction effect assessment
# --------------------------------------------------

reduced = models["M2_negative_history"]

full = models["M4_interaction"]

interaction_name = (
    "negative_variability_interaction"
)

# Conventional likelihood ratio test.
# Its independence assumption is limited here.

lr_statistic = 2 * (
    full.llf - reduced.llf
)

df_difference = int(
    full.df_model - reduced.df_model
)

lr_p_value = chi2.sf(
    lr_statistic,
    df_difference
)

# Primary inference uses cluster-robust
# Wald p-value for the interaction coefficient.

interaction_summary = {

    "interaction_coefficient": float(
        full.params[interaction_name]
    ),

    "cluster_robust_p_value": float(
        full.pvalues[interaction_name]
    ),

    "conventional_lr_statistic": float(
        lr_statistic
    ),

    "conventional_lr_p_value": float(
        lr_p_value
    ),

    "reduced_model_AIC": float(
        reduced.aic
    ),

    "interaction_model_AIC": float(
        full.aic
    )
}

print("\nINTERACTION EFFECT ASSESSMENT")

print(
    json.dumps(
        interaction_summary,
        indent=4
    )
)

# --------------------------------------------------
# 11. ROC curves
# --------------------------------------------------

fig, ax = plt.subplots(
    figsize=(9, 7)
)

for name, probabilities in (
    validation_probabilities.items()
):

    fpr, tpr, _ = roc_curve(
        y_validation,
        probabilities
    )

    auc = roc_auc_score(
        y_validation,
        probabilities
    )

    ax.plot(
        fpr,
        tpr,
        label=f"{name} (AUC={auc:.3f})"
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="grey",
    label="Random discrimination"
)

ax.set_xlabel("False positive rate")

ax.set_ylabel("True positive rate")

ax.set_title(
    "Logistic Regression - Validation ROC Curves"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "02_logistic_roc_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------------
# 12. Precision-recall curves
# --------------------------------------------------

fig, ax = plt.subplots(
    figsize=(9, 7)
)

for name, probabilities in (
    validation_probabilities.items()
):

    precision, recall, _ = (
        precision_recall_curve(
            y_validation,
            probabilities
        )
    )

    ap = average_precision_score(
        y_validation,
        probabilities
    )

    ax.plot(
        recall,
        precision,
        label=f"{name} (AP={ap:.3f})"
    )

ax.axhline(
    y_validation.mean(),
    linestyle="--",
    color="grey",
    label="Prevalence baseline"
)

ax.set_xlabel("Recall")

ax.set_ylabel("Precision")

ax.set_title(
    "Logistic Regression - Precision-Recall Curves"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "03_logistic_pr_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------------
# 13. Provisional model selection
# --------------------------------------------------

best_name = str(
    comparison_df.iloc[0]["model"]
)

best_model = models[best_name]

bundle = {

    "model": best_model,

    "model_name": best_name,

    "features": specifications[best_name],

    "centering_means": centering_means,

    "classification_threshold": 0.5,

    "selection_metric": "validation_log_loss",

    "selection_status": "provisional"
}

joblib.dump(
    bundle,
    MODELS_DIR / "statistical_candidate.pkl"
)

summary = {

    "provisional_best_model": best_name,

    "selected_features": specifications[best_name],

    "centering_means": centering_means,

    "training_observations": len(train),

    "validation_observations": len(validation),

    "restaurant_clusters": int(
        train[GROUP].nunique()
    ),

    "interaction_assessment": interaction_summary,

    "test_set_accessed": False
}

with (
    RESULTS_DIR / "logistic_summary.json"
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

print("PROVISIONAL MODEL SELECTION")

print("=" * 70)

print(
    json.dumps(
        summary,
        indent=4
    )
)

print("\nAll four statistical models fitted.")

print("Coefficient tables saved.")

print("Model comparison table saved.")

print("ROC and precision-recall figures saved.")

print("Provisional statistical model saved.")

print("Final test dataset remains reserved.")

print("\nLOGISTIC REGRESSION COMPLETE")
