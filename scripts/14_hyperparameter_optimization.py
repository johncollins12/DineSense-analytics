
"""
DineSense Analytics
Milestone 3.2: Hyperparameter Optimization

Chronological cross-validation, fold-specific
feature selection and model comparison.

The final test dataset remains reserved.
"""

import json
import time
from pathlib import Path
from functools import partial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.feature_selection import (
    SelectKBest,
    mutual_info_classif,
    SelectFromModel
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss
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
    / "hyperparameter_optimization"
)

for folder in [MODELS, RESULTS, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET = "negative_review"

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

# ==================================================
# 2. Load development data only
# ==================================================

train = pd.read_csv(
    DATA / "dinesense_train.csv",
    parse_dates=["review_date"]
)

validation = pd.read_csv(
    DATA / "dinesense_validation.csv",
    parse_dates=["review_date"]
)

train = train.sort_values(
    ["review_date", "review_id"]
).reset_index(drop=True)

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

X_assessment = assessment[FEATURES]
y_assessment = assessment[TARGET]

assert np.isfinite(X_train.to_numpy()).all()
assert np.isfinite(X_assessment.to_numpy()).all()

print("=" * 70)
print("DINESENSE HYPERPARAMETER OPTIMIZATION")
print("=" * 70)

print("\nTraining observations:", len(train))
print("Calibration observations:", len(calibration))
print("Assessment observations:", len(assessment))

# ==================================================
# 3. Timestamp-aware chronological CV
# ==================================================

# Split unique timestamps rather than individual rows.
# Identical timestamps cannot cross fold boundaries.

unique_dates = np.sort(
    train["review_date"].unique()
)

date_blocks = np.array_split(
    unique_dates,
    6
)

cv_splits = []
fold_records = []

print("\nCHRONOLOGICAL CROSS-VALIDATION FOLDS")

for fold in range(1, 6):

    validation_start = date_blocks[fold][0]
    validation_end = date_blocks[fold][-1]

    train_indices = np.flatnonzero(
        train["review_date"] < validation_start
    )

    validation_indices = np.flatnonzero(
        (
            train["review_date"]
            >= validation_start
        )
        &
        (
            train["review_date"]
            <= validation_end
        )
    )

    assert len(train_indices) > 0
    assert len(validation_indices) > 0

    assert (
        train.iloc[train_indices]["review_date"].max()
        <
        train.iloc[validation_indices]["review_date"].min()
    )

    assert y_train.iloc[train_indices].nunique() == 2
    assert y_train.iloc[validation_indices].nunique() == 2

    cv_splits.append(
        (train_indices, validation_indices)
    )

    fold_records.append({
        "fold": fold,
        "training_rows": len(train_indices),
        "validation_rows": len(validation_indices),
        "training_end": str(
            train.iloc[train_indices]["review_date"].max()
        ),
        "validation_start": str(validation_start),
        "validation_end": str(validation_end),
        "validation_negative_rate": float(
            y_train.iloc[validation_indices].mean()
        )
    })

    print(
        f"Fold {fold}: "
        f"Train={len(train_indices):,} | "
        f"Validation={len(validation_indices):,} | "
        f"Validation starts={validation_start}"
    )

pd.DataFrame(fold_records).to_csv(
    RESULTS / "chronological_cv_folds.csv",
    index=False
)

# ==================================================
# 4. Fold-specific feature selection
# ==================================================

mi_function = partial(
    mutual_info_classif,
    random_state=SEED,
    discrete_features=[
        feature == "previous_rating"
        for feature in FEATURES
    ]
)

filter_selector = SelectKBest(
    score_func=mi_function,
    k=5
)

embedded_selector = Pipeline([

    ("scale", StandardScaler()),

    (
        "select",
        SelectFromModel(

            LogisticRegression(
                solver="saga",
                l1_ratio=1.0,
                C=0.05,
                max_iter=5000,
                random_state=SEED
            ),

            threshold=1e-6
        )
    )
])

selectors = [
    "passthrough",
    filter_selector,
    embedded_selector
]

# ==================================================
# 5. Model search configurations
# ==================================================

search_spaces = {

    "Decision_Tree": {

        "estimator": DecisionTreeClassifier(
            random_state=SEED
        ),

        "parameters": {

            "select": selectors,

            "model__max_depth": [
                3, 6, 10
            ],

            "model__min_samples_leaf": [
                30, 100, 250
            ]
        }
    },

    "Random_Forest": {

        "estimator": RandomForestClassifier(
            n_estimators=150,
            random_state=SEED,
            n_jobs=1
        ),

        "parameters": {

            "select": selectors,

            "model__max_depth": [
                5, 10
            ],

            "model__min_samples_leaf": [
                30, 100
            ],

            "model__max_features": [
                "sqrt", 1.0
            ]
        }
    },

    "Histogram_Gradient_Boosting": {

        "estimator": HistGradientBoostingClassifier(
            early_stopping=False,
            min_samples_leaf=50,
            random_state=SEED
        ),

        "parameters": {

            "select": selectors,

            "model__learning_rate": [
                0.03, 0.08
            ],

            "model__max_iter": [
                100, 200
            ],

            "model__max_leaf_nodes": [
                7, 15
            ],

            "model__l2_regularization": [
                1.0, 5.0
            ]
        }
    }
}

# ==================================================
# 6. Helper functions
# ==================================================

def probability_metrics(y, probabilities):

    probabilities = np.clip(
        probabilities,
        1e-10,
        1 - 1e-10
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


def selector_name(selector):

    if isinstance(selector, str):
        return "all_features"

    if isinstance(selector, SelectKBest):
        return "mutual_information"

    return "embedded_l1"


def selected_features(pipeline):

    selector = pipeline.named_steps["select"]

    if isinstance(selector, str):
        return FEATURES.copy()

    if isinstance(selector, Pipeline):

        mask = selector.named_steps[
            "select"
        ].get_support()

    else:

        mask = selector.get_support()

    return [
        feature
        for feature, keep in zip(FEATURES, mask)
        if keep
    ]


def serializable_parameters(parameters):

    output = {}

    for key, value in parameters.items():

        if key == "select":
            output[key] = selector_name(value)

        elif isinstance(value, np.generic):
            output[key] = value.item()

        else:
            output[key] = value

    return output

# ==================================================
# 7. Grid search
# ==================================================

scoring = {
    "log_loss": "neg_log_loss",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision"
}

comparison_rows = []
best_models = {}
all_search_results = []

for name, configuration in search_spaces.items():

    print("\n" + "=" * 70)
    print("OPTIMIZING:", name)
    print("=" * 70)

    pipeline = Pipeline([

        ("select", "passthrough"),

        (
            "model",
            clone(configuration["estimator"])
        )
    ])

    search = GridSearchCV(

        estimator=pipeline,

        param_grid=configuration["parameters"],

        scoring=scoring,

        refit="log_loss",

        cv=cv_splits,

        n_jobs=2,

        verbose=1,

        return_train_score=True,

        error_score="raise",

        pre_dispatch=2
    )

    model_start = time.perf_counter()

    search.fit(
        X_train,
        y_train
    )

    elapsed = (
        time.perf_counter() - model_start
    )

    best_pipeline = search.best_estimator_

    features = selected_features(
        best_pipeline
    )

    parameters = serializable_parameters(
        search.best_params_
    )

    train_probabilities = (
        best_pipeline.predict_proba(X_train)[:, 1]
    )

    assessment_probabilities = (
        best_pipeline.predict_proba(
            X_assessment
        )[:, 1]
    )

    train_metrics = probability_metrics(
        y_train,
        train_probabilities
    )

    assessment_metrics = probability_metrics(
        y_assessment,
        assessment_probabilities
    )

    best_index = search.best_index_

    cv_results = pd.DataFrame(
        search.cv_results_
    )

    cv_results["algorithm"] = name

    cv_results["feature_selection"] = [
        selector_name(value)
        for value in cv_results["param_select"]
    ]

    cv_results["cv_log_loss"] = (
        -cv_results["mean_test_log_loss"]
    )

    cv_results["cv_training_log_loss"] = (
        -cv_results["mean_train_log_loss"]
    )

    cv_results["cv_auc_gap"] = (
        cv_results["mean_train_roc_auc"]
        - cv_results["mean_test_roc_auc"]
    )

    cv_results.to_csv(
        RESULTS / f"grid_search_{name}.csv",
        index=False
    )

    all_search_results.append(cv_results)

    row = {

        "algorithm": name,

        "candidates": len(cv_results),

        "feature_selection": selector_name(
            best_pipeline.named_steps["select"]
        ),

        "number_of_features": len(features),

        "cv_log_loss": float(
            -search.best_score_
        ),

        "cv_log_loss_std": float(
            cv_results.loc[
                best_index,
                "std_test_log_loss"
            ]
        ),

        "cv_roc_auc": float(
            cv_results.loc[
                best_index,
                "mean_test_roc_auc"
            ]
        ),

        "cv_training_roc_auc": float(
            cv_results.loc[
                best_index,
                "mean_train_roc_auc"
            ]
        ),

        "training_roc_auc":
            train_metrics["roc_auc"],

        "assessment_roc_auc":
            assessment_metrics["roc_auc"],

        "assessment_average_precision":
            assessment_metrics["average_precision"],

        "assessment_log_loss":
            assessment_metrics["log_loss"],

        "assessment_brier_score":
            assessment_metrics["brier_score"],

        "assessment_auc_gap": (
            train_metrics["roc_auc"]
            - assessment_metrics["roc_auc"]
        ),

        "search_seconds": elapsed
    }

    comparison_rows.append(row)

    best_models[name] = {

        "pipeline": best_pipeline,

        "algorithm": name,

        "input_features": FEATURES.copy(),

        "selected_features": features,

        "best_parameters": parameters,

        "random_seed": SEED,

        "test_set_accessed": False
    }

    print("\nBEST PARAMETERS")

    print(
        json.dumps(parameters, indent=4)
    )

    print("\nSelected features:", features)

    print(
        "Cross-validation log loss:",
        round(row["cv_log_loss"], 6)
    )

    print(
        "Assessment ROC-AUC:",
        round(row["assessment_roc_auc"], 6)
    )

    print(
        "Assessment log loss:",
        round(row["assessment_log_loss"], 6)
    )

    print(
        "Search duration:",
        round(elapsed, 2),
        "seconds"
    )

# ==================================================
# 8. Compare optimized models
# ==================================================

comparison = pd.DataFrame(
    comparison_rows
).sort_values(
    "cv_log_loss"
).reset_index(drop=True)

comparison.to_csv(
    RESULTS / "optimized_ml_comparison.csv",
    index=False
)

combined_search = pd.concat(
    all_search_results,
    ignore_index=True
)

combined_search.to_csv(
    RESULTS / "all_hyperparameter_results.csv",
    index=False
)

print("\n" + "=" * 70)
print("OPTIMIZED MACHINE LEARNING COMPARISON")
print("=" * 70)

print(
    comparison.round(6).to_string(index=False)
)

# ==================================================
# 9. Compare before and after optimization
# ==================================================

initial = pd.read_csv(
    RESULTS / "initial_ml_comparison.csv"
)

improvement_rows = []

for _, row in comparison.iterrows():

    name = row["algorithm"]

    initial_best = initial.loc[
        initial["algorithm"] == name
    ].sort_values(
        "assessment_log_loss"
    ).iloc[0]

    improvement_rows.append({

        "algorithm": name,

        "initial_log_loss": float(
            initial_best["assessment_log_loss"]
        ),

        "optimized_log_loss": float(
            row["assessment_log_loss"]
        ),

        "log_loss_reduction": float(
            initial_best["assessment_log_loss"]
            - row["assessment_log_loss"]
        ),

        "initial_auc": float(
            initial_best["assessment_roc_auc"]
        ),

        "optimized_auc": float(
            row["assessment_roc_auc"]
        ),

        "auc_change": float(
            row["assessment_roc_auc"]
            - initial_best["assessment_roc_auc"]
        ),

        "initial_auc_gap": float(
            initial_best["auc_generalisation_gap"]
        ),

        "optimized_auc_gap": float(
            row["assessment_auc_gap"]
        )
    })

improvement = pd.DataFrame(
    improvement_rows
)

improvement.to_csv(
    RESULTS / "hyperparameter_improvement.csv",
    index=False
)

print("\nBEFORE AND AFTER OPTIMIZATION")

print(
    improvement.round(6).to_string(index=False)
)

# ==================================================
# 10. Select best ML model by training CV
# ==================================================

best_name = str(
    comparison.iloc[0]["algorithm"]
)

best_bundle = best_models[best_name]

best_bundle["selection_criterion"] = (
    "minimum_mean_chronological_cv_log_loss"
)

best_bundle["selection_status"] = (
    "selected_before_calibration_and_final_test"
)

model_path = (
    MODELS / "ml_optimized_candidate.pkl"
)

joblib.dump(
    best_bundle,
    model_path
)

# Verify model serialization.

loaded = joblib.load(model_path)

original_predictions = (
    best_bundle["pipeline"]
    .predict_proba(X_assessment)[:, 1]
)

loaded_predictions = (
    loaded["pipeline"]
    .predict_proba(X_assessment)[:, 1]
)

assert np.allclose(
    original_predictions,
    loaded_predictions,
    atol=1e-10
)

print("\nSelected algorithm:", best_name)

print(
    "Selected features:",
    best_bundle["selected_features"]
)

print("Saved model verification: PASSED")

# ==================================================
# 11. Cross-validation comparison figure
# ==================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(

    comparison["algorithm"],

    comparison["cv_log_loss"],

    yerr=comparison["cv_log_loss_std"],

    capsize=5
)

ax.set_ylabel("Mean chronological CV log loss")

ax.set_title(
    "Optimized Machine Learning Comparison"
)

ax.tick_params(axis="x", rotation=15)

fig.tight_layout()

fig.savefig(
    FIGURES / "01_optimized_cv_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 12. Before and after optimization figure
# ==================================================

fig, ax = plt.subplots(figsize=(10, 6))

positions = np.arange(len(improvement))

ax.bar(

    positions - 0.18,

    improvement["initial_log_loss"],

    width=0.35,

    label="Initial"
)

ax.bar(

    positions + 0.18,

    improvement["optimized_log_loss"],

    width=0.35,

    label="Optimized"
)

ax.set_xticks(positions)

ax.set_xticklabels(
    improvement["algorithm"],
    rotation=15
)

ax.set_ylabel("Assessment log loss")

ax.set_title(
    "Impact of Hyperparameter Optimization"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES / "02_optimization_improvement.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 13. Generalization gap figure
# ==================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(

    positions - 0.18,

    improvement["initial_auc_gap"],

    width=0.35,

    label="Initial"
)

ax.bar(

    positions + 0.18,

    improvement["optimized_auc_gap"],

    width=0.35,

    label="Optimized"
)

ax.axhline(
    0,
    linestyle="--",
    linewidth=1
)

ax.set_xticks(positions)

ax.set_xticklabels(
    improvement["algorithm"],
    rotation=15
)

ax.set_ylabel("Training minus assessment ROC-AUC")

ax.set_title(
    "Generalization Gap Before and After Tuning"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES / "03_generalization_gap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 14. Final optimization summary
# ==================================================

best_row = comparison.iloc[0]

summary = {

    "algorithms_optimized": len(search_spaces),

    "cross_validation_folds": len(cv_splits),

    "total_parameter_configurations": int(
        comparison["candidates"].sum()
    ),

    "total_cv_fits": int(
        comparison["candidates"].sum()
        * len(cv_splits)
    ),

    "selected_algorithm": best_name,

    "selected_features":
        best_bundle["selected_features"],

    "best_parameters":
        best_bundle["best_parameters"],

    "selection_criterion":
        best_bundle["selection_criterion"],

    "cv_log_loss": float(
        best_row["cv_log_loss"]
    ),

    "cv_log_loss_std": float(
        best_row["cv_log_loss_std"]
    ),

    "cv_roc_auc": float(
        best_row["cv_roc_auc"]
    ),

    "assessment_roc_auc": float(
        best_row["assessment_roc_auc"]
    ),

    "assessment_log_loss": float(
        best_row["assessment_log_loss"]
    ),

    "assessment_average_precision": float(
        best_row["assessment_average_precision"]
    ),

    "assessment_brier_score": float(
        best_row["assessment_brier_score"]
    ),

    "assessment_auc_gap": float(
        best_row["assessment_auc_gap"]
    ),

    "model_serialization_verified": True,

    "feature_selection_inside_cv": True,

    "test_set_accessed": False,

    "total_processing_seconds": round(
        time.perf_counter() - start_time,
        2
    )
}

with (
    RESULTS / "hyperparameter_summary.json"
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
print("FINAL HYPERPARAMETER OPTIMIZATION SUMMARY")
print("=" * 70)

print(
    json.dumps(
        summary,
        indent=4
    )
)

print("\nOptimized model saved:", model_path)
print("Cross-validation results saved.")
print("Three optimization figures generated.")
print("Final test dataset remains reserved.")

print("\nHYPERPARAMETER OPTIMIZATION COMPLETE")
