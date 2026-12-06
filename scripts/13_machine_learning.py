
"""
DineSense Analytics
Milestone 3.1: Machine Learning and Feature Selection

Compares Decision Tree, Random Forest and
Histogram Gradient Boosting classifiers.

Final test dataset remains reserved.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.feature_selection import (
    mutual_info_classif,
    SelectFromModel
)

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "reports" / "results"

FIGURES_DIR = (
    ROOT / "reports" / "figures" / "machine_learning"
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

assert (
    train["review_date"].max()
    < validation["review_date"].min()
)

assert not (
    set(train["review_id"])
    & set(validation["review_id"])
)

# Use the same assessment period as
# the enhanced statistical model.

validation = validation.sort_values(
    ["review_date", "review_id"]
).reset_index(drop=True)

cutoff = validation.loc[
    len(validation) // 2,
    "review_date"
]

assessment = validation.loc[
    validation["review_date"] >= cutoff
].copy()

X_train = train[FEATURES].copy()
y_train = train[TARGET].copy()

X_assessment = assessment[FEATURES].copy()
y_assessment = assessment[TARGET].copy()

assert np.isfinite(
    X_train.to_numpy()
).all()

assert np.isfinite(
    X_assessment.to_numpy()
).all()

print("=" * 70)
print("DINESENSE MACHINE LEARNING")
print("=" * 70)

print("\nTraining observations:", len(train))

print(
    "Assessment observations:",
    len(assessment)
)

print("Assessment cutoff:", cutoff)

print("Candidate features:", len(FEATURES))

print(
    "Training negative prevalence:",
    round(y_train.mean(), 6)
)

# --------------------------------------------------
# 3. Filter feature selection
# --------------------------------------------------

mi_scores = mutual_info_classif(
    X_train,
    y_train,
    random_state=SEED,
    discrete_features=[
        feature == "previous_rating"
        for feature in FEATURES
    ]
)

mi_table = pd.DataFrame({
    "feature": FEATURES,
    "mutual_information": mi_scores
}).sort_values(
    "mutual_information",
    ascending=False
)

# Provisional top-five feature subset.

filter_features = (
    mi_table.head(5)["feature"].tolist()
)

print("\nMUTUAL INFORMATION FEATURE RANKING")

print(
    mi_table.round(6).to_string(index=False)
)

print(
    "\nFilter-selected features:",
    filter_features
)

mi_table.to_csv(
    RESULTS_DIR / "mutual_information_features.csv",
    index=False
)

# --------------------------------------------------
# 4. Embedded feature selection
# --------------------------------------------------

# Scaling is fitted exclusively on training data.
# Scaling is needed for the regularised selector,
# not for the tree-based prediction models.

scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    X_train
)

l1_model = LogisticRegression(
    penalty="l1",
    solver="liblinear",
    C=0.05,
    max_iter=3000,
    random_state=SEED
)

l1_model.fit(
    X_scaled,
    y_train
)

selector = SelectFromModel(
    l1_model,
    prefit=True,
    threshold=1e-6
)

selected_mask = selector.get_support()

embedded_features = [
    feature
    for feature, selected in zip(
        FEATURES,
        selected_mask
    )
    if selected
]

if not embedded_features:

    raise RuntimeError(
        "L1 selector retained no features."
    )

embedded_table = pd.DataFrame({

    "feature": FEATURES,

    "standardised_l1_coefficient": (
        l1_model.coef_[0]
    ),

    "selected": selected_mask
})

print("\nEMBEDDED FEATURE SELECTION")

print(
    embedded_table.round(6)
    .to_string(index=False)
)

print(
    "\nEmbedded-selected features:",
    embedded_features
)

embedded_table.to_csv(
    RESULTS_DIR / "embedded_feature_selection.csv",
    index=False
)

# --------------------------------------------------
# 5. Feature configurations
# --------------------------------------------------

feature_sets = {

    "all_features": FEATURES,

    "filter_selected": filter_features,

    "embedded_selected": embedded_features
}

# --------------------------------------------------
# 6. Initial machine learning models
# --------------------------------------------------

algorithms = {

    "Decision_Tree": DecisionTreeClassifier(
        max_depth=6,
        min_samples_leaf=50,
        random_state=SEED
    ),

    "Random_Forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=20,
        max_features="sqrt",
        n_jobs=-1,
        random_state=SEED
    ),

    "Histogram_Gradient_Boosting":
        HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=SEED
        )
}

# --------------------------------------------------
# 7. Evaluation function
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

        "balanced_accuracy":
            balanced_accuracy_score(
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

        "average_precision":
            average_precision_score(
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
# 8. Fit all model configurations
# --------------------------------------------------

results = []

fitted_models = {}

for algorithm_name, estimator in (
    algorithms.items()
):

    for subset_name, selected_features in (
        feature_sets.items()
    ):

        experiment_name = (
            f"{algorithm_name}_{subset_name}"
        )

        print("\n" + "=" * 70)
        print("FITTING:", experiment_name)
        print("=" * 70)

        model = clone(estimator)

        start = time.perf_counter()

        model.fit(
            X_train[selected_features],
            y_train
        )

        fit_seconds = (
            time.perf_counter() - start
        )

        train_probabilities = model.predict_proba(
            X_train[selected_features]
        )[:, 1]

        start = time.perf_counter()

        assessment_probabilities = (
            model.predict_proba(
                X_assessment[selected_features]
            )[:, 1]
        )

        prediction_seconds = (
            time.perf_counter() - start
        )

        train_metrics = evaluate(
            y_train,
            train_probabilities
        )

        assessment_metrics = evaluate(
            y_assessment,
            assessment_probabilities
        )

        row = {

            "experiment": experiment_name,

            "algorithm": algorithm_name,

            "feature_subset": subset_name,

            "number_of_features": len(
                selected_features
            ),

            "fit_seconds": fit_seconds,

            "prediction_seconds":
                prediction_seconds,

            "training_roc_auc":
                train_metrics["roc_auc"],

            "training_log_loss":
                train_metrics["log_loss"],

            "auc_generalisation_gap": (
                train_metrics["roc_auc"]
                - assessment_metrics["roc_auc"]
            )
        }

        for metric, value in (
            assessment_metrics.items()
        ):

            row["assessment_" + metric] = (
                float(value)
            )

        results.append(row)

        fitted_models[experiment_name] = {

            "model": model,

            "algorithm": algorithm_name,

            "features": selected_features,

            "feature_subset": subset_name
        }

        print(
            "Number of features:",
            len(selected_features)
        )

        print(
            "Training time:",
            round(fit_seconds, 4),
            "seconds"
        )

        print(
            "Training ROC-AUC:",
            round(train_metrics["roc_auc"], 6)
        )

        print(
            "Assessment ROC-AUC:",
            round(
                assessment_metrics["roc_auc"],
                6
            )
        )

        print(
            "Assessment log loss:",
            round(
                assessment_metrics["log_loss"],
                6
            )
        )

        print(
            "Assessment average precision:",
            round(
                assessment_metrics["average_precision"],
                6
            )
        )

# --------------------------------------------------
# 9. Model comparison
# --------------------------------------------------

comparison = pd.DataFrame(
    results
).sort_values(
    "assessment_log_loss"
).reset_index(drop=True)

comparison.to_csv(
    RESULTS_DIR / "initial_ml_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("MACHINE LEARNING MODEL COMPARISON")
print("=" * 70)

display_columns = [
    "algorithm",
    "feature_subset",
    "number_of_features",
    "training_roc_auc",
    "assessment_roc_auc",
    "assessment_average_precision",
    "assessment_log_loss",
    "assessment_brier_score",
    "auc_generalisation_gap",
    "fit_seconds"
]

print(
    comparison[display_columns]
    .round(6)
    .to_string(index=False)
)

# --------------------------------------------------
# 10. Feature selection impact
# --------------------------------------------------

feature_impact = []

for algorithm_name in algorithms:

    subset = comparison.loc[
        comparison["algorithm"] == algorithm_name
    ]

    reference = subset.loc[
        subset["feature_subset"] == "all_features"
    ].iloc[0]

    for _, row in subset.iterrows():

        feature_impact.append({

            "algorithm": algorithm_name,

            "feature_subset":
                row["feature_subset"],

            "number_of_features":
                int(row["number_of_features"]),

            "auc_change": (
                row["assessment_roc_auc"]
                - reference["assessment_roc_auc"]
            ),

            "log_loss_change": (
                row["assessment_log_loss"]
                - reference["assessment_log_loss"]
            ),

            "fit_time_change_seconds": (
                row["fit_seconds"]
                - reference["fit_seconds"]
            )
        })

impact = pd.DataFrame(
    feature_impact
)

print("\nFEATURE SELECTION IMPACT")

print(
    impact.round(6).to_string(index=False)
)

impact.to_csv(
    RESULTS_DIR / "feature_selection_impact.csv",
    index=False
)

# --------------------------------------------------
# 11. Mutual information figure
# --------------------------------------------------

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ranking = mi_table.sort_values(
    "mutual_information"
)

ax.barh(
    ranking["feature"],
    ranking["mutual_information"]
)

ax.set_xlabel("Mutual information")

ax.set_title(
    "Training-Only Mutual Information Ranking"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "01_mutual_information.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------------
# 12. Model comparison figure
# --------------------------------------------------

fig, ax = plt.subplots(
    figsize=(12, 7)
)

plot_data = comparison.pivot(
    index="algorithm",
    columns="feature_subset",
    values="assessment_roc_auc"
)

plot_data.plot(
    kind="bar",
    ax=ax
)

ax.set_ylabel("Assessment ROC-AUC")

ax.set_title(
    "Machine Learning and Feature Selection"
)

ax.set_ylim(0, 1)

ax.tick_params(
    axis="x",
    rotation=15
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "02_ml_auc_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------------
# 13. Generalisation gap figure
# --------------------------------------------------

fig, ax = plt.subplots(
    figsize=(12, 7)
)

positions = np.arange(
    len(comparison)
)

ax.barh(
    positions - 0.18,
    comparison["training_roc_auc"],
    height=0.35,
    label="Training"
)

ax.barh(
    positions + 0.18,
    comparison["assessment_roc_auc"],
    height=0.35,
    label="Assessment"
)

ax.set_yticks(
    positions
)

ax.set_yticklabels(
    comparison["experiment"]
)

ax.set_xlim(0, 1)

ax.set_xlabel("ROC-AUC")

ax.set_title(
    "Training and Assessment Generalisation"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "03_ml_generalisation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------------
# 14. Provisional model selection
# --------------------------------------------------

best_row = comparison.iloc[0]

best_name = str(
    best_row["experiment"]
)

best_bundle = fitted_models[best_name]

best_bundle["random_seed"] = SEED

best_bundle["selection_status"] = (
    "provisional_before_hyperparameter_tuning"
)

best_bundle["test_set_accessed"] = False

joblib.dump(
    best_bundle,
    MODELS_DIR / "ml_initial_candidate.pkl"
)

# --------------------------------------------------
# 15. Compare with statistical benchmark
# --------------------------------------------------

statistical_summary_path = (
    RESULTS_DIR
    / "final_statistical_summary.json"
)

with statistical_summary_path.open(
    "r",
    encoding="utf-8"
) as file:

    statistical = json.load(file)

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
            statistical["assessment_brier_score"]
    },

    {
        "model": best_name,

        "roc_auc":
            float(best_row["assessment_roc_auc"]),

        "average_precision":
            float(
                best_row["assessment_average_precision"]
            ),

        "log_loss":
            float(best_row["assessment_log_loss"]),

        "brier_score":
            float(best_row["assessment_brier_score"])
    }
])

print("\nSTATISTICAL VS INITIAL ML BENCHMARK")

print(
    benchmark.round(6).to_string(index=False)
)

benchmark.to_csv(
    RESULTS_DIR / "initial_statistical_ml_benchmark.csv",
    index=False
)

# --------------------------------------------------
# 16. Final summary
# --------------------------------------------------

summary = {

    "algorithms_evaluated": len(algorithms),

    "feature_configurations": len(feature_sets),

    "experiments_completed": len(comparison),

    "training_observations": len(train),

    "assessment_observations": len(assessment),

    "original_features": FEATURES,

    "filter_selected_features": filter_features,

    "embedded_selected_features":
        embedded_features,

    "provisional_best_experiment": best_name,

    "provisional_best_algorithm":
        str(best_row["algorithm"]),

    "provisional_best_features":
        best_bundle["features"],

    "assessment_roc_auc":
        float(best_row["assessment_roc_auc"]),

    "assessment_average_precision":
        float(
            best_row["assessment_average_precision"]
        ),

    "assessment_log_loss":
        float(best_row["assessment_log_loss"]),

    "assessment_brier_score":
        float(best_row["assessment_brier_score"]),

    "auc_generalisation_gap":
        float(best_row["auc_generalisation_gap"]),

    "fit_seconds":
        float(best_row["fit_seconds"]),

    "test_set_accessed": False
}

with (
    RESULTS_DIR / "initial_ml_summary.json"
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
print("INITIAL MACHINE LEARNING SUMMARY")
print("=" * 70)

print(
    json.dumps(
        summary,
        indent=4
    )
)

print("\nFeature selection tables saved.")
print("Model comparison tables saved.")
print("Three machine learning figures generated.")
print("Provisional ML candidate saved.")
print("Final test dataset remains reserved.")

print("\nINITIAL MACHINE LEARNING COMPLETE")
