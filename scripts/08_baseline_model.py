
"""
DineSense Analytics
Milestone 2.1: Baseline Statistical Model

Establish reference performance using
training prevalence and majority-class predictions.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.dummy import DummyClassifier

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

# Project directories

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "reports" / "results"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures" / "statistical"

for directory in [
    RESULTS_DIR,
    MODELS_DIR,
    FIGURES_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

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

# Load development data only

train = pd.read_csv(
    DATA_DIR / "dinesense_train.csv"
)

validation = pd.read_csv(
    DATA_DIR / "dinesense_validation.csv"
)

X_train = train[FEATURES]
y_train = train[TARGET]

X_validation = validation[FEATURES]
y_validation = validation[TARGET]

assert not X_train.isna().any().any()
assert not X_validation.isna().any().any()

assert set(y_train.unique()) == {0, 1}
assert set(y_validation.unique()) == {0, 1}

print("=" * 65)
print("DINESENSE ANALYTICS")
print("BASELINE STATISTICAL MODELLING")
print("=" * 65)

print("\nTraining observations:", len(train))
print("Validation observations:", len(validation))

print(
    "Training negative prevalence:",
    round(y_train.mean() * 100, 4),
    "%"
)

print(
    "Validation negative prevalence:",
    round(y_validation.mean() * 100, 4),
    "%"
)

# Fit the baseline classifier

baseline = DummyClassifier(
    strategy="prior",
    random_state=SEED
)

baseline.fit(X_train, y_train)


def evaluate_model(model, X, y):

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    metrics = {
        "accuracy": accuracy_score(
            y, predictions
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y, predictions
        ),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y, predictions, zero_division=0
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

    return metrics, predictions, probabilities


# Evaluate training and validation performance

train_metrics, _, _ = evaluate_model(
    baseline,
    X_train,
    y_train
)

validation_metrics, predictions, probabilities = (
    evaluate_model(
        baseline,
        X_validation,
        y_validation
    )
)

results = pd.DataFrame({
    "training": train_metrics,
    "validation": validation_metrics
})

print("\nBASELINE PERFORMANCE")
print(results.round(6).to_string())

results.to_csv(
    RESULTS_DIR / "baseline_metrics.csv"
)

# Confusion matrix

cm = confusion_matrix(
    y_validation,
    predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

print("\nVALIDATION CONFUSION MATRIX")
print(cm)

print("\nTrue negatives:", tn)
print("False positives:", fp)
print("False negatives:", fn)
print("True positives:", tp)

fig, ax = plt.subplots(figsize=(7, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Non-negative",
        "Negative"
    ]
)

display.plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

ax.set_title(
    "Baseline Model - Validation Confusion Matrix"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "01_baseline_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Save the baseline model locally

joblib.dump(
    baseline,
    MODELS_DIR / "baseline_model.pkl"
)

# Save the research summary

summary = {
    "model": "Prior probability baseline",
    "random_seed": SEED,
    "training_observations": len(train),
    "validation_observations": len(validation),
    "training_negative_prevalence": float(
        y_train.mean()
    ),
    "classification_threshold": 0.5,
    "training_metrics": {
        key: float(value)
        for key, value in train_metrics.items()
    },
    "validation_metrics": {
        key: float(value)
        for key, value in validation_metrics.items()
    },
    "confusion_matrix": {
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    },
    "test_set_accessed": False
}

with (
    RESULTS_DIR / "baseline_summary.json"
).open("w", encoding="utf-8") as file:

    json.dump(
        summary,
        file,
        indent=4
    )

print("\nBaseline model saved successfully.")

print("Performance metrics saved successfully.")

print("Confusion matrix figure saved successfully.")

print("Final test dataset remains reserved.")

print("\nBASELINE MODELLING COMPLETE")
