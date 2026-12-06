
"""
DineSense Analytics
Milestone 3.6: Model Recommendation and Explainability
"""

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from scipy.special import logit

from prediction_utils import (
    history_to_features,
    predict_probability,
    probability_interval,
    explain_prediction,
    predict_decision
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
    / "explainability"
)

FIGURES.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("DINESENSE MODEL RECOMMENDATION")
print("=" * 70)

# ==================================================
# 2. Load final evaluation evidence
# ==================================================

comparison = pd.read_csv(
    RESULTS / "final_test_model_comparison.csv"
)

paired = pd.read_csv(
    RESULTS / "paired_model_comparison.csv"
)

with (
    RESULTS / "final_test_evaluation_summary.json"
).open(encoding="utf-8") as file:

    evaluation = json.load(file)

assert evaluation["frozen_models_unchanged"]
assert evaluation["same_test_observations"]

assert not evaluation["test_set_used_for_training"]
assert not evaluation["test_set_used_for_threshold_tuning"]
assert not evaluation["test_set_used_for_calibration"]

indexed = comparison.set_index("model")

stat = indexed.loc[
    "Enhanced_Logistic_Regression"
]

ml = indexed.loc["Random_Forest"]

baseline = indexed.loc["Baseline"]

# ==================================================
# 3. Calculate operational improvements
# ==================================================

improvements = {

    "log_loss_reduction_vs_baseline_pct":
        float(
            100 * (
                baseline["log_loss"]
                - stat["log_loss"]
            ) / baseline["log_loss"]
        ),

    "brier_reduction_vs_baseline_pct":
        float(
            100 * (
                baseline["brier_score"]
                - stat["brier_score"]
            ) / baseline["brier_score"]
        ),

    "illustrative_cost_reduction_pct":
        float(
            100 * (
                baseline["illustrative_cost"]
                - stat["illustrative_cost"]
            ) / baseline["illustrative_cost"]
        ),

    "additional_negative_reviews_detected_vs_ml":
        int(
            stat["true_positives"]
            - ml["true_positives"]
        ),

    "additional_false_alerts_vs_ml":
        int(
            stat["false_positives"]
            - ml["false_positives"]
        )
}

print("\nOPERATIONAL IMPROVEMENTS")

print(json.dumps(improvements, indent=4))

# ==================================================
# 4. Recommendation
# ==================================================

source = MODELS / "dinesense_Stat_model.pkl"

destination = (
    MODELS / "dinesense_recommended_model.pkl"
)

source_hash = hashlib.sha256(
    source.read_bytes()
).hexdigest()

assert source_hash == evaluation["model_hashes"][
    "Enhanced_Logistic_Regression"
]

bundle = joblib.load(source)

recommendation = {

    "recommended_model":
        "Enhanced_Logistic_Regression",

    "alternative_model":
        "Random_Forest",

    "selection_basis": [

        "Lowest observed final test log loss",

        "Highest observed final test ROC-AUC",

        "Highest observed final test F1-score",

        "Higher negative review recall",

        "Lower illustrative operational cost",

        "Transparent coefficient-based explanation",

        "Compact deployment artifact"
    ],

    "statistical_superiority_established": False,

    "paired_intervals_contain_zero": bool(
        paired["interval_contains_zero"].all()
    ),

    "classification_threshold":
        bundle["classification_threshold"],

    "minimum_prior_reviews":
        bundle["minimum_prior_reviews"],

    "deployment_status":
        "Research prototype requiring prospective validation",

    "prediction_protocol":
        "Sequential next-review risk prediction",

    "limitations": [

        "Historical observational data",

        "Potential platform selection bias",

        "No causal interpretation",

        "Requires at least five prior reviews",

        "Potential temporal and calibration drift",

        "No prospective operational validation",

        "No established generalisation to Uganda",

        "Dataset redistribution permissions unresolved"
    ]
}

print("\nMODEL RECOMMENDATION")

print(json.dumps(recommendation, indent=4))

# ==================================================
# 5. Construct training reference profile
# ==================================================

train = pd.read_csv(
    DATA / "dinesense_train.csv"
)

reference = train[
    bundle["features"]
].median().to_frame().T

bundle["reference_profile"] = {

    column: float(reference.iloc[0][column])

    for column in reference.columns
}

bundle["recommendation"] = recommendation

bundle["evaluation_metadata"] = {

    "test_set_accessed": True,

    "test_set_used_for_training": False,

    "test_set_used_for_threshold_tuning": False,

    "test_set_used_for_calibration": False,

    "test_observations":
        evaluation["test_observations"],

    "test_roc_auc":
        float(stat["roc_auc"]),

    "test_log_loss":
        float(stat["log_loss"]),

    "test_f1":
        float(stat["f1_score"]),

    "test_recall":
        float(stat["recall"])
}

# ==================================================
# 6. Save recommended model
# ==================================================

joblib.dump(
    bundle,
    destination
)

loaded = joblib.load(destination)

original = joblib.load(source)

verification_frame = train[
    original["features"]
].head(100)

np.testing.assert_allclose(

    predict_probability(
        original, verification_frame
    ),

    predict_probability(
        loaded, verification_frame
    ),

    rtol=0,

    atol=1e-12
)

assert loaded["coefficients"] == original["coefficients"]

assert (
    loaded["classification_threshold"]
    == original["classification_threshold"]
)

print("\nSaved recommended model verification: PASSED")

# ==================================================
# 7. Illustrative restaurant scenarios
# ==================================================

# These are synthetic rating histories,
# not real restaurant records.

scenarios = {

    "Consistently_high_ratings": [
        5, 4, 5, 4, 5,
        5, 4, 5, 4, 5
    ],

    "Declining_recent_ratings": [
        5, 5, 4, 5, 4,
        3, 2, 2, 1, 2
    ],

    "Improving_recent_ratings": [
        1, 2, 2, 3, 2,
        4, 4, 5, 4, 5
    ],

    "Persistently_low_ratings": [
        2, 1, 2, 3, 2,
        1, 2, 2, 1, 2
    ],

    "Mixed_customer_experiences": [
        5, 1, 4, 2, 5,
        2, 4, 1, 5, 3
    ]
}

scenario_rows = []
explanation_rows = []

reference_probability = float(
    predict_probability(
        loaded, reference
    )[0]
)

for name, ratings in scenarios.items():

    frame = history_to_features(ratings)

    probability = float(
        predict_probability(
            loaded, frame
        )[0]
    )

    lower, upper = probability_interval(
        loaded, frame
    )

    decision = predict_decision(
        loaded, frame
    )

    explanation = explain_prediction(
        loaded,
        frame,
        reference
    )

    # Verify that contributions reconstruct
    # the difference in calibrated log odds.

    expected_difference = (
        logit(probability)
        - logit(reference_probability)
    )

    np.testing.assert_allclose(

        explanation[
            "log_odds_contribution"
        ].sum(),

        expected_difference,

        atol=1e-10
    )

    scenario_rows.append({

        "scenario": name,

        "historical_ratings":
            str(ratings),

        "historical_mean_rating":
            float(
                frame["historical_mean_rating"].iloc[0]
            ),

        "rating_trend":
            float(
                frame["rating_trend"].iloc[0]
            ),

        "predicted_negative_probability":
            probability,

        "lower_95":
            float(lower[0]),

        "upper_95":
            float(upper[0]),

        "elevated_risk_alert":
            int(
                decision["elevated_risk_alert"].iloc[0]
            )
    })

    explanation.insert(
        0, "scenario", name
    )

    explanation_rows.append(
        explanation
    )

scenario_results = pd.DataFrame(
    scenario_rows
)

explanations = pd.concat(
    explanation_rows,
    ignore_index=True
)

scenario_results.to_csv(

    RESULTS / "illustrative_prediction_scenarios.csv",

    index=False
)

explanations.to_csv(

    RESULTS / "local_prediction_explanations.csv",

    index=False
)

print("\nILLUSTRATIVE PREDICTION SCENARIOS")

print(

    scenario_results.drop(
        columns="historical_ratings"
    ).round(6).to_string(index=False)
)

print("\nLOCAL PREDICTION EXPLANATIONS")

print(

    explanations.round(6).to_string(index=False)
)

# ==================================================
# 8. Scenario risk comparison figure
# ==================================================

fig, ax = plt.subplots(
    figsize=(11, 6)
)

positions = np.arange(
    len(scenario_results)
)

probabilities = scenario_results[
    "predicted_negative_probability"
].to_numpy()

lower_errors = (
    probabilities
    - scenario_results["lower_95"].to_numpy()
)

upper_errors = (
    scenario_results["upper_95"].to_numpy()
    - probabilities
)

ax.barh(

    positions,

    probabilities,

    xerr=[
        lower_errors,
        upper_errors
    ],

    capsize=4
)

ax.axvline(

    loaded["classification_threshold"],

    linestyle="--",

    label="Frozen alert threshold"
)

ax.set_yticks(positions)

ax.set_yticklabels(

    scenario_results["scenario"]
    .str.replace("_", " ")
)

ax.set_xlim(0, 1)

ax.set_xlabel(
    "Estimated negative review probability"
)

ax.set_title(
    "Illustrative Restaurant Risk Scenarios"
)

ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURES / "01_illustrative_risk_scenarios.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 9. Local explanation figure
# ==================================================

example = explanations.loc[

    explanations["scenario"]
    == "Declining_recent_ratings"

].sort_values("log_odds_contribution")

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.barh(

    example["feature"],

    example["log_odds_contribution"],

    color=[
        "firebrick" if value > 0
        else "seagreen"
        for value in example[
            "log_odds_contribution"
        ]
    ]
)

ax.axvline(0, color="black")

ax.set_xlabel(
    "Contribution to calibrated log odds "
    "relative to training reference"
)

ax.set_title(
    "Local Explanation: Declining Recent Ratings"
)

fig.tight_layout()

fig.savefig(

    FIGURES / "02_local_prediction_explanation.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 10. Operational cost sensitivity
# ==================================================

cost_rows = []

for ratio in range(1, 11):

    for name, row in indexed.iterrows():

        cost_rows.append({

            "model": name,

            "false_negative_cost": ratio,

            "false_positive_cost": 1,

            "illustrative_cost": int(

                ratio * row["false_negatives"]

                + row["false_positives"]
            )
        })

cost_table = pd.DataFrame(cost_rows)

cost_table.to_csv(

    RESULTS / "operational_cost_sensitivity.csv",

    index=False
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

for name, group in cost_table.groupby("model"):

    ax.plot(

        group["false_negative_cost"],

        group["illustrative_cost"],

        marker="o",

        label=name
    )

ax.set_xlabel(
    "Cost of missed negative review"
)

ax.set_ylabel(
    "Total illustrative operational cost"
)

ax.set_title(
    "Operational Cost Sensitivity"
)

ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURES / "03_operational_cost_sensitivity.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 11. Save recommendation summary
# ==================================================

summary = {

    **recommendation,

    "operational_improvements":
        improvements,

    "reference_probability":
        reference_probability,

    "source_model_size_bytes":
        source.stat().st_size,

    "random_forest_size_bytes":
        (
            MODELS / "dinesense_ML_model.pkl"
        ).stat().st_size,

    "recommended_model_size_bytes":
        destination.stat().st_size,

    "illustrative_scenarios":
        len(scenario_results),

    "local_explanations_verified":
        True,

    "saved_predictions_verified":
        True,

    "test_model_parameters_modified":
        False,

    "test_threshold_modified":
        False,

    "probability_interval_limitation":
        "Conditional coefficient uncertainty only; "
        "excludes calibration parameter uncertainty.",

    "recommended_model_file":
        destination.name
}

with (

    RESULTS / "model_recommendation_summary.json"

).open("w", encoding="utf-8") as file:

    json.dump(
        summary,
        file,
        indent=4
    )

print("\n" + "=" * 70)

print("FINAL MODEL RECOMMENDATION SUMMARY")

print("=" * 70)

print(json.dumps(summary, indent=4))

print("\nRecommended model saved:", destination)

print("Three explainability figures generated.")

print("\nMODEL RECOMMENDATION COMPLETE")
