
"""
DineSense Analytics
Automated acceptance tests for the deployed prediction engine.
"""

from pathlib import Path

import sys
import ast
import hashlib

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT)
)

from app.prediction_engine import (
    load_model,
    parse_ratings,
    calculate_features,
    predict_ratings,
    MODEL_PATH
)


print("=" * 70)

print("DINESENSE PREDICTION ENGINE ACCEPTANCE TESTS")

print("=" * 70)


# ============================================================
# 1. Verify model integrity
# ============================================================

def file_hash(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


original_hash = file_hash(MODEL_PATH)

model = load_model()

print("\nModel:", model["model_name"])

print(
    "Alert threshold:",
    model["classification_threshold"]
)

print(
    "Minimum historical ratings:",
    model["minimum_prior_reviews"]
)


# ============================================================
# 2. Reproduce all verified prediction scenarios
# ============================================================

scenarios = pd.read_csv(

    ROOT

    / "reports"

    / "results"

    / "illustrative_prediction_scenarios.csv"
)

results = []

print("\nREFERENCE SCENARIO TESTS")

for _, row in scenarios.iterrows():

    ratings = ast.literal_eval(
        row["historical_ratings"]
    )

    result = predict_ratings(
        ratings,
        model
    )

    prediction = result["prediction"]

    expected = float(
        row["predicted_negative_probability"]
    )

    actual = prediction["probability"]

    difference = abs(
        actual - expected
    )

    assert np.isclose(

        actual,

        expected,

        atol=1e-10,

        rtol=0
    ), f"Probability mismatch: {row['scenario']}"

    assert np.isclose(

        prediction["lower_95"],

        row["lower_95"],

        atol=1e-5,

        rtol=0
    ), f"Lower interval mismatch: {row['scenario']}"

    assert np.isclose(

        prediction["upper_95"],

        row["upper_95"],

        atol=1e-5,

        rtol=0
    ), f"Upper interval mismatch: {row['scenario']}"

    assert (

        int(prediction["elevated_risk_alert"])

        == int(row["elevated_risk_alert"])

    ), "Alert classification mismatch."

    assert result["explanation"][
        "explanation_verified"
    ]

    results.append({

        "scenario": row["scenario"],

        "expected_probability": expected,

        "actual_probability": actual,

        "absolute_difference": difference,

        "alert": prediction[
            "elevated_risk_alert"
        ],

        "status": "PASS"
    })

    print(

        f"{row['scenario']}: "

        f"{actual:.6%} | PASS"
    )


# ============================================================
# 3. Verify feature calculations
# ============================================================

features = calculate_features(
    [5, 5, 4, 5, 4, 3, 2, 2, 1, 2]
)

assert features["prior_review_count"] == 10

assert np.isclose(
    features["historical_mean_rating"],
    3.3
)

assert np.isclose(
    features["recent_mean_rating"],
    2.0
)

assert np.isclose(
    features["rating_trend"],
    -1.3
)

assert np.isclose(
    features["historical_negative_rate"],
    0.4
)

assert np.isclose(
    features["recent_negative_rate"],
    0.8
)

assert np.isclose(
    features["log_prior_review_count"],
    np.log1p(10)
)

assert features["previous_rating"] == 2

assert np.isclose(

    features["historical_rating_std"],

    np.std(
        [5, 5, 4, 5, 4, 3, 2, 2, 1, 2],
        ddof=1
    )
)

print("\nFeature calculation tests: PASSED")


# ============================================================
# 4. Invalid input tests
# ============================================================

invalid_cases = [

    "",

    "1, 2, 3, 4",

    "1, 2, 3, 4, 6",

    "0, 1, 2, 3, 4",

    "1, 2, 3, 4, -1",

    "1, 2, 3, 4, hello",

    "1, 2, 3, 4, 3.5",

    "1, 2, 3, 4, NaN"
]

print("\nINVALID INPUT TESTS")

for case in invalid_cases:

    try:

        predict_ratings(
            case,
            model
        )

    except ValueError:

        print(
            repr(case),
            ": correctly rejected"
        )

    else:

        raise AssertionError(
            f"Invalid input accepted: {case}"
        )


# ============================================================
# 5. Valid input formatting
# ============================================================

assert parse_ratings(

    "1, 2; 3\n4 5"

) == [1, 2, 3, 4, 5]

print("\nInput formatting tests: PASSED")


# ============================================================
# 6. Boundary and uncertainty tests
# ============================================================

boundary_cases = [

    [1] * 5,

    [5] * 5,

    [3] * 5,

    [1, 5, 1, 5, 1],

    [5, 1, 5, 1, 5],

    [4] * 1000
]

for ratings in boundary_cases:

    result = predict_ratings(

        ratings,

        model
    )

    p = result["prediction"]

    assert (

        0 <= p["lower_95"]

        <= p["probability"]

        <= p["upper_95"]

        <= 1
    )

    assert len(
        result["recommendations"]
    ) > 0

    assert result["explanation"][
        "explanation_verified"
    ]

print("\nBoundary tests: PASSED")

print("Probability uncertainty tests: PASSED")

print("Recommendation generation tests: PASSED")


# ============================================================
# 7. Verify the reference profile
# ============================================================

from app.prediction_engine import predict_from_features

reference = predict_from_features(

    model["reference_profile"],

    model
)

assert np.isclose(

    reference["probability"],

    0.15625944244033052,

    atol=1e-10,

    rtol=0
)

print(

    "\nReference profile probability:",

    f"{reference['probability']:.6%}"
)

print("Reference profile test: PASSED")


# ============================================================
# 8. Verify model was not modified
# ============================================================

assert original_hash == file_hash(MODEL_PATH)

print("\nFrozen model integrity: PASSED")


# ============================================================
# 9. Save acceptance test evidence
# ============================================================

results_table = pd.DataFrame(results)

output = (

    ROOT

    / "reports"

    / "results"

    / "prediction_engine_acceptance_tests.csv"
)

results_table.to_csv(
    output,
    index=False
)

print("\nFINAL ACCEPTANCE TEST RESULTS")

print(
    results_table.to_string(index=False)
)

print(

    "\nMaximum prediction difference:",

    results_table[
        "absolute_difference"
    ].max()
)

print("\nAll five reference scenarios passed.")

print("All eight invalid input cases rejected.")

print("All six boundary cases passed.")

print("No model retraining performed.")

print("No final test data loaded.")

print("Acceptance test evidence saved.")

print("\n" + "=" * 70)

print("ALL PREDICTION ENGINE TESTS PASSED")

print("=" * 70)
