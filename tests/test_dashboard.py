
"""
DineSense Analytics
Automated Streamlit dashboard integration tests.

Tests application navigation, prediction accuracy,
input validation, explainability and model integrity.
"""

from pathlib import Path
import sys
import hashlib
import json
import time

import pandas as pd

from streamlit.testing.v1 import AppTest


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

APP_PATH = ROOT / "app.py"

MODEL_PATH = (
    ROOT
    / "models"
    / "dinesense_recommended_model.pkl"
)

RESULTS = ROOT / "reports" / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

START_TIME = time.perf_counter()

test_results = []


# ============================================================
# 2. TESTING UTILITIES
# ============================================================

def file_hash(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def record_test(name, passed, details=""):

    status = "PASS" if passed else "FAIL"

    test_results.append({

        "test": name,

        "status": status,

        "details": details
    })

    print(f"[{status}] {name}")

    if details:

        print(f"       {details}")


def assert_no_exceptions(application):

    errors = [

        str(exception.value)

        for exception in application.exception
    ]

    if errors:

        raise AssertionError(
            " | ".join(errors)
        )


def run_test(name, function):

    try:

        details = function()

        record_test(
            name,
            True,
            details or ""
        )

    except Exception as error:

        record_test(
            name,
            False,
            str(error)
        )


def navigate(page):

    application.sidebar.radio[0].set_value(
        page
    ).run()

    assert_no_exceptions(application)


def get_metric(label):

    for metric in application.metric:

        if metric.label == label:

            return str(metric.value)

    raise AssertionError(
        f"Metric not found: {label}"
    )


def submit_prediction(ratings):

    navigate("Risk Prediction")

    application.selectbox[0].set_value(
        "Custom rating history"
    ).run()

    application.text_area[0].set_value(
        ratings
    )

    application.button[0].click().run()

    assert_no_exceptions(application)


# ============================================================
# 3. INITIALIZE APPLICATION
# ============================================================

print("=" * 70)

print("DINESENSE DASHBOARD INTEGRATION TESTS")

print("=" * 70)

original_model_hash = file_hash(MODEL_PATH)

application = AppTest.from_file(

    str(APP_PATH),

    default_timeout=60
)

application.run()


# ============================================================
# 4. EXECUTIVE OVERVIEW
# ============================================================

def test_overview():

    navigate("Executive Overview")

    assert get_metric(
        "Modelled reviews"
    ) == "51,138"

    assert get_metric(
        "Restaurants"
    ) == "487"

    assert get_metric(
        "Held-out ROC-AUC"
    ) == "76.27%"

    assert get_metric(
        "Text reviews analysed"
    ) == "4,256"

    return "All four overview KPIs verified."


run_test(
    "Executive Overview",
    test_overview
)


# ============================================================
# 5. PREDICTION ACCURACY
# ============================================================

def test_prediction(ratings, expected):

    submit_prediction(ratings)

    actual = get_metric(
        "Estimated negative review probability"
    )

    assert actual == expected, (

        f"Expected {expected}, received {actual}"
    )

    return f"Expected {expected}; received {actual}"


scenarios = [

    (

        "Consistently high ratings",

        "5,4,5,4,5,5,4,5,4,5",

        "6.39%"
    ),

    (

        "Declining recent ratings",

        "5,5,4,5,4,3,2,2,1,2",

        "45.82%"
    ),

    (

        "Improving recent ratings",

        "1,2,2,3,2,4,4,5,4,5",

        "32.33%"
    ),

    (

        "Persistently low ratings",

        "2,1,2,3,2,1,2,2,1,2",

        "67.89%"
    ),

    (

        "Mixed customer experiences",

        "5,1,4,2,5,2,4,1,5,3",

        "42.64%"
    )
]

for name, ratings, expected in scenarios:

    run_test(

        f"Prediction: {name}",

        lambda r=ratings, e=expected:
            test_prediction(r, e)
    )


# ============================================================
# 6. INPUT VALIDATION
# ============================================================

def test_invalid_input():

    submit_prediction(
        "1,2,3,4,6"
    )

    assert len(application.error) > 0

    assert "prediction_result" not in (
        application.session_state
    )

    return "Invalid rating rejected; stale result cleared."


run_test(

    "Invalid rating validation",

    test_invalid_input
)


def test_insufficient_history():

    submit_prediction(
        "1,2,3,4"
    )

    assert len(application.error) > 0

    assert "prediction_result" not in (
        application.session_state
    )

    return "Fewer than five ratings correctly rejected."


run_test(

    "Minimum historical review requirement",

    test_insufficient_history
)


# ============================================================
# 7. EXPLAINABILITY
# ============================================================

def test_explainability():

    submit_prediction(
        "5,5,4,5,4,3,2,2,1,2"
    )

    navigate("Model Explainability")

    assert get_metric(
        "Reference probability"
    ) == "15.63%"

    assert get_metric(
        "Current estimated risk"
    ) == "45.82%"

    result = application.session_state[
        "prediction_result"
    ]

    assert result["explanation"][
        "explanation_verified"
    ]

    assert len(

        result["explanation"][
            "contributions"
        ]

    ) == 5

    return "Reference probability and five contributions verified."


run_test(

    "Model Explainability",

    test_explainability
)


# ============================================================
# 8. CUSTOMER FEEDBACK
# ============================================================

def test_feedback():

    navigate("Customer Feedback")

    assert get_metric(
        "Documents"
    ) == "4,256"

    assert get_metric(
        "Themes"
    ) == "9"

    assert get_metric(
        "Overall negative rate"
    ) == "18.35%"

    application.selectbox[0].set_value(
        1
    ).run()

    assert_no_exceptions(application)

    assert get_metric(
        "Negative review prevalence"
    ) == "69.11%"

    application.selectbox[0].set_value(
        5
    ).run()

    assert_no_exceptions(application)

    warnings = [

        str(item.value)

        for item in application.warning
    ]

    assert any(

        "84.62%" in message

        for message in warnings
    )

    return "Nine themes, service risk and concentration warning verified."


run_test(

    "Customer Feedback",

    test_feedback
)


# ============================================================
# 9. MODEL PERFORMANCE
# ============================================================

def test_model_performance():

    navigate("Model Performance")

    assert get_metric(
        "Test observations"
    ) == "7,671"

    metrics = [

        "roc_auc",

        "average_precision",

        "f1_score",

        "recall",

        "precision",

        "balanced_accuracy",

        "accuracy",

        "log_loss",

        "brier_score"
    ]

    for metric in metrics:

        application.selectbox[0].set_value(
            metric
        ).run()

        assert_no_exceptions(application)

    return "All nine comparison metric selections tested."


run_test(

    "Model Performance",

    test_model_performance
)


# ============================================================
# 10. MONITORING AND ETHICS
# ============================================================

def test_monitoring():

    navigate("Monitoring and Ethics")

    errors = [

        str(item.value)

        for item in application.error
    ]

    assert any(

        "redistribution" in message.lower()

        for message in errors
    )

    return "Monitoring page and dataset governance notice verified."


run_test(

    "Monitoring and Ethics",

    test_monitoring
)


# ============================================================
# 11. FROZEN MODEL INTEGRITY
# ============================================================

def test_model_integrity():

    assert original_model_hash == file_hash(
        MODEL_PATH
    )

    return "Recommended model SHA-256 remains unchanged."


run_test(

    "Frozen model integrity",

    test_model_integrity
)


# ============================================================
# 12. SAVE TEST EVIDENCE
# ============================================================

results_table = pd.DataFrame(
    test_results
)

results_table.to_csv(

    RESULTS / "dashboard_integration_tests.csv",

    index=False
)

passed = int(

    (results_table["status"] == "PASS").sum()
)

failed = int(

    (results_table["status"] == "FAIL").sum()
)

summary = {

    "application": "DineSense Analytics",

    "testing_method": "Streamlit AppTest",

    "total_tests": len(results_table),

    "passed": passed,

    "failed": failed,

    "pass_rate": passed / len(results_table),

    "frozen_model_integrity_verified": (

        original_model_hash == file_hash(MODEL_PATH)
    ),

    "execution_seconds": round(

        time.perf_counter() - START_TIME,

        2
    )
}

with open(

    RESULTS / "dashboard_testing_summary.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# 13. FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)

print("FINAL DASHBOARD TESTING SUMMARY")

print("=" * 70)

print(
    results_table.to_string(index=False)
)

print(
    json.dumps(summary, indent=4)
)

if failed:

    print("\nDASHBOARD TESTING REQUIRES INVESTIGATION")

    sys.exit(1)

print("\nALL DASHBOARD INTEGRATION TESTS PASSED")
