
"""
DineSense Analytics
Reusable prediction engine for restaurant customer experience risk.

Uses the frozen, calibrated statistical model without retraining.
"""

from pathlib import Path

import re
import joblib
import numpy as np
import pandas as pd

from scipy.special import expit


# ============================================================
# 1. Project paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT
    / "models"
    / "dinesense_recommended_model.pkl"
)


# ============================================================
# 2. Load the frozen model
# ============================================================

def load_model(model_path=MODEL_PATH):

    model_path = Path(model_path)

    if not model_path.exists():

        raise FileNotFoundError(
            f"Recommended model not found: {model_path}"
        )

    model = joblib.load(model_path)

    required_keys = {
        "model_type",
        "features",
        "design_columns",
        "coefficients",
        "covariance_matrix",
        "previous_rating_center",
        "calibration_intercept",
        "calibration_slope",
        "classification_threshold",
        "minimum_prior_reviews",
        "reference_profile"
    }

    missing = required_keys.difference(model)

    if missing:

        raise ValueError(
            f"Missing model components: {missing}"
        )

    if model["model_type"] != "binary_logistic_regression":

        raise ValueError("Unsupported model type.")

    columns = model["design_columns"]

    covariance = np.asarray(
        model["covariance_matrix"],
        dtype=float
    )

    if covariance.shape != (len(columns), len(columns)):

        raise ValueError("Invalid covariance matrix.")

    return model


# ============================================================
# 3. Parse and validate historical ratings
# ============================================================

def parse_ratings(text):

    if not isinstance(text, str):

        raise ValueError(
            "Ratings must be entered as text."
        )

    tokens = re.split(
        r"[\s,;]+",
        text.strip()
    )

    tokens = [
        token for token in tokens
        if token
    ]

    if not tokens:

        raise ValueError(
            "Please enter historical ratings."
        )

    if any(
        token not in {"1", "2", "3", "4", "5"}
        for token in tokens
    ):

        raise ValueError(
            "Every rating must be a whole number from 1 to 5."
        )

    return [
        int(token)
        for token in tokens
    ]


def validate_ratings(ratings, minimum=5):

    values = np.asarray(
        ratings,
        dtype=float
    )

    if values.ndim != 1:

        raise ValueError(
            "Ratings must be a one-dimensional sequence."
        )

    if len(values) < minimum:

        raise ValueError(
            f"At least {minimum} prior ratings are required."
        )

    if not np.all(np.isfinite(values)):

        raise ValueError(
            "Ratings cannot contain missing or infinite values."
        )

    if not np.all(
        np.isin(values, [1, 2, 3, 4, 5])
    ):

        raise ValueError(
            "Ratings must be whole numbers between 1 and 5."
        )

    return values


# ============================================================
# 4. Reproduce historical feature engineering
# ============================================================

def calculate_features(ratings, minimum=5):

    values = validate_ratings(
        ratings,
        minimum
    )

    recent = values[-5:]

    historical_mean = float(
        np.mean(values)
    )

    recent_mean = float(
        np.mean(recent)
    )

    features = {

        "prior_review_count": int(
            len(values)
        ),

        "log_prior_review_count": float(
            np.log1p(len(values))
        ),

        "historical_mean_rating": historical_mean,

        "historical_negative_rate": float(
            np.mean(values <= 2)
        ),

        "recent_mean_rating": recent_mean,

        "recent_negative_rate": float(
            np.mean(recent <= 2)
        ),

        "previous_rating": float(
            values[-1]
        ),

        "historical_rating_std": float(
            np.std(values, ddof=1)
        ),

        "rating_trend": float(
            recent_mean - historical_mean
        )
    }

    return features


# ============================================================
# 5. Construct statistical model design vector
# ============================================================

def build_design_vector(features, model):

    design = dict(features)

    design["const"] = 1.0

    design["previous_rating_squared"] = (
        design["previous_rating"]
        - model["previous_rating_center"]
    ) ** 2

    columns = model["design_columns"]

    vector = np.array(
        [
            design[column]
            for column in columns
        ],
        dtype=float
    )

    if not np.all(np.isfinite(vector)):

        raise ValueError(
            "Model inputs contain invalid values."
        )

    return vector


# ============================================================
# 6. Calculate calibrated probability
# ============================================================

def predict_from_features(features, model):

    x = build_design_vector(
        features,
        model
    )

    columns = model["design_columns"]

    beta = np.array(
        [
            model["coefficients"][column]
            for column in columns
        ],
        dtype=float
    )

    linear_predictor = float(
        x @ beta
    )

    intercept = float(
        model["calibration_intercept"]
    )

    slope = float(
        model["calibration_slope"]
    )

    calibrated_logit = (
        intercept
        + slope * linear_predictor
    )

    probability = float(
        expit(calibrated_logit)
    )

    # Conditional coefficient uncertainty.

    covariance = np.asarray(
        model["covariance_matrix"],
        dtype=float
    )

    variance = float(
        x @ covariance @ x
    )

    standard_error = np.sqrt(
        max(variance, 0.0)
    )

    calibrated_se = (
        abs(slope) * standard_error
    )

    lower = float(
        expit(
            calibrated_logit
            - 1.959963984540054 * calibrated_se
        )
    )

    upper = float(
        expit(
            calibrated_logit
            + 1.959963984540054 * calibrated_se
        )
    )

    threshold = float(
        model["classification_threshold"]
    )

    return {

        "probability": probability,

        "lower_95": lower,

        "upper_95": upper,

        "threshold": threshold,

        "elevated_risk_alert": bool(
            probability >= threshold
        ),

        "threshold_inside_interval": bool(
            lower <= threshold <= upper
        ),

        "linear_predictor": linear_predictor,

        "calibrated_logit": calibrated_logit,

        "interval_type": (
            "Approximate conditional 95% confidence "
            "interval for estimated probability"
        )
    }


# ============================================================
# 7. Local prediction explanations
# ============================================================

def explain_prediction(features, model):

    current = build_design_vector(
        features,
        model
    )

    reference = build_design_vector(
        model["reference_profile"],
        model
    )

    columns = model["design_columns"]

    beta = np.array(
        [
            model["coefficients"][column]
            for column in columns
        ],
        dtype=float
    )

    contributions = (
        (current - reference)
        * beta
        * model["calibration_slope"]
    )

    explanation = dict(
        zip(columns, contributions)
    )

    # Combine the linear and nonlinear previous-rating terms.

    previous_contribution = (

        explanation.pop("previous_rating")

        + explanation.pop(
            "previous_rating_squared"
        )
    )

    explanation.pop("const", None)

    explanation["previous_rating"] = (
        previous_contribution
    )

    labels = {

        "historical_mean_rating":
            "Historical mean rating",

        "rating_trend":
            "Recent rating trend",

        "log_prior_review_count":
            "Historical review volume",

        "previous_rating":
            "Most recent rating (nonlinear effect)",

        "historical_rating_std":
            "Historical rating variability"
    }

    rows = []

    for feature, contribution in explanation.items():

        rows.append({

            "feature": feature,

            "label": labels.get(
                feature,
                feature
            ),

            "log_odds_contribution": float(
                contribution
            ),

            "direction": (

                "Higher estimated risk"

                if contribution > 0

                else "Lower estimated risk"

                if contribution < 0

                else "Neutral"
            )
        })

    table = pd.DataFrame(rows)

    table["absolute_contribution"] = (

        table["log_odds_contribution"].abs()
    )

    table = table.sort_values(

        "absolute_contribution",

        ascending=False
    ).reset_index(drop=True)

    reference_prediction = predict_from_features(

        model["reference_profile"],

        model
    )

    current_prediction = predict_from_features(

        features,

        model
    )

    expected_difference = (

        current_prediction["calibrated_logit"]

        - reference_prediction["calibrated_logit"]
    )

    actual_difference = float(

        table["log_odds_contribution"].sum()
    )

    if not np.isclose(

        expected_difference,

        actual_difference,

        atol=1e-10
    ):

        raise RuntimeError(
            "Prediction explanation consistency check failed."
        )

    return {

        "contributions": table,

        "reference_probability":
            reference_prediction["probability"],

        "total_log_odds_difference":
            actual_difference,

        "explanation_verified": True
    }


# ============================================================
# 8. Operational recommendations
# ============================================================

def generate_recommendations(features, prediction, model):

    recommendations = []

    reference = model["reference_profile"]

    if prediction["elevated_risk_alert"]:

        recommendations.append(
            "Prioritise a management review of recent "
            "customer feedback and service processes."
        )

    else:

        recommendations.append(
            "Continue routine quality monitoring. "
            "Below-threshold risk does not guarantee "
            "a positive customer experience."
        )

    if features["rating_trend"] < 0:

        recommendations.append(
            "Recent ratings are below the historical "
            "average. Investigate recent changes in "
            "staffing, service delivery and food quality."
        )

    if (
        features["historical_mean_rating"]
        < reference["historical_mean_rating"]
    ):

        recommendations.append(
            "Historical ratings are below the model's "
            "reference profile. Review recurring "
            "customer concerns and corrective actions."
        )

    if (
        features["historical_rating_std"]
        > reference["historical_rating_std"]
    ):

        recommendations.append(
            "Customer ratings show relatively high "
            "variability. Investigate consistency "
            "across shifts and service periods."
        )

    if features["previous_rating"] <= 2:

        recommendations.append(
            "The latest recorded rating was negative. "
            "Review the complaint and follow appropriate "
            "service recovery procedures."
        )

    if features["prior_review_count"] < 10:

        recommendations.append(
            "The available rating history is limited. "
            "Interpret the estimated probability cautiously "
            "and continue collecting feedback."
        )

    if prediction["threshold_inside_interval"]:

        recommendations.append(
            "The probability confidence interval crosses "
            "or touches the alert threshold. Treat the "
            "classification as uncertain."
        )

    recommendations.append(
        "Historical text analysis identifies service delays "
        "and complaint handling as investigation priorities. "
        "Confirm their relevance locally rather than assuming "
        "they caused this prediction."
    )

    return recommendations


# ============================================================
# 9. Complete prediction workflow
# ============================================================

def predict_ratings(ratings, model=None):

    if model is None:

        model = load_model()

    if isinstance(ratings, str):

        ratings = parse_ratings(ratings)

    features = calculate_features(

        ratings,

        minimum=model["minimum_prior_reviews"]
    )

    prediction = predict_from_features(

        features,

        model
    )

    explanation = explain_prediction(

        features,

        model
    )

    recommendations = generate_recommendations(

        features,

        prediction,

        model
    )

    return {

        "features": features,

        "prediction": prediction,

        "explanation": explanation,

        "recommendations": recommendations
    }
