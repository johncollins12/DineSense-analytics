
"""
Reusable prediction and explanation utilities
for DineSense Analytics.
"""

import numpy as np
import pandas as pd

from scipy.special import expit, logit
from scipy.stats import norm


def history_to_features(ratings):

    values = np.asarray(ratings, dtype=float)

    if values.ndim != 1 or len(values) < 5:
        raise ValueError(
            "At least five historical ratings are required."
        )

    if not np.isin(values, [1, 2, 3, 4, 5]).all():
        raise ValueError(
            "Ratings must be integers from 1 to 5."
        )

    recent = values[-5:]

    return pd.DataFrame([{
        "log_prior_review_count":
            np.log1p(len(values)),

        "historical_mean_rating":
            values.mean(),

        "historical_negative_rate":
            (values <= 2).mean(),

        "recent_mean_rating":
            recent.mean(),

        "recent_negative_rate":
            (recent <= 2).mean(),

        "previous_rating":
            values[-1],

        "historical_rating_std":
            values.std(ddof=1),

        "rating_trend":
            recent.mean() - values.mean()
    }])


def statistical_design(bundle, frame):

    design = frame[bundle["features"]].copy()

    design["const"] = 1.0

    design["previous_rating_squared"] = (
        design["previous_rating"]
        - bundle["previous_rating_center"]
    ) ** 2

    design = design[bundle["design_columns"]]

    if not np.isfinite(design.to_numpy()).all():
        raise ValueError("Invalid predictor values.")

    return design


def predict_probability(bundle, frame):

    model_type = bundle["model_type"]

    if model_type == "binary_logistic_regression":

        design = statistical_design(bundle, frame)

        coefficients = np.array([
            bundle["coefficients"][column]
            for column in bundle["design_columns"]
        ])

        linear = design.to_numpy() @ coefficients

    elif model_type == "machine_learning":

        raw = bundle["pipeline"].predict_proba(
            frame[bundle["input_features"]]
        )[:, 1]

        linear = logit(
            np.clip(raw, 1e-10, 1 - 1e-10)
        )

    else:

        raise ValueError("Unsupported model type.")

    calibrated = (
        bundle["calibration_intercept"]
        + bundle["calibration_slope"] * linear
    )

    return expit(calibrated)


def probability_interval(bundle, frame):

    if bundle["model_type"] != "binary_logistic_regression":
        raise ValueError(
            "This interval method requires logistic regression."
        )

    design = statistical_design(bundle, frame)

    X = design.to_numpy(dtype=float)

    beta = np.array([
        bundle["coefficients"][column]
        for column in bundle["design_columns"]
    ])

    covariance = np.asarray(
        bundle["covariance_matrix"]
    )

    slope = bundle["calibration_slope"]

    linear = (
        bundle["calibration_intercept"]
        + slope * (X @ beta)
    )

    variance = np.einsum(
        "ij,jk,ik->i",
        X,
        covariance,
        X
    )

    standard_error = (
        abs(slope)
        * np.sqrt(np.maximum(variance, 0))
    )

    z = norm.ppf(0.975)

    lower = expit(
        linear - z * standard_error
    )

    upper = expit(
        linear + z * standard_error
    )

    return lower, upper


def explain_prediction(bundle, frame, reference):

    if len(frame) != 1 or len(reference) != 1:
        raise ValueError(
            "Explanation requires one observation "
            "and one reference profile."
        )

    actual = statistical_design(
        bundle, frame
    ).iloc[0]

    typical = statistical_design(
        bundle, reference
    ).iloc[0]

    contributions = {}

    for column in bundle["design_columns"]:

        if column == "const":
            continue

        contributions[column] = float(
            bundle["calibration_slope"]
            * bundle["coefficients"][column]
            * (actual[column] - typical[column])
        )

    # Combine linear and quadratic terms so
    # previous rating is explained as one variable.

    contributions["previous_rating"] += (
        contributions.pop(
            "previous_rating_squared", 0.0
        )
    )

    explanation = pd.DataFrame([
        {
            "feature": feature,
            "log_odds_contribution": value,
            "direction": (
                "Increases estimated risk"
                if value > 0
                else "Decreases estimated risk"
                if value < 0
                else "Neutral"
            )
        }
        for feature, value in contributions.items()
    ])

    explanation["absolute_contribution"] = (
        explanation["log_odds_contribution"].abs()
    )

    return explanation.sort_values(
        "absolute_contribution",
        ascending=False
    ).reset_index(drop=True)


def predict_decision(bundle, frame):

    probability = predict_probability(
        bundle, frame
    )

    threshold = bundle["classification_threshold"]

    return pd.DataFrame({
        "negative_review_probability": probability,
        "classification_threshold": threshold,
        "elevated_risk_alert":
            (probability >= threshold).astype(int)
    })
