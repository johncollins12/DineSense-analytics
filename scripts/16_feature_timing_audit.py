
"""
DineSense Analytics
Milestone 3.4: Independent Feature-Timing Audit

Independently reconstruct historical predictors,
verify temporal integrity and inspect model inputs.

The final test dataset remains reserved.
"""

import json
import math
import time
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ==================================================
# 1. Configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "reports" / "results"

FIGURES = (
    ROOT / "reports" / "figures"
    / "feature_audit"
)

for folder in [RESULTS, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

MINIMUM_HISTORY = 5
RECENT_WINDOW = 5
TOLERANCE = 1e-8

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

print("=" * 70)
print("DINESENSE INDEPENDENT FEATURE-TIMING AUDIT")
print("=" * 70)

# ==================================================
# 2. Load development partitions
# ==================================================

train = pd.read_csv(
    DATA / "dinesense_train.csv",
    parse_dates=[
        "review_date",
        "previous_review_date"
    ]
)

validation = pd.read_csv(
    DATA / "dinesense_validation.csv",
    parse_dates=[
        "review_date",
        "previous_review_date"
    ]
)

assert (
    train["review_date"].max()
    < validation["review_date"].min()
)

assert train["review_id"].is_unique
assert validation["review_id"].is_unique

assert not (
    set(train["review_id"])
    & set(validation["review_id"])
)

development = pd.concat(
    [train, validation],
    ignore_index=True
)

development_end = (
    development["review_date"].max()
)

print("\nDEVELOPMENT DATA")

print("Training rows:", len(train))
print("Validation rows:", len(validation))
print("Total development rows:", len(development))
print("Development cutoff:", development_end)

# ==================================================
# 3. Load raw historical observations
# ==================================================

raw = pd.read_csv(

    DATA / "dinesense_raw.csv",

    usecols=[
        "review_id",
        "restaurant_id",
        "review_date",
        "stars"
    ],

    parse_dates=["review_date"]
)

# Restrict the independent reconstruction to
# the development period.

raw = raw.loc[
    raw["review_date"] <= development_end
].copy()

assert raw["review_id"].is_unique
assert raw["review_date"].notna().all()
assert raw["restaurant_id"].notna().all()
assert raw["stars"].isin([1, 2, 3, 4, 5]).all()

raw = raw.sort_values(
    [
        "restaurant_id",
        "review_date",
        "review_id"
    ]
).reset_index(drop=True)

print("\nRaw development-period rows:", len(raw))

# ==================================================
# 4. Remove ambiguous timestamps
# ==================================================

tied_dates = raw.duplicated(

    subset=[
        "restaurant_id",
        "review_date"
    ],

    keep=False
)

removed_ties = int(tied_dates.sum())

raw = raw.loc[
    ~tied_dates
].copy()

print(
    "Ambiguous timestamp rows excluded:",
    removed_ties
)

# ==================================================
# 5. Independent sequential reconstruction
# ==================================================

records = []

restaurant_count = 0
insufficient_history = 0

for restaurant_id, group in raw.groupby(

    "restaurant_id",
    sort=False
):

    restaurant_count += 1

    count = 0
    rating_sum = 0.0
    rating_square_sum = 0.0
    negative_count = 0

    previous_rating = None
    previous_date = None

    recent_ratings = deque(
        maxlen=RECENT_WINDOW
    )

    for row in group.itertuples(index=False):

        current_rating = float(row.stars)
        current_date = row.review_date

        # Verify that all accumulated information
        # precedes the current observation.

        if previous_date is not None:

            assert previous_date < current_date

        # Construct features BEFORE adding the
        # current review to historical information.

        if count >= MINIMUM_HISTORY:

            historical_mean = (
                rating_sum / count
            )

            historical_negative_rate = (
                negative_count / count
            )

            recent_mean = (
                sum(recent_ratings)
                / RECENT_WINDOW
            )

            recent_negative_rate = (

                sum(
                    rating <= 2
                    for rating in recent_ratings
                )

                / RECENT_WINDOW
            )

            # Sample variance calculated from
            # cumulative sums and squared sums.

            variance = (

                rating_square_sum

                - rating_sum ** 2 / count

            ) / (count - 1)

            historical_std = math.sqrt(
                max(variance, 0.0)
            )

            records.append({

                "review_id": row.review_id,

                "restaurant_id": restaurant_id,

                "review_date": current_date,

                "previous_review_date":
                    previous_date,

                "prior_review_count": count,

                "historical_mean_rating":
                    historical_mean,

                "historical_negative_rate":
                    historical_negative_rate,

                "recent_mean_rating":
                    recent_mean,

                "recent_negative_rate":
                    recent_negative_rate,

                "previous_rating":
                    previous_rating,

                "historical_rating_std":
                    historical_std,

                "rating_trend":
                    recent_mean - historical_mean,

                "log_prior_review_count":
                    math.log1p(count)
            })

        else:

            insufficient_history += 1

        # Only now is the current observation
        # added to the historical information.

        count += 1

        rating_sum += current_rating

        rating_square_sum += (
            current_rating ** 2
        )

        negative_count += int(
            current_rating <= 2
        )

        recent_ratings.append(
            current_rating
        )

        previous_rating = current_rating

        previous_date = current_date

reconstructed = pd.DataFrame(records)

assert reconstructed["review_id"].is_unique

print("\nINDEPENDENT RECONSTRUCTION")

print("Restaurants processed:", restaurant_count)

print(
    "Insufficient-history rows excluded:",
    insufficient_history
)

print(
    "Reconstructed observations:",
    len(reconstructed)
)

# ==================================================
# 6. Verify observation coverage
# ==================================================

expected_ids = set(
    development["review_id"]
)

reconstructed_ids = set(
    reconstructed["review_id"]
)

missing_ids = (
    expected_ids - reconstructed_ids
)

extra_ids = (
    reconstructed_ids - expected_ids
)

print("\nOBSERVATION COVERAGE")

print("Missing reconstructed IDs:", len(missing_ids))
print("Unexpected reconstructed IDs:", len(extra_ids))

assert len(missing_ids) == 0
assert len(extra_ids) == 0

# ==================================================
# 7. Match original and reconstructed features
# ==================================================

comparison = development.merge(

    reconstructed,

    on="review_id",

    how="inner",

    suffixes=(
        "_original",
        "_reconstructed"
    ),

    validate="one_to_one"
)

assert len(comparison) == len(development)

assert (

    comparison["restaurant_id_original"]

    == comparison["restaurant_id_reconstructed"]

).all()

assert (

    comparison["review_date_original"]

    == comparison["review_date_reconstructed"]

).all()

assert (

    comparison["previous_review_date_original"]

    == comparison["previous_review_date_reconstructed"]

).all()

assert (

    comparison["previous_review_date_reconstructed"]

    < comparison["review_date_reconstructed"]

).all()

# ==================================================
# 8. Numerical verification
# ==================================================

audit_rows = []

for feature in [

    "prior_review_count",

    *FEATURES

]:

    original = comparison[
        f"{feature}_original"
    ].to_numpy(dtype=float)

    rebuilt = comparison[
        f"{feature}_reconstructed"
    ].to_numpy(dtype=float)

    assert np.isfinite(original).all()
    assert np.isfinite(rebuilt).all()

    difference = np.abs(
        original - rebuilt
    )

    mismatches = int(
        (difference > TOLERANCE).sum()
    )

    audit_rows.append({

        "feature": feature,

        "observations_checked":
            len(comparison),

        "maximum_absolute_difference":
            float(difference.max()),

        "mean_absolute_difference":
            float(difference.mean()),

        "mismatched_observations":
            mismatches,

        "status":
            "PASS" if mismatches == 0 else "FAIL"
    })

audit = pd.DataFrame(audit_rows)

print("\nNUMERICAL FEATURE VERIFICATION")

print(
    audit.to_string(index=False)
)

audit.to_csv(

    RESULTS / "feature_timing_audit.csv",

    index=False
)

assert (
    audit["mismatched_observations"].sum()
    == 0
), "Historical feature reconstruction failed."

# ==================================================
# 9. Verify target definition
# ==================================================

expected_target = (

    development["stars"] <= 2

).astype(int)

target_mismatches = int(

    (
        expected_target
        != development["negative_review"]
    ).sum()
)

assert target_mismatches == 0

print(
    "\nTarget definition mismatches:",
    target_mismatches
)

# ==================================================
# 10. Check plausible predictor ranges
# ==================================================

range_checks = {

    "minimum_history": bool(

        (
            development["prior_review_count"]
            >= MINIMUM_HISTORY
        ).all()
    ),

    "historical_rating_range": bool(

        development["historical_mean_rating"]
        .between(1, 5).all()
    ),

    "recent_rating_range": bool(

        development["recent_mean_rating"]
        .between(1, 5).all()
    ),

    "historical_negative_rate_range": bool(

        development["historical_negative_rate"]
        .between(0, 1).all()
    ),

    "recent_negative_rate_range": bool(

        development["recent_negative_rate"]
        .between(0, 1).all()
    ),

    "previous_rating_valid": bool(

        development["previous_rating"]
        .isin([1, 2, 3, 4, 5]).all()
    ),

    "historical_std_nonnegative": bool(

        (
            development["historical_rating_std"]
            >= 0
        ).all()
    ),

    "rating_trend_range": bool(

        development["rating_trend"]
        .between(-4, 4).all()
    )
}

assert all(range_checks.values())

print("\nPREDICTOR RANGE CHECKS")

print(
    json.dumps(
        range_checks,
        indent=4
    )
)

# ==================================================
# 11. Inspect saved model predictors
# ==================================================

statistical = joblib.load(

    MODELS / "dinesense_Stat_model.pkl"
)

machine_learning = joblib.load(

    MODELS / "dinesense_ML_model.pkl"
)

baseline = joblib.load(

    MODELS / "baseline_model.pkl"
)

forbidden = {

    "stars",

    "negative_review",

    "review_text",

    "useful_votes",

    "funny_votes",

    "cool_votes",

    "review_id",

    "restaurant_id",

    "review_date",

    "review_year",

    "days_since_previous_review",

    "previous_review_date"
}

model_features = {

    "statistical":
        statistical["features"],

    "machine_learning":
        machine_learning["input_features"],

    "baseline":
        list(baseline.feature_names_in_)
}

model_audit = []

for name, predictors in model_features.items():

    prohibited_inputs = sorted(

        set(predictors) & forbidden
    )

    unknown_inputs = sorted(

        set(predictors) - set(FEATURES)
    )

    model_audit.append({

        "model": name,

        "number_of_input_features":
            len(predictors),

        "forbidden_inputs":
            prohibited_inputs,

        "unknown_inputs":
            unknown_inputs,

        "status": (

            "PASS"

            if not prohibited_inputs
            and not unknown_inputs

            else "FAIL"
        )
    })

    assert not prohibited_inputs
    assert not unknown_inputs

assert set(
    machine_learning["selected_features"]
).issubset(
    machine_learning["input_features"]
)

assert set(
    statistical["design_columns"]
) == {

    "const",

    *statistical["features"],

    "previous_rating_squared"
}

assert set(
    statistical["coefficients"]
) == set(
    statistical["design_columns"]
)

assert statistical["test_set_accessed"] is False

assert machine_learning["test_set_accessed"] is False

print("\nSAVED MODEL INPUT AUDIT")

print(
    json.dumps(
        model_audit,
        indent=4
    )
)

# ==================================================
# 12. Future-outcome invariance demonstration
# ==================================================

# Changing a future review must not change
# the features available before that review.

def history_features(history):

    values = np.asarray(
        history,
        dtype=float
    )

    return np.array([

        np.log1p(len(values)),

        values.mean(),

        (values <= 2).mean(),

        values[-5:].mean(),

        (values[-5:] <= 2).mean(),

        values[-1],

        values.std(ddof=1),

        values[-5:].mean() - values.mean()
    ])


historical_ratings = [
    5, 4, 2, 4, 3, 5, 1
]

sequence_a = historical_ratings + [1]

sequence_b = historical_ratings + [5]

features_a = history_features(
    sequence_a[:-1]
)

features_b = history_features(
    sequence_b[:-1]
)

future_invariance = bool(

    np.allclose(
        features_a,
        features_b
    )
)

assert future_invariance

print(
    "\nIllustrative future-outcome invariance:",
    future_invariance
)

# ==================================================
# 13. Generate audit figure
# ==================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.barh(

    audit["feature"],

    audit["observations_checked"]
)

ax.set_xlabel(
    "Observations independently verified"
)

ax.set_title(
    "Independent Historical Feature Verification"
)

for index, row in audit.iterrows():

    ax.text(

        row["observations_checked"] * 0.5,

        index,

        row["status"],

        ha="center",

        va="center",

        color="white",

        fontweight="bold"
    )

fig.tight_layout()

fig.savefig(

    FIGURES / "01_feature_timing_verification.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 14. Save final audit summary
# ==================================================

summary = {

    "training_observations":
        len(train),

    "validation_observations":
        len(validation),

    "development_observations":
        len(development),

    "development_cutoff":
        str(development_end),

    "reconstructed_observations":
        len(reconstructed),

    "restaurants_processed":
        restaurant_count,

    "ambiguous_timestamp_rows_excluded":
        removed_ties,

    "insufficient_history_rows_excluded":
        insufficient_history,

    "features_independently_checked":
        len(audit),

    "total_feature_values_checked":
        int(
            audit["observations_checked"].sum()
        ),

    "total_feature_mismatches":
        int(
            audit["mismatched_observations"].sum()
        ),

    "maximum_absolute_difference":
        float(
            audit["maximum_absolute_difference"].max()
        ),

    "missing_reconstructed_ids":
        len(missing_ids),

    "unexpected_reconstructed_ids":
        len(extra_ids),

    "target_definition_mismatches":
        target_mismatches,

    "range_checks":
        range_checks,

    "model_input_audit":
        model_audit,

    "illustrative_future_outcome_invariance":
        future_invariance,

    "strict_historical_order_verified":
        True,

    "prediction_protocol": (

        "Sequential next-review risk prediction "
        "using previously observed ratings"
    ),

    "test_partition_loaded":
        False,

    "audit_status":
        "PASS",

    "processing_seconds":
        round(
            time.perf_counter() - start_time,
            2
        )
}

with (

    RESULTS / "feature_timing_audit_summary.json"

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

print("FINAL FEATURE-TIMING AUDIT SUMMARY")

print("=" * 70)

print(
    json.dumps(
        summary,
        indent=4
    )
)

print("\nAudit table saved.")
print("Audit figure generated.")
print("Final test partition remains reserved.")

print("\nFEATURE-TIMING AUDIT COMPLETE")

