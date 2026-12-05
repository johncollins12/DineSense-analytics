
"""
DineSense Analytics
Stage 4: Data Cleaning and Historical Feature Engineering

All predictive features use strictly earlier reviews.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "reports" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILE = DATA_DIR / "dinesense_raw.csv"
CLEAN_FILE = DATA_DIR / "dinesense_clean.csv"

MIN_HISTORY = 5

print("=" * 65)
print("DINESENSE ANALYTICS")
print("DATA CLEANING AND FEATURE ENGINEERING")
print("=" * 65)

# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

df = pd.read_csv(RAW_FILE)

original_rows = len(df)

print("\nOriginal observations:", original_rows)
print("Original variables:", df.shape[1])

# --------------------------------------------------
# 3. Validate identifiers
# --------------------------------------------------

df = df.dropna(
    subset=["review_id", "restaurant_id"]
).copy()

missing_ids_removed = original_rows - len(df)

before = len(df)

df = df.drop_duplicates(
    subset="review_id"
).copy()

duplicates_removed = before - len(df)

# --------------------------------------------------
# 4. Validate dates
# --------------------------------------------------

df["review_date"] = pd.to_datetime(
    df["review_date"],
    errors="coerce"
)

invalid_dates = int(df["review_date"].isna().sum())

df = df.dropna(subset=["review_date"]).copy()

# --------------------------------------------------
# 5. Validate ratings
# --------------------------------------------------

df["stars"] = pd.to_numeric(
    df["stars"],
    errors="coerce"
)

valid_rating = df["stars"].isin([1, 2, 3, 4, 5])

invalid_ratings = int((~valid_rating).sum())

df = df.loc[valid_rating].copy()

df["stars"] = df["stars"].astype(int)

# --------------------------------------------------
# 6. Clean geographical variables
# --------------------------------------------------

for column in ["city", "state", "country"]:

    df[column] = (
        df[column]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("Unknown")
    )

df["state"] = df["state"].str.upper()

df["city"] = df["city"].replace({
    "Saint Louis": "St. Louis",
    "St Louis": "St. Louis"
})

# --------------------------------------------------
# 7. Validate vote counts
# --------------------------------------------------

invalid_votes = {}

for column in [
    "useful_votes",
    "funny_votes",
    "cool_votes"
]:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    invalid = (
        df[column].isna()
        | (df[column] < 0)
        | (df[column] % 1 != 0)
    )

    invalid_votes[column] = int(invalid.sum())

    # Preserve invalid values as missing.
    # Votes are not used as model predictors.

    df.loc[invalid, column] = np.nan

# --------------------------------------------------
# 8. Construct binary outcome
# --------------------------------------------------

df["negative_review"] = (
    df["stars"] <= 2
).astype(int)

# --------------------------------------------------
# 9. Sort reviews chronologically
# --------------------------------------------------

df = df.sort_values(
    ["restaurant_id", "review_date", "review_id"]
).reset_index(drop=True)

# Exclude ambiguous timestamp groups from the
# modelling dataset and its historical features.

tied_dates = df.duplicated(
    subset=["restaurant_id", "review_date"],
    keep=False
)

tied_timestamp_rows = int(tied_dates.sum())

df = df.loc[~tied_dates].copy()

df = df.reset_index(drop=True)

# --------------------------------------------------
# 10. Engineer historical features
# --------------------------------------------------

group = df.groupby(
    "restaurant_id",
    sort=False
)

df["prior_review_count"] = group.cumcount()

df["historical_mean_rating"] = (
    group["stars"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
)

df["historical_negative_rate"] = (
    group["negative_review"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
)

df["recent_mean_rating"] = (
    group["stars"].transform(
        lambda s: s.shift(1).rolling(
            window=5,
            min_periods=5
        ).mean()
    )
)

df["recent_negative_rate"] = (
    group["negative_review"].transform(
        lambda s: s.shift(1).rolling(
            window=5,
            min_periods=5
        ).mean()
    )
)

df["previous_rating"] = group["stars"].shift(1)

df["historical_rating_std"] = (
    group["stars"].transform(
        lambda s: s.shift(1).expanding().std()
    )
)

df["previous_review_date"] = (
    group["review_date"].shift(1)
)

df["days_since_previous_review"] = (
    df["review_date"] - df["previous_review_date"]
).dt.total_seconds() / 86400

df["rating_trend"] = (
    df["recent_mean_rating"]
    - df["historical_mean_rating"]
)

# Additional nonlinear transformation
df["log_prior_review_count"] = np.log1p(
    df["prior_review_count"]
)

# The calendar year is retained for
# descriptive analysis and chronological splitting.

df["review_year"] = df["review_date"].dt.year

# --------------------------------------------------
# 11. Remove insufficient-history observations
# --------------------------------------------------

before = len(df)

df = df.loc[
    df["prior_review_count"] >= MIN_HISTORY
].copy()

insufficient_history_removed = before - len(df)

# --------------------------------------------------
# 12. Define candidate predictive features
# --------------------------------------------------

features = [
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
# 13. Final validation
# --------------------------------------------------

assert len(df) >= 4000

assert df["review_id"].is_unique

assert df["negative_review"].isin([0, 1]).all()

assert df[features].notna().all().all()

assert np.isfinite(
    df[features].to_numpy()
).all()

assert (
    df["previous_review_date"] < df["review_date"]
).all()

assert df["historical_negative_rate"].between(
    0, 1
).all()

assert df["recent_negative_rate"].between(
    0, 1
).all()

assert df["historical_mean_rating"].between(
    1, 5
).all()

assert df["recent_mean_rating"].between(
    1, 5
).all()

# --------------------------------------------------
# 14. Save cleaned dataset
# --------------------------------------------------

df = df.sort_values(
    ["review_date", "restaurant_id", "review_id"]
).reset_index(drop=True)

df.to_csv(CLEAN_FILE, index=False)

# --------------------------------------------------
# 15. Generate cleaning report
# --------------------------------------------------

summary = {
    "original_observations": original_rows,
    "missing_identifier_rows_removed": missing_ids_removed,
    "duplicate_review_ids_removed": duplicates_removed,
    "invalid_dates_removed": invalid_dates,
    "invalid_ratings_removed": invalid_ratings,
    "invalid_vote_values": invalid_votes,
    "ambiguous_timestamp_rows_removed": tied_timestamp_rows,
    "insufficient_history_removed": insufficient_history_removed,
    "minimum_required_history": MIN_HISTORY,
    "clean_observations": len(df),
    "clean_variables": df.shape[1],
    "restaurants_retained": int(
        df["restaurant_id"].nunique()
    ),
    "negative_reviews": int(
        df["negative_review"].sum()
    ),
    "negative_percentage": round(
        df["negative_review"].mean() * 100, 4
    ),
    "earliest_clean_review": str(
        df["review_date"].min()
    ),
    "latest_clean_review": str(
        df["review_date"].max()
    ),
    "candidate_predictors": features,
    "missing_predictor_values": int(
        df[features].isna().sum().sum()
    ),
    "chronological_validation_passed": True
}

with (RESULTS_DIR / "cleaning_summary.json").open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)

print("\nCLEANING SUMMARY")
print(json.dumps(summary, indent=4))

print("\nENGINEERED FEATURE STATISTICS")

print(
    df[features]
    .describe()
    .round(4)
    .to_string()
)

print("\nTARGET DISTRIBUTION")

print(
    df["negative_review"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nClean dataset saved:", CLEAN_FILE)

print("\nALL DATA VALIDATION CHECKS PASSED")

print("DATA PREPARATION COMPLETE")
