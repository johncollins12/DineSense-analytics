
"""
DineSense Analytics
Stage 3: Reproducible Data Acquisition

Randomly sample restaurant businesses and retain
their complete customer review histories.

All generated datasets remain local.
"""

import json
import random
import hashlib
import time
from pathlib import Path
from datetime import datetime

import pandas as pd

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw" / "yelp"
OUTPUT_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "reports" / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BUSINESS_FILE = DATA_DIR / "yelp_academic_dataset_business.json"
REVIEW_FILE = DATA_DIR / "yelp_academic_dataset_review.json"

SEED = 42
SAMPLE_SIZE = 500
TEXT_SAMPLE_SIZE = 5000

VALID_REGIONS = {
    "PA", "FL", "TN", "MO", "IN", "LA",
    "NJ", "AZ", "AB", "NV", "ID", "CA",
    "IL", "DE", "NC", "CO", "HI", "MT"
}

rng = random.Random(SEED)
start_time = time.perf_counter()


def pseudonym(value):
    """Generate a consistent pseudonymous identifier."""
    return hashlib.sha256(
        str(value).encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# 2. Identify eligible restaurants
# --------------------------------------------------

restaurants = {}

print("Identifying eligible restaurants...", flush=True)

with BUSINESS_FILE.open("r", encoding="utf-8") as file:

    for line in file:

        business = json.loads(line)

        categories = business.get("categories") or ""

        if isinstance(categories, str):
            categories = categories.split(",")

        categories = [
            str(category).strip().casefold()
            for category in categories
        ]

        if "restaurants" not in categories:
            continue

        business_id = business.get("business_id")
        state = business.get("state")

        if not business_id or state not in VALID_REGIONS:
            continue

        city = (business.get("city") or "").strip()

        # Standardise known city spelling variations
        if city.casefold() in {"saint louis", "st. louis", "st louis"}:
            city = "St. Louis"

        restaurants[business_id] = {
            "city": city,
            "state": state,
            "country": "Canada" if state == "AB" else "USA"
        }

print("Eligible restaurants:", len(restaurants))

# --------------------------------------------------
# 3. Reproducible random sampling
# --------------------------------------------------

sample_ids = set(
    rng.sample(
        sorted(restaurants),
        min(SAMPLE_SIZE, len(restaurants))
    )
)

print("Selected restaurants:", len(sample_ids))

# --------------------------------------------------
# 4. Extract complete review histories
# --------------------------------------------------

structured_records = []
text_records = []

scanned = 0
duplicates = 0
invalid_records = 0

seen_reviews = set()

print("\nExtracting restaurant reviews...", flush=True)

with REVIEW_FILE.open("r", encoding="utf-8") as file:

    for line in file:

        scanned += 1

        if scanned % 1000000 == 0:

            print(
                f"Scanned: {scanned:,} | "
                f"Retained: {len(structured_records):,}",
                flush=True
            )

        try:
            review = json.loads(line)

        except json.JSONDecodeError:
            invalid_records += 1
            continue

        business_id = review.get("business_id")

        if business_id not in sample_ids:
            continue

        review_id = review.get("review_id")

        if not review_id:
            invalid_records += 1
            continue

        if review_id in seen_reviews:
            duplicates += 1
            continue

        stars = review.get("stars")

        if stars not in (1, 2, 3, 4, 5):
            invalid_records += 1
            continue

        try:
            review_date = datetime.fromisoformat(
                review["date"]
            )

        except (KeyError, ValueError, TypeError):
            invalid_records += 1
            continue

        seen_reviews.add(review_id)

        metadata = restaurants[business_id]

        review_key = pseudonym(review_id)
        restaurant_key = pseudonym(business_id)

        # Raw structured observations
        structured_records.append({
            "review_id": review_key,
            "restaurant_id": restaurant_key,
            "review_date": review_date,
            "city": metadata["city"],
            "state": metadata["state"],
            "country": metadata["country"],
            "stars": int(stars),
            "useful_votes": review.get("useful"),
            "funny_votes": review.get("funny"),
            "cool_votes": review.get("cool")
        })

        # Separate textual observations
        text = review.get("text")

        if isinstance(text, str) and text.strip():

            text_records.append({
                "review_id": review_key,
                "restaurant_id": restaurant_key,
                "review_date": review_date,
                "stars": int(stars),
                "review_text": text
            })

# --------------------------------------------------
# 5. Construct structured dataset
# --------------------------------------------------

raw_df = pd.DataFrame(structured_records)

if raw_df.empty:
    raise RuntimeError("No structured records acquired.")

raw_df = raw_df.sort_values(
    ["restaurant_id", "review_date", "review_id"]
).reset_index(drop=True)

# --------------------------------------------------
# 6. Construct separate textual dataset
# --------------------------------------------------

text_df = pd.DataFrame(text_records)

if text_df.empty:
    raise RuntimeError("No textual records acquired.")

text_df = text_df.sort_values(
    "review_id"
).reset_index(drop=True)

text_df = text_df.sample(
    n=min(TEXT_SAMPLE_SIZE, len(text_df)),
    random_state=SEED
).reset_index(drop=True)

# --------------------------------------------------
# 7. Validate examination minimum requirements
# --------------------------------------------------

assert len(raw_df) >= 4000, "Insufficient structured records."
assert raw_df.shape[1] >= 8, "Insufficient variables."
assert len(text_df) >= 300, "Insufficient text documents."

assert raw_df["review_id"].is_unique
assert text_df["review_id"].is_unique

assert set(text_df["review_id"]).issubset(
    set(raw_df["review_id"])
)

# --------------------------------------------------
# 8. Save datasets locally
# --------------------------------------------------

raw_path = OUTPUT_DIR / "dinesense_raw.csv"
text_path = OUTPUT_DIR / "dinesense_text.csv"

raw_df.to_csv(raw_path, index=False)
text_df.to_csv(text_path, index=False)

# --------------------------------------------------
# 9. Record acquisition summary
# --------------------------------------------------

summary = {
    "random_seed": SEED,
    "sampling_method": "Simple random restaurant sampling",
    "eligible_restaurants": len(restaurants),
    "sampled_restaurants": len(sample_ids),
    "restaurants_with_reviews": int(
        raw_df["restaurant_id"].nunique()
    ),
    "structured_observations": len(raw_df),
    "structured_variables": raw_df.shape[1],
    "text_documents": len(text_df),
    "text_variables": text_df.shape[1],
    "duplicate_reviews_removed": duplicates,
    "invalid_records_excluded": invalid_records,
    "earliest_review": str(raw_df["review_date"].min()),
    "latest_review": str(raw_df["review_date"].max()),
    "negative_reviews": int(
        raw_df["stars"].le(2).sum()
    ),
    "negative_percentage": round(
        raw_df["stars"].le(2).mean() * 100, 4
    ),
    "processing_seconds": round(
        time.perf_counter() - start_time, 2
    )
}

with (RESULTS_DIR / "acquisition_summary.json").open(
    "w", encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 60)
print("DATA ACQUISITION RESULTS")
print("=" * 60)

print(json.dumps(summary, indent=4))

print("\nStructured dataset saved:", raw_path)
print("Textual dataset saved:", text_path)

print("\nSTRUCTURED COLUMN NAMES:")
print(raw_df.columns.tolist())

print("\nMISSING STRUCTURED VALUES:")
print(raw_df.isna().sum().to_string())

print("\nDATA ACQUISITION COMPLETE")
