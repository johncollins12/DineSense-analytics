
"""
DineSense Analytics
Stage 2: Restaurant Review Dataset Profiling

Purpose:
    Establish review population, temporal coverage,
    rating distribution and data quality.
"""

import json
import time
from pathlib import Path
from collections import Counter
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw" / "yelp"
OUTPUT_DIR = ROOT / "reports" / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BUSINESS_FILE = DATA_DIR / "yelp_academic_dataset_business.json"
REVIEW_FILE = DATA_DIR / "yelp_academic_dataset_review.json"

start_time = time.perf_counter()

# --------------------------------------------------
# 1. Identify restaurant businesses
# --------------------------------------------------

restaurant_ids = set()
business_ids = set()

with BUSINESS_FILE.open("r", encoding="utf-8") as file:

    for line in file:

        business = json.loads(line)
        business_id = business.get("business_id")

        if not business_id:
            continue

        business_ids.add(business_id)

        categories = business.get("categories") or ""

        if isinstance(categories, str):
            categories = categories.split(",")

        categories = [
            str(category).strip().casefold()
            for category in categories
        ]

        if "restaurants" in categories:
            restaurant_ids.add(business_id)

print("Unique restaurant IDs:", len(restaurant_ids), flush=True)

# --------------------------------------------------
# 2. Initialise profiling counters
# --------------------------------------------------

total_reviews = 0
restaurant_reviews = 0
invalid_json = 0
invalid_objects = 0
unmatched_business = 0
invalid_ratings = 0
invalid_dates = 0
missing_text = 0
valid_reviews = 0
negative_reviews = 0

earliest_date = None
latest_date = None

rating_counts = Counter()
year_counts = Counter()
restaurant_review_counts = Counter()

field_types = {}

# --------------------------------------------------
# 3. Process reviews incrementally
# --------------------------------------------------

print("\nScanning review dataset...", flush=True)

with REVIEW_FILE.open("r", encoding="utf-8") as file:

    for line in file:

        total_reviews += 1

        if total_reviews % 500000 == 0:

            elapsed = time.perf_counter() - start_time

            print(
                f"Processed {total_reviews:,} records "
                f"| Restaurant reviews: {restaurant_reviews:,} "
                f"| Elapsed: {elapsed:.1f}s",
                flush=True
            )

        try:
            review = json.loads(line)

        except json.JSONDecodeError:
            invalid_json += 1
            continue

        if not isinstance(review, dict):
            invalid_objects += 1
            continue

        business_id = review.get("business_id")

        if business_id not in business_ids:
            unmatched_business += 1
            continue

        if business_id not in restaurant_ids:
            continue

        restaurant_reviews += 1

        for key, value in review.items():

            if key not in field_types:
                field_types[key] = set()

            field_types[key].add(type(value).__name__)

        # Validate review text

        text = review.get("text")

        if not isinstance(text, str) or not text.strip():
            missing_text += 1

        # Validate rating

        rating = review.get("stars")

        rating_valid = (
            isinstance(rating, (int, float))
            and not isinstance(rating, bool)
            and rating in (1, 2, 3, 4, 5)
        )

        if not rating_valid:
            invalid_ratings += 1

        # Validate review date

        try:
            review_date = datetime.fromisoformat(
                review.get("date", "")
            )

        except (ValueError, TypeError):
            invalid_dates += 1
            review_date = None

        if not rating_valid or review_date is None:
            continue

        valid_reviews += 1

        rating_counts[int(rating)] += 1
        year_counts[review_date.year] += 1

        restaurant_review_counts[business_id] += 1

        if rating <= 2:
            negative_reviews += 1

        if earliest_date is None or review_date < earliest_date:
            earliest_date = review_date

        if latest_date is None or review_date > latest_date:
            latest_date = review_date

# --------------------------------------------------
# 4. Calculate summary statistics
# --------------------------------------------------

negative_percentage = (
    100 * negative_reviews / valid_reviews
    if valid_reviews else 0
)

eligible_restaurants = {
    str(minimum): sum(
        count >= minimum
        for count in restaurant_review_counts.values()
    )
    for minimum in [10, 20, 50, 100, 200, 500]
}

summary = {
    "total_review_lines": total_reviews,
    "restaurant_reviews": restaurant_reviews,
    "valid_restaurant_reviews": valid_reviews,
    "invalid_json_records": invalid_json,
    "invalid_object_records": invalid_objects,
    "unmatched_business_ids": unmatched_business,
    "invalid_restaurant_ratings": invalid_ratings,
    "invalid_restaurant_dates": invalid_dates,
    "missing_restaurant_review_text": missing_text,
    "unique_restaurants_with_valid_reviews": len(
        restaurant_review_counts
    ),
    "negative_reviews": negative_reviews,
    "negative_review_percentage": round(
        negative_percentage, 4
    ),
    "earliest_review_date": (
        earliest_date.isoformat() if earliest_date else None
    ),
    "latest_review_date": (
        latest_date.isoformat() if latest_date else None
    ),
    "rating_distribution": dict(sorted(rating_counts.items())),
    "year_distribution": dict(sorted(year_counts.items())),
    "restaurants_by_minimum_review_count": eligible_restaurants,
    "observed_field_types": {
        key: sorted(types)
        for key, types in field_types.items()
    },
    "processing_seconds": round(
        time.perf_counter() - start_time, 2
    )
}

# --------------------------------------------------
# 5. Save aggregate profiling results locally
# --------------------------------------------------

output_file = OUTPUT_DIR / "review_profile.json"

with output_file.open("w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 65)
print("REVIEW DATASET PROFILING RESULTS")
print("=" * 65)

print(json.dumps(summary, indent=4))

print("\nResults saved to:", output_file)
print("REVIEW PROFILING COMPLETE")
