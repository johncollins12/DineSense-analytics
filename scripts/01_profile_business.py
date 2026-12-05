
"""
DineSense Analytics
Stage 1: Business Dataset Profiling

Purpose:
    Inspect dataset quality and identify restaurant businesses
    using memory-efficient JSON processing.
"""

import json
from pathlib import Path
from collections import Counter

# Project configuration
ROOT = Path(__file__).resolve().parents[1]

BUSINESS_FILE = (
    ROOT / "data" / "raw" / "yelp"
    / "yelp_academic_dataset_business.json"
)

OUTPUT_DIR = ROOT / "reports" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Initialise counters
total_records = 0
restaurant_records = 0
invalid_json = 0
invalid_objects = 0
missing_categories = 0
missing_attributes = 0
missing_hours = 0

city_counts = Counter()
state_counts = Counter()
category_counts = Counter()
attribute_counts = Counter()
rating_counts = Counter()
field_types = {}

print("=" * 65)
print("DINESENSE ANALYTICS")
print("BUSINESS DATASET PROFILING")
print("=" * 65)

with BUSINESS_FILE.open("r", encoding="utf-8") as file:

    for line in file:

        try:
            business = json.loads(line)

        except json.JSONDecodeError:
            invalid_json += 1
            continue

        if not isinstance(business, dict):
            invalid_objects += 1
            continue

        total_records += 1

        # Record observed data types
        for key, value in business.items():

            if key not in field_types:
                field_types[key] = set()

            field_types[key].add(type(value).__name__)

        # Inspect categories
        categories = business.get("categories")

        if isinstance(categories, str):
            categories = [
                category.strip()
                for category in categories.split(",")
                if category.strip()
            ]

        elif isinstance(categories, list):
            categories = [
                str(category).strip()
                for category in categories
            ]

        else:
            categories = []

        if not categories:
            missing_categories += 1
            continue

        # Retain businesses classified as restaurants
        if "restaurants" not in [
            category.casefold() for category in categories
        ]:
            continue

        restaurant_records += 1

        city_counts[business.get("city") or "Unknown"] += 1
        state_counts[business.get("state") or "Unknown"] += 1

        category_counts.update(categories)

        rating = business.get("stars")
        rating_counts[str(rating)] += 1

        # Inspect restaurant attributes
        attributes = business.get("attributes")

        if isinstance(attributes, dict) and attributes:
            attribute_counts.update(attributes.keys())
        else:
            missing_attributes += 1

        # Inspect operating hours
        if not business.get("hours"):
            missing_hours += 1

# Prepare aggregate summary
summary = {
    "total_business_records": total_records,
    "restaurant_records": restaurant_records,
    "invalid_json_records": invalid_json,
    "invalid_object_records": invalid_objects,
    "businesses_missing_categories": missing_categories,
    "restaurants_missing_attributes": missing_attributes,
    "restaurants_missing_hours": missing_hours,
    "top_cities": city_counts.most_common(15),
    "state_distribution": state_counts.most_common(),
    "top_categories": category_counts.most_common(20),
    "top_attributes": attribute_counts.most_common(20),
    "rating_distribution": dict(rating_counts),
    "observed_field_types": {
        key: sorted(types)
        for key, types in field_types.items()
    }
}

# Save reproducible local results
output_file = OUTPUT_DIR / "business_profile.json"

with output_file.open("w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

# Display aggregate results
print(json.dumps(summary, indent=4))

print("\nResults saved to:", output_file)
print("\nBUSINESS PROFILING COMPLETE")
