
"""
DineSense Analytics
Stage 5: Chronological Data Partitioning

Establish a common untouched test set for all models.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "reports" / "results"

df = pd.read_csv(
    DATA_DIR / "dinesense_clean.csv",
    parse_dates=["review_date", "previous_review_date"]
)

df = df.sort_values(
    ["review_date", "restaurant_id", "review_id"]
).reset_index(drop=True)

n = len(df)

validation_start = df.iloc[int(n * 0.70)]["review_date"]
test_start = df.iloc[int(n * 0.85)]["review_date"]

train = df.loc[
    df["review_date"] < validation_start
].copy()

validation = df.loc[
    (df["review_date"] >= validation_start)
    & (df["review_date"] < test_start)
].copy()

test = df.loc[
    df["review_date"] >= test_start
].copy()

assert len(train) + len(validation) + len(test) == n

assert train["review_date"].max() < validation["review_date"].min()

assert validation["review_date"].max() < test["review_date"].min()

assert set(train["review_id"]).isdisjoint(
    validation["review_id"]
)

assert set(train["review_id"]).isdisjoint(
    test["review_id"]
)

assert set(validation["review_id"]).isdisjoint(
    test["review_id"]
)

summary = {}

for name, partition in [
    ("train", train),
    ("validation", validation),
    ("test", test)
]:

    assert partition["negative_review"].nunique() == 2

    partition.to_csv(
        DATA_DIR / f"dinesense_{name}.csv",
        index=False
    )

    summary[name] = {
        "observations": len(partition),
        "percentage": round(len(partition) / n * 100, 2),
        "restaurants": int(
            partition["restaurant_id"].nunique()
        ),
        "earliest_date": str(
            partition["review_date"].min()
        ),
        "latest_date": str(
            partition["review_date"].max()
        )
    }

    # Do not inspect test outcome prevalence during EDA.
    if name != "test":

        summary[name]["negative_percentage"] = round(
            partition["negative_review"].mean() * 100,
            4
        )

summary["validation_start"] = str(validation_start)
summary["test_start"] = str(test_start)

summary["train_test_restaurant_overlap"] = len(
    set(train["restaurant_id"])
    & set(test["restaurant_id"])
)

summary["test_restaurants_not_in_training"] = len(
    set(test["restaurant_id"])
    - set(train["restaurant_id"])
)

with (RESULTS_DIR / "split_summary.json").open(
    "w", encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("=" * 65)
print("DINESENSE CHRONOLOGICAL DATA PARTITION")
print("=" * 65)

print(json.dumps(summary, indent=4))

print("\nALL PARTITION VALIDATION CHECKS PASSED")
print("DATA PARTITIONING COMPLETE")
