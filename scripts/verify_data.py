"""
Quick verification script to check the state of all MongoDB collections.

Prints document counts, sample documents, and basic statistics
for each collection in the pipeline.

Usage:
    python scripts/verify_data.py
"""

import sys
import os

# go up one level from scripts/ to reach the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dags.utils.mongo_helpers import get_database
from config.settings import (
    TAXI_COLLECTION,
    WEATHER_COLLECTION,
    ENRICHED_COLLECTION,
    TIP_WEATHER_AGG_COLLECTION,
    HOURLY_STATS_COLLECTION,
)


def main():
    db = get_database()

    # list all the collections we want to check
    collections = [
        TAXI_COLLECTION,
        WEATHER_COLLECTION,
        ENRICHED_COLLECTION,
        TIP_WEATHER_AGG_COLLECTION,
        HOURLY_STATS_COLLECTION,
    ]

    print("NYC Taxi & Weather Pipeline - Data Verification")

    for name in collections:
        coll = db[name]
        # count_documents({}) with empty filter counts everything in the collection
        count = coll.count_documents({})
        print(f"\n--- {name} ---")
        print(f"  Document count: {count:,}")

        if count > 0:
            # find_one fetches a single document so we can see what fields exist
            # {"_id": 0} excludes the MongoDB internal ID from the output
            sample = coll.find_one({}, {"_id": 0})
            print(f"  Fields: {list(sample.keys())}")
            print(f"  Sample: {sample}")

            # show what indexes exist on this collection
            # indexes speed up queries — good to verify they were created
            indexes = coll.index_information()
            print(f"  Indexes: {list(indexes.keys())}")

    # list every collection that exists in the database
    # useful to spot unexpected collections or confirm expected ones are there
    print(f"\nAll collections in database: {db.list_collection_names()}")
    print("\nVerification complete.")


if __name__ == "__main__":
    main()
