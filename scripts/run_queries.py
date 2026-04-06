"""
Standalone script demonstrating MongoDB queries on both original
and aggregated collections.
Covers the Phase 2 requirement:
  "Query the data in MongoDB (both original and new aggregate data)
   using MongoDB queries."
Usage:
    python scripts/run_queries.py
"""

import logging
import sys
import os
import json
from datetime import datetime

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def pp(doc):
    """Pretty-print a MongoDB document (handles ObjectId, datetime)."""
    # MongoDB documents can contain datetime objects which json.dumps can't handle by default
    # this custom default function converts them to ISO strings instead
    def default(o):
        if hasattr(o, "isoformat"):
            return o.isoformat()
        return str(o)
    return json.dumps(doc, indent=2, default=default)


def run_all_queries():
    db = get_database()

    # QUERIES ON ORIGINAL COLLECTIONS
    # query 1: just count how many documents are in each collection
    print("QUERY 1: Count documents in each collection")
    for coll_name in [TAXI_COLLECTION, WEATHER_COLLECTION,
                      TIP_WEATHER_AGG_COLLECTION, HOURLY_STATS_COLLECTION]:
        count = db[coll_name].count_documents({})
        print(f"  {coll_name}: {count:,} documents")

    # query 2: peek at a few raw taxi trip documents to see the structure
    print("QUERY 2: Sample taxi trips (first 5)")
    print("=" * 70)
    for doc in db[TAXI_COLLECTION].find().limit(5):
        print(pp(doc))

    # query 3: use an aggregation pipeline to compute avg fare and tip for long trips
    # _id: None means group everything together into one result (not by any field)
    print("QUERY 3: Average fare and tip for trips > 5 miles")
    pipeline = [
        {"$match": {"trip_distance": {"$gt": 5}}},
        {
            "$group": {
                "_id": None,
                "avg_fare": {"$avg": "$fare_amount"},
                "avg_tip": {"$avg": "$tip_amount"},
                "count": {"$sum": 1},
            }
        },
    ]
    for doc in db[TAXI_COLLECTION].aggregate(pipeline):
        print(pp(doc))

    # query 4: find the 5 busiest pickup locations by trip count
    print("QUERY 4: Top 5 pickup locations by trip count")
    pipeline = [
        {"$group": {"_id": "$pulocationid", "trip_count": {"$sum": 1}}},
        {"$sort": {"trip_count": -1}},
        {"$limit": 5},
    ]
    for doc in db[TAXI_COLLECTION].aggregate(pipeline):
        print(pp(doc))

    # query 5: look at the earliest weather records to verify the data loaded correctly
    # sort("DATE", 1) means ascending order (oldest first)
    print("QUERY 5: Weather data sample (first 5 days)")
    for doc in db[WEATHER_COLLECTION].find().sort("DATE", 1).limit(5):
        print(pp(doc))

    # query 6: find all days where it snowed (SNOW > 0)
    print("QUERY 6: Days with snowfall > 0")
    snow_days = list(
        db[WEATHER_COLLECTION]
        # {"_id": 0, ...} means exclude _id and only return DATE, SNOW, TMAX
        .find({"SNOW": {"$gt": 0}}, {"_id": 0, "DATE": 1, "SNOW": 1, "TMAX": 1})
        .sort("DATE", 1)
    )
    print(f"  Found {len(snow_days)} snow days")
    # only print the first 10 so the output doesn't get too long
    for doc in snow_days[:10]:
        print(f"  {pp(doc)}")

    # QUERIES ON AGGREGATED / ENRICHED COLLECTIONS
    # query 7: read from the pre-computed tip_by_weather aggregate collection
    print("QUERY 7: Tip percentage by weather condition (from tip_by_weather)")
    for doc in db[TIP_WEATHER_AGG_COLLECTION].find({}, {"_id": 0}).sort("total_trips", -1):
        print(pp(doc))

    # query 8: use $lookup to join on the fly and find trips that happened on snowy days
    # this is a live join — different from reading from the enriched_trips collection
    print("QUERY 8: Taxi trips on snowy days (via $lookup with weather)")
    pipeline = [
        # filter to a few known snowy dates first to keep the query fast
        {"$match": {"pickup_date": {"$in": ["2023-02-01", "2023-02-27", "2023-02-28", "2023-03-07"]}}},
        # $lookup joins taxi_trips with weather_daily on the date field
        {"$lookup": {"from": WEATHER_COLLECTION, "localField": "pickup_date",
                     "foreignField": "DATE", "as": "wx"}},
        # $unwind flattens the "wx" array into a single object per trip
        {"$unwind": "$wx"},
        # only keep trips where it actually snowed that day
        {"$match": {"wx.SNOW": {"$gt": 0}}},
        {"$project": {"_id": 0, "pickup_date": 1, "trip_distance": 1,
                      "fare_amount": 1, "tip_amount": 1, "SNOW": "$wx.SNOW"}},
        {"$limit": 5},
    ]
    for doc in db[TAXI_COLLECTION].aggregate(pipeline):
        print(pp(doc))

    # query 9: read from the pre-computed hourly stats and filter to rainy hours only
    print("QUERY 9: Average tip by hour during rainy weather (from hourly_trip_stats)")
    for doc in db[HOURLY_STATS_COLLECTION].find(
        {"weather_condition": {"$in": ["Light Rain", "Heavy Rain"]}},
        {"_id": 0},
    ).sort("pickup_hour", 1):
        print(pp(doc))

    # query 10: read the final tip summary from the aggregated collection
    print("QUERY 10: Compare avg tip by weather (from tip_by_weather aggregate)")
    for doc in db[TIP_WEATHER_AGG_COLLECTION].find(
        {},
        {"_id": 0, "weather_condition": 1, "avg_tip_percentage": 1,
         "avg_tip_amount": 1, "total_trips": 1},
    ).sort("total_trips", -1):
        print(pp(doc))

    print("All queries complete!")


if __name__ == "__main__":
    run_all_queries()
