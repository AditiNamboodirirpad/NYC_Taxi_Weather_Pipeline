"""
Standalone script to run MongoDB aggregation pipelines.
Use this to manually create the aggregated collections outside of Airflow.
Assumes that taxi_trips and weather_daily collections are already populated.
Usage:
    python scripts/run_aggregations.py
"""

import logging
import sys
import os

# go up one level from scripts/ to reach the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dags.utils.mongo_helpers import (
    create_enriched_trips,
    create_tip_by_weather_aggregate,
    create_hourly_trip_stats,
    get_database,
)
from config.settings import TAXI_COLLECTION, WEATHER_COLLECTION, ENRICHED_COLLECTION

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    db = get_database()

    # check that source data exists before running aggregations
    # if these are empty it means the pipeline hasn't loaded data yet
    taxi_count = db[TAXI_COLLECTION].count_documents({})
    weather_count = db[WEATHER_COLLECTION].count_documents({})

    logger.info("Source data counts:")
    logger.info("  taxi_trips:    %d documents", taxi_count)
    logger.info("  weather_daily: %d documents", weather_count)

    # exit early with a clear error message if data is missing
    if taxi_count == 0 or weather_count == 0:
        logger.error(
            "Source collections are empty. "
            "Run the Airflow DAG or load data first."
        )
        sys.exit(1)

    # aggregation 1: join taxi trips with weather data by date
    # creates the enriched_trips collection used by aggregations 2 and 3
    logger.info("AGGREGATION 1: Creating enriched_trips collection")
    logger.info("  Joins taxi_trips with weather_daily on pickup_date = DATE")
    enriched_count = create_enriched_trips()
    logger.info("Result: %d enriched trip documents\n", enriched_count)

    # aggregation 2: compute avg tip % grouped by weather condition
    # e.g. "do people tip more on rainy days?"
    logger.info("AGGREGATION 2: Creating tip_by_weather collection")
    logger.info("  Computes avg tip %% grouped by weather condition")
    logger.info("  (Credit card payments only)")
    tip_count = create_tip_by_weather_aggregate()
    logger.info("Result: %d weather condition aggregates\n", tip_count)

    # aggregation 3: compute avg fare, tip, distance grouped by hour and weather
    # e.g. "how do 9am rainy trips compare to 9am clear trips?"
    logger.info("AGGREGATION 3: Creating hourly_trip_stats collection")
    logger.info("  Computes avg fare, tip, distance by hour & weather")
    hourly_count = create_hourly_trip_stats()
    logger.info("Result: %d hourly stat documents\n", hourly_count)

    # drop enriched_trips to free up MongoDB free-tier storage (512 MB limit)
    # the downstream aggregates (tip_by_weather, hourly_stats) are already saved
    # so we don't need the enriched collection anymore
    logger.info("Dropping enriched_trips to free MongoDB storage...")
    db[ENRICHED_COLLECTION].drop()
    logger.info("enriched_trips dropped. Aggregates preserved.")
    logger.info("All aggregations complete!")


if __name__ == "__main__":
    main()
