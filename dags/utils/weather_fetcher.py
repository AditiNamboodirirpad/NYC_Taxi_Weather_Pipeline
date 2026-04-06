"""
Fetch daily weather observations from the NOAA Climate Data Online (CDO) API.

Uses the NOAA CDO Web Services v2 API to pull daily weather data for
Central Park station (USW00094728).
"""

import logging
import time
from typing import Optional

import pandas as pd
import requests

# go up two levels from utils/ to reach the project root where config lives
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import (
    NOAA_API_TOKEN,
    NOAA_BASE_URL,
    NOAA_DATASET_ID,
    NOAA_STATION_ID,
    WEATHER_DATATYPES,
)

logger = logging.getLogger(__name__)


def fetch_weather_data(
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    logger.info("Fetching weather data from %s to %s", start_date, end_date)

    # the NOAA API requires our token in the request header, not as a query param
    headers = {"token": NOAA_API_TOKEN}
    all_results = []

    # NOAA uses 1-based offset (starts at 1, not 0 like most APIs)
    offset = 1

    # keep looping until we've fetched all pages of results
    while True:
        # build the query parameters for this request
        params = {
            "datasetid": NOAA_DATASET_ID,
            "stationid": NOAA_STATION_ID,
            "startdate": start_date,
            "enddate": end_date,
            # join the list into a comma-separated string e.g. "PRCP,SNOW,TMAX"
            "datatypeid": ",".join(WEATHER_DATATYPES),
            "units": "standard",
            # 1000 is the max records NOAA will return in a single request
            "limit": 1000,
            "offset": offset,
        }

        logger.info("  NOAA request offset=%d", offset)
        resp = requests.get(
            f"{NOAA_BASE_URL}/data",
            headers=headers,
            params=params,
            timeout=30,
        )
        # raise an error if the request failed (e.g. 401 bad token, 404 not found)
        resp.raise_for_status()
        data = resp.json()

        # if there are no results, we've reached the end — stop looping
        results = data.get("results", [])
        if not results:
            break

        all_results.extend(results)

        # check the total count from metadata so we know when to stop
        metadata = data.get("metadata", {}).get("resultset", {})
        total_count = metadata.get("count", 0)

        # move the offset forward by however many records we just got
        offset += len(results)
        if offset > total_count:
            break

        # sleep 0.25 seconds between requests to stay under NOAA's rate limit (5 req/sec)
        time.sleep(0.25)

    logger.info("Fetched %d raw weather observations.", len(all_results))

    # return an empty DataFrame with the right columns if no data came back
    if not all_results:
        return pd.DataFrame(columns=["DATE", "PRCP", "SNOW", "SNWD", "TMAX", "TMIN"])

    # convert the list of dicts into a DataFrame then reshape it
    df = pd.DataFrame(all_results)
    df = _pivot_weather(df)
    return df


def _pivot_weather(df: pd.DataFrame) -> pd.DataFrame:
    # the NOAA API returns data in "long" format — one row per measurement per day
    # we want "wide" format — one row per day with each measurement as its own column
    # e.g. date=2023-01-01, datatype=TMAX, value=45 becomes a TMAX column

    # convert the date to a clean string format like "2023-01-01"
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    # pivot_table rotates the datatype column into separate columns
    # aggfunc="first" handles any duplicate entries by just taking the first value
    pivot = df.pivot_table(
        index="date",
        columns="datatype",
        values="value",
        aggfunc="first",
    ).reset_index()

    # remove the column index name that pivot_table adds automatically
    pivot.columns.name = None

    # rename "date" to "DATE" to match the format used in MongoDB
    pivot = pivot.rename(columns={"date": "DATE"})

    # make sure all expected weather columns exist even if NOAA had no data for them
    for col in WEATHER_DATATYPES:
        if col not in pivot.columns:
            pivot[col] = None

    return pivot


def add_weather_category(df: pd.DataFrame) -> pd.DataFrame:
    # this inner function figures out the weather label for a single row
    def _categorize(row):
        # use 0 as default in case the value is missing (None or NaN)
        snow = row.get("SNOW", 0) or 0
        prcp = row.get("PRCP", 0) or 0
        tmax = row.get("TMAX", None)

        # check conditions in order of priority — snow beats rain, rain beats heat, etc.
        if snow > 0:
            return "Snow"
        if prcp > 0.5:
            return "Heavy Rain"
        if prcp > 0:
            return "Light Rain"
        # TMAX is in Fahrenheit — 90°F is very hot, 32°F is freezing
        if tmax is not None and tmax >= 90:
            return "Extreme Heat"
        if tmax is not None and tmax <= 32:
            return "Freezing"
        return "Clear/Normal"

    # apply the function to every row and store the result in a new column
    # axis=1 means apply row by row (axis=0 would be column by column)
    df["weather_condition"] = df.apply(_categorize, axis=1)
    return df


# this block only runs if you execute this file directly, useful for quick testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = fetch_weather_data("2024-01-01", "2024-01-31")
    df = add_weather_category(df)
    print(df.head(10))
    print(f"Shape: {df.shape}")
