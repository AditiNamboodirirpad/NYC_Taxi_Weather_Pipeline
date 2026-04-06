"""
Download NYC Yellow Taxi trip data from the TLC bulk Parquet files.

Downloads monthly Parquet files from the TLC CDN, then samples a
representative subset for MongoDB loading (to fit the free tier).
Full Parquet files are preserved for GCS upload and Spark processing.
"""

import logging
import os
from typing import Optional

import pandas as pd
import requests

# go up two levels from utils/ to reach the project root where config lives
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import TLC_BASE_URL, TAXI_YEAR, MONGO_SAMPLE_SIZE

logger = logging.getLogger(__name__)

# we only keep the columns we actually need — dropping the rest saves memory
KEEP_COLUMNS = [
    "tpep_pickup_datetime", "tpep_dropoff_datetime",
    "passenger_count", "trip_distance",
    "PULocationID", "DOLocationID",
    "payment_type", "fare_amount", "tip_amount", "total_amount",
]

# the raw TLC data uses PascalCase but we want everything lowercase in MongoDB
RENAME_MAP = {
    "PULocationID": "pulocationid",
    "DOLocationID": "dolocationid",
}


def download_taxi_parquets(
    year: int = None,
    data_dir: str = None,
) -> list[str]:
    # use the year from settings.py if none is passed in
    year = year or TAXI_YEAR

    # default save location is a data/ folder in the project root
    if data_dir is None:
        data_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data")

    # create the data/ folder if it doesn't already exist
    os.makedirs(data_dir, exist_ok=True)

    paths = []

    # loop through all 12 months and download one file per month
    for month in range(1, 13):
        # build the filename e.g. yellow_tripdata_2023-01.parquet
        # :02d means pad with a zero so January becomes 01 not 1
        filename = f"yellow_tripdata_{year}-{month:02d}.parquet"
        url = f"{TLC_BASE_URL}{filename}"
        local_path = os.path.join(data_dir, filename)

        # if the file is already downloaded, skip it to save time
        if os.path.exists(local_path):
            size_mb = os.path.getsize(local_path) / (1024 * 1024)
            logger.info("  %s already exists (%.1f MB), skipping.", filename, size_mb)
            paths.append(local_path)
            continue

        logger.info("  Downloading %s ...", filename)

        # stream=True means we download the file in chunks instead of all at once
        # this prevents memory issues for large files
        resp = requests.get(url, stream=True, timeout=120)
        resp.raise_for_status()

        # write the file chunk by chunk (8192 bytes at a time) to disk
        with open(local_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)

        size_mb = os.path.getsize(local_path) / (1024 * 1024)
        logger.info("    Saved %s (%.1f MB)", filename, size_mb)
        paths.append(local_path)

    logger.info("Downloaded %d Parquet files to %s", len(paths), data_dir)
    return paths


def sample_for_mongodb(
    parquet_paths: list[str],
    target_rows: Optional[int] = None,
) -> pd.DataFrame:
    # use the sample size from settings.py if none is passed in (default 700,000)
    target_rows = target_rows or MONGO_SAMPLE_SIZE

    # figure out how many rows to take from each monthly file
    # e.g. 700,000 total / 12 months = ~58,333 rows per month
    per_month = target_rows // len(parquet_paths)

    logger.info(
        "Sampling %d records/month from %d files (target: %d total)",
        per_month, len(parquet_paths), target_rows,
    )

    frames = []
    for path in parquet_paths:
        filename = os.path.basename(path)

        # only read the columns we need instead of loading the whole file
        df = pd.read_parquet(path, columns=KEEP_COLUMNS)
        total = len(df)

        # if the file has fewer rows than our target, just take all of them
        if total <= per_month:
            sample = df
        else:
            # random_state=42 makes the sample reproducible (same rows every run)
            sample = df.sample(n=per_month, random_state=42)

        logger.info("  %s: %d total rows, sampled %d", filename, total, len(sample))
        frames.append(sample)

    # stack all 12 monthly samples into one big DataFrame
    # ignore_index=True resets the row numbers so they don't overlap
    combined = pd.concat(frames, ignore_index=True)

    # clean up column names, types, and add date/hour columns
    combined = _clean_taxi_df(combined)

    logger.info("Combined sample: %d rows, %d columns", len(combined), len(combined.columns))
    return combined


def _clean_taxi_df(df: pd.DataFrame) -> pd.DataFrame:
    # rename columns to lowercase to match our MongoDB convention
    df = df.rename(columns=RENAME_MAP)

    # convert pickup and dropoff columns to proper datetime objects
    # errors="coerce" turns any bad/unparseable values into NaT instead of crashing
    datetime_cols = ["tpep_pickup_datetime", "tpep_dropoff_datetime"]
    for col in datetime_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # make sure all numeric columns are actually stored as numbers, not strings
    numeric_cols = [
        "passenger_count", "trip_distance",
        "fare_amount", "tip_amount", "total_amount",
        "payment_type", "pulocationid", "dolocationid",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # add pickup_date and pickup_hour as separate columns
    # these are used later to join taxi trips with daily weather data
    if "tpep_pickup_datetime" in df.columns:
        # e.g. "2023-03-15" — matches the DATE format in the weather collection
        df["pickup_date"] = df["tpep_pickup_datetime"].dt.strftime("%Y-%m-%d")
        # e.g. 9 for 9am — used in the hourly stats aggregation
        df["pickup_hour"] = df["tpep_pickup_datetime"].dt.hour

    return df


# this block only runs if you execute this file directly (not when imported)
# useful for quickly testing the downloader without running the full pipeline
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    paths = download_taxi_parquets(2023)
    df = sample_for_mongodb(paths, target_rows=10000)
    print(f"\nShape: {df.shape}")
    print(f"Unique dates: {df['pickup_date'].nunique()}")
    print(f"Hour range: {df['pickup_hour'].min()} - {df['pickup_hour'].max()}")
    print(f"Columns: {list(df.columns)}")
    print(df.head())
