"""
Google Cloud Storage helper functions.

Upload DataFrames as CSV/JSON to GCS and download them back.
"""

import io
import logging

import pandas as pd
from google.cloud import storage

# we need to go up two levels to reach the config folder from utils/
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import GCS_BUCKET_NAME, GCP_PROJECT_ID

logger = logging.getLogger(__name__)


# this creates a GCS client using the service account key we set in .env
def get_gcs_client() -> storage.Client:
    return storage.Client(project=GCP_PROJECT_ID)


# takes a pandas dataframe and uploads it to GCS as either a CSV or JSON file
def upload_df_to_gcs(
    df: pd.DataFrame,
    destination_blob: str,
    file_format: str = "csv",
) -> str:
    # connect to GCS and get a reference to our bucket
    client = get_gcs_client()
    bucket = client.bucket(GCS_BUCKET_NAME)
    blob = bucket.blob(destination_blob)

    # convert the dataframe to either CSV or JSON string depending on format
    if file_format == "csv":
        content = df.to_csv(index=False)
        content_type = "text/csv"
    else:
        # orient="records" means each row becomes one JSON object
        # lines=True means one JSON object per line (easier to read later)
        content = df.to_json(orient="records", lines=True, date_format="iso")
        content_type = "application/json"

    # upload the string content directly to GCS (no need to save locally first)
    blob.upload_from_string(content, content_type=content_type)

    # build the full GCS path so we can return it and log it
    gcs_uri = f"gs://{GCS_BUCKET_NAME}/{destination_blob}"
    logger.info("Uploaded %d rows to %s", len(df), gcs_uri)
    return gcs_uri


# downloads a file from GCS and converts it back into a pandas DataFrame
def download_df_from_gcs(
    source_blob: str,
    file_format: str = "csv",
) -> pd.DataFrame:
    # connect and grab the file content as a string
    client = get_gcs_client()
    bucket = client.bucket(GCS_BUCKET_NAME)
    blob = bucket.blob(source_blob)

    content = blob.download_as_text()

    # wrap the string in StringIO so pandas can read it like a file
    if file_format == "csv":
        df = pd.read_csv(io.StringIO(content))
    else:
        df = pd.read_json(io.StringIO(content), lines=True)

    logger.info("Downloaded %d rows from gs://%s/%s", len(df), GCS_BUCKET_NAME, source_blob)
    return df


# uploads a local file (like a Parquet file) straight to GCS without loading it into memory
def upload_file_to_gcs(
    local_path: str,
    destination_blob: str,
) -> str:
    client = get_gcs_client()
    bucket = client.bucket(GCS_BUCKET_NAME)
    blob = bucket.blob(destination_blob)

    # upload directly from the file path on disk
    blob.upload_from_filename(local_path)

    gcs_uri = f"gs://{GCS_BUCKET_NAME}/{destination_blob}"

    # calculate file size in MB just for logging purposes
    size_mb = os.path.getsize(local_path) / (1024 * 1024)
    logger.info("Uploaded %s (%.1f MB) to %s", local_path, size_mb, gcs_uri)
    return gcs_uri


# lists all files stored under a given folder/prefix inside the bucket
def list_blobs(prefix: str) -> list[str]:
    client = get_gcs_client()
    bucket = client.bucket(GCS_BUCKET_NAME)
    # returns just the file names, not the full blob objects
    return [b.name for b in bucket.list_blobs(prefix=prefix)]
