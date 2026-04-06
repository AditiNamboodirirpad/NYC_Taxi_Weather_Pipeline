"""
Phase 3 - Spark ML Modeling
NYC Taxi & Weather Pipeline

Train Linear Regression (baseline) and Random Forest models to predict
tip_amount, then compare their performance.

Steps:
  1. Load taxi_trips, weather_daily, tip_by_weather, hourly_trip_stats
     from MongoDB Atlas into Spark DataFrames via the Spark Connector
  2. Join taxi_trips with weather_daily on pickup_date
  3. Engineer features from tip_by_weather and hourly_trip_stats aggregates
  4. Train Linear Regression and Random Forest regressors
  5. Evaluate both with RMSE, MAE, R² and compare

Usage:
    python scripts/run_model.py
"""

import sys
import os
import time

# go up one level from scripts/ to reach the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType
# VectorAssembler combines multiple columns into one "features" vector for ML
from pyspark.ml.feature import VectorAssembler, StringIndexer
# the two models we're comparing
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
# evaluator computes RMSE, MAE, R² from predictions vs actual values
from pyspark.ml.evaluation import RegressionEvaluator
# Pipeline chains multiple steps (assembler + model) so they run together
from pyspark.ml import Pipeline

from config.settings import (
    MONGO_URI,
    MONGO_DB_NAME,
    TAXI_COLLECTION,
    WEATHER_COLLECTION,
    TIP_WEATHER_AGG_COLLECTION,
    HOURLY_STATS_COLLECTION,
)

# the MongoDB Spark connector JAR — lets Spark read directly from Atlas
CONNECTOR = "org.mongodb.spark:mongo-spark-connector_2.12:10.3.0"


def create_spark_session():
    """Create a SparkSession configured with the MongoDB Spark Connector."""
    print("Creating SparkSession ...")
    spark = (
        SparkSession.builder
        .appName("NYC-Taxi-Tip-Prediction")
        # download the MongoDB connector JAR automatically on first run
        .config("spark.jars.packages", CONNECTOR)
        # tell Spark how to connect to our MongoDB Atlas cluster
        .config("spark.mongodb.read.connection.uri", MONGO_URI)
        # give Spark 4GB on the driver (our local machine)
        .config("spark.driver.memory", "4g")
        # 8 shuffle partitions is appropriate for a small dataset like ours
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    # suppress noisy Spark INFO logs so our output is readable
    spark.sparkContext.setLogLevel("WARN")
    print("SparkSession ready.\n")
    return spark


def load_collection(spark, collection_name: str):
    """Read a MongoDB collection into a Spark DataFrame via the Spark Connector."""
    print(f"Loading {collection_name} ...")
    t0 = time.time()
    df = (
        spark.read
        .format("mongodb")
        .option("database", MONGO_DB_NAME)
        .option("collection", collection_name)
        .load()
    )
    # Spark is lazy — df.count() forces it to actually fetch the data now
    count = df.count()
    elapsed = time.time() - t0
    print(f"  {collection_name}: {count:,} rows ({elapsed:.1f}s)")
    return df


def main():
    # make sure MONGO_URI is set before we even start Spark
    if not MONGO_URI:
        print("ERROR: MONGO_URI is not set. Fill in your .env file.")
        sys.exit(1)

    spark = create_spark_session()

    # step 1: load all 4 collections from MongoDB into Spark DataFrames
    print("STEP 1: Loading MongoDB collections into Spark DataFrames")

    taxi_df = load_collection(spark, TAXI_COLLECTION)
    weather_df = load_collection(spark, WEATHER_COLLECTION)
    # these aggregated collections will be used as extra features for the ML model
    tip_weather_df = load_collection(spark, TIP_WEATHER_AGG_COLLECTION)
    hourly_stats_df = load_collection(spark, HOURLY_STATS_COLLECTION)

    # step 2: join taxi trips with weather data on the date field
    # how="inner" means only keep trips that have a matching weather record
    print("STEP 2: Joining taxi_trips with weather_daily")

    joined_df = taxi_df.join(
        weather_df,
        taxi_df["pickup_date"] == weather_df["DATE"],
        "inner",
    ).select(
        # pick the columns we need from each side of the join
        taxi_df["pickup_date"],
        taxi_df["pickup_hour"],
        taxi_df["passenger_count"],
        taxi_df["trip_distance"],
        taxi_df["fare_amount"],
        taxi_df["tip_amount"],
        taxi_df["total_amount"],
        taxi_df["payment_type"],
        taxi_df["pulocationid"],
        taxi_df["dolocationid"],
        weather_df["PRCP"],
        weather_df["SNOW"],
        weather_df["SNWD"],
        weather_df["TMAX"],
        weather_df["TMIN"],
        weather_df["weather_condition"],
    )

    joined_count = joined_df.count()
    print(f"  Joined: {joined_count:,} rows")

    # step 3: add extra features from the aggregated collections
    # this gives the model contextual info like "avg tip on rainy days" per trip
    print("STEP 3: Feature engineering from aggregated collections")

    # 3a: merge tip_by_weather stats onto each trip based on weather condition
    # these become extra input features like "avg_tip_pct for this weather type"
    tip_weather_features = tip_weather_df.select(
        F.col("weather_condition").alias("tw_weather_condition"),
        F.col("avg_tip_percentage").alias("tw_avg_tip_pct"),
        F.col("avg_fare_amount").alias("tw_avg_fare"),
        F.col("avg_trip_distance").alias("tw_avg_distance"),
        F.col("total_trips").alias("tw_total_trips"),
    )
    joined_df = joined_df.join(
        tip_weather_features,
        joined_df["weather_condition"] == tip_weather_features["tw_weather_condition"],
        "left",  # left join keeps all trips even if no match in tip_weather
    ).drop("tw_weather_condition")

    # 3b: merge hourly stats onto each trip based on hour + weather condition
    # gives the model info like "avg tip at 9am on rainy days" for each trip
    hourly_features = hourly_stats_df.select(
        F.col("pickup_hour").alias("hs_pickup_hour"),
        F.col("weather_condition").alias("hs_weather_condition"),
        F.col("avg_fare").alias("hs_avg_fare"),
        F.col("avg_tip").alias("hs_avg_tip"),
        F.col("avg_distance").alias("hs_avg_distance"),
        F.col("trip_count").alias("hs_trip_count"),
    )
    joined_df = joined_df.join(
        hourly_features,
        (joined_df["pickup_hour"] == hourly_features["hs_pickup_hour"])
        & (joined_df["weather_condition"] == hourly_features["hs_weather_condition"]),
        "left",
    ).drop("hs_pickup_hour", "hs_weather_condition")

    print("  Aggregate features merged.")

    # step 4: prepare features for ML
    print("STEP 4: Preparing features")

    # after multiple joins, some column names may be duplicated — rename them to avoid errors
    orig_cols = joined_df.columns
    new_names = []
    seen = {}
    for c in orig_cols:
        if c in seen:
            seen[c] += 1
            new_names.append(f"{c}_dup{seen[c]}")
        else:
            seen[c] = 0
            new_names.append(c)
    joined_df = joined_df.toDF(*new_names)

    # these columns are either the target (tip_amount), identifiers, or dates
    # we exclude them from the features so the model can't "cheat"
    drop_cols = {
        "_id",
        "tip_amount",       # this is what we're predicting — can't use it as input
        "total_amount",     # total includes tip, so this would leak the answer
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "pickup_date",
        "DATE",
        "weather_condition",
    }
    # also drop any duplicate columns created by the joins
    drop_cols.update(c for c in joined_df.columns if "_dup" in c)

    # ML models can't handle string columns directly — convert weather_condition to a number
    # StringIndexer assigns an integer index to each unique string value
    if "weather_condition" in joined_df.columns:
        indexer = StringIndexer(
            inputCol="weather_condition",
            outputCol="weather_condition_idx",
            handleInvalid="keep",  # keep rows even if they have unseen values
        )
        joined_df = indexer.fit(joined_df).transform(joined_df)

    # collect only numeric columns as features (ML models need numbers not strings)
    feature_cols = []
    for col_name, dtype in joined_df.dtypes:
        if col_name in drop_cols:
            continue
        if dtype in ("double", "float", "int", "bigint", "long"):
            # cast everything to DoubleType for consistency
            joined_df = joined_df.withColumn(col_name, F.col(col_name).cast(DoubleType()))
            feature_cols.append(col_name)

    # build final DataFrame with only features + target column, drop any rows with nulls
    model_df = joined_df.select(feature_cols + ["tip_amount"]).dropna()

    print(f"  Features ({len(feature_cols)}):")
    for fc in sorted(feature_cols):
        print(f"    - {fc}")
    print(f"\n  Modelling rows: {model_df.count():,}")

    # split 80% for training, 20% for testing
    # seed=42 makes the split reproducible — same split every run
    train_df, test_df = model_df.randomSplit([0.8, 0.2], seed=42)
    # cache keeps the DataFrames in memory so Spark doesn't recompute them each time
    train_df.cache()
    test_df.cache()
    print(f"  Train: {train_df.count():,}  |  Test: {test_df.count():,}\n")

    # VectorAssembler combines all feature columns into a single "features" vector column
    # this is required by Spark ML — models expect one vector input, not many columns
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

    # set up 3 evaluators — each computes a different error metric on the test set
    evaluators = {
        "RMSE": RegressionEvaluator(labelCol="tip_amount", predictionCol="prediction", metricName="rmse"),
        "MAE":  RegressionEvaluator(labelCol="tip_amount", predictionCol="prediction", metricName="mae"),
        "R2":   RegressionEvaluator(labelCol="tip_amount", predictionCol="prediction", metricName="r2"),
    }

    results = {}

    # step 5a: train linear regression — simple baseline model
    # regParam=0.1 adds regularization to prevent overfitting
    # elasticNetParam=0.0 means pure L2 regularization (Ridge)
    print("STEP 5a: Training Linear Regression (baseline)")

    lr = LinearRegression(
        featuresCol="features",
        labelCol="tip_amount",
        maxIter=100,
        regParam=0.1,
        elasticNetParam=0.0,
    )
    # Pipeline chains the assembler and model together so they run as one unit
    lr_pipeline = Pipeline(stages=[assembler, lr])
    lr_model = lr_pipeline.fit(train_df)
    # transform applies the model to the test set and adds a "prediction" column
    lr_predictions = lr_model.transform(test_df)

    # compute all 3 metrics for linear regression
    lr_metrics = {name: ev.evaluate(lr_predictions) for name, ev in evaluators.items()}
    results["Linear Regression"] = lr_metrics

    print("\n  Linear Regression - Test Set Performance")
    for name, value in lr_metrics.items():
        print(f"  {name:>5s}: {value:.4f}")
    # numNonzeros tells us how many features actually contribute to predictions
    print(f"\n  Coefficients (non-zero): {lr_model.stages[-1].coefficients.numNonzeros()}")
    print(f"  Intercept:               {lr_model.stages[-1].intercept:.4f}")

    # step 5b: train random forest — usually more accurate than linear regression
    # numTrees=100 means we build 100 decision trees and average their predictions
    # maxDepth=8 limits how deep each tree can grow to prevent overfitting
    print("STEP 5b: Training Random Forest (100 trees, maxDepth=8)")

    rf = RandomForestRegressor(
        featuresCol="features",
        labelCol="tip_amount",
        numTrees=100,
        maxDepth=8,
        seed=42,
    )
    rf_pipeline = Pipeline(stages=[assembler, rf])
    rf_model = rf_pipeline.fit(train_df)
    rf_predictions = rf_model.transform(test_df)

    rf_metrics = {name: ev.evaluate(rf_predictions) for name, ev in evaluators.items()}
    results["Random Forest"] = rf_metrics

    print("\n  Random Forest - Test Set Performance")
    for name, value in rf_metrics.items():
        print(f"  {name:>5s}: {value:.4f}")

    # feature importances show which inputs the random forest relied on most
    rf_fitted = rf_model.stages[-1]
    importances = list(zip(feature_cols, rf_fitted.featureImportances.toArray()))
    # sort from most to least important
    importances.sort(key=lambda x: x[1], reverse=True)

    print("\n  Top 10 Feature Importances:")
    for feat, imp in importances[:10]:
        print(f"    {feat:30s}  {imp:.4f}")

    # final comparison: which model won on each metric?
    print("\n" + "=" * 60)
    print("  MODEL COMPARISON")
    print("=" * 60)
    header = f"  {'Metric':<8s}  {'Linear Regression':>20s}  {'Random Forest':>16s}  {'Winner':>18s}"
    print(header)
    print(f"  {'-'*8}  {'-'*20}  {'-'*16}  {'-'*18}")

    for metric in ["RMSE", "MAE", "R2"]:
        lr_val = results["Linear Regression"][metric]
        rf_val = results["Random Forest"][metric]
        # for R2, higher is better — for RMSE and MAE, lower is better
        if metric == "R2":
            winner = "Random Forest" if rf_val > lr_val else "Linear Regression"
        else:
            winner = "Random Forest" if rf_val < lr_val else "Linear Regression"
        label = "R^2" if metric == "R2" else metric
        print(f"  {label:<8s}  {lr_val:>20.4f}  {rf_val:>16.4f}  {winner:>18s}")

    # show a sample of actual vs predicted tip amounts from the random forest
    print("\nSample predictions (Random Forest) vs actuals:")
    rf_predictions.select("tip_amount", "prediction").show(10, truncate=False)

    # always stop the Spark session when done to release memory
    spark.stop()
    print("Done - Spark session stopped.")


if __name__ == "__main__":
    main()
