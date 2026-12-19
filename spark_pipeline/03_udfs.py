import glob
import os
import shutil
from pyspark.sql import SparkSession
from pyspark.sql.types import StringType


CLEAN_HDFS_PARQUET = "hdfs://localhost:9000/startup/clean"
RESULTS_DIR = "/mnt/d/Startup-growth/docs/results"

TIER1_CITIES = {
    "Bengaluru",
    "Mumbai",
    "New Delhi",
    "Gurugram",
    "Noida",
    "Hyderabad",
    "Pune",
    "Chennai",
    "Kolkata",
    "Ahmedabad",
}
INTL_CITIES = {
    "Singapore",
    "New York",
    "San Francisco",
    "Sunnyvale",
    "Bedford",
    "Columbia",
    "Barcelona",
    "Dubai",
}


def funding_tier_py(amount):
    """Map disclosed USD funding amount into 4 standard venture tiers."""
    if amount is None:
        return None
    if amount < 1_000_000:
        return "<1M"
    if amount < 10_000_000:
        return "1-10M"
    if amount < 100_000_000:
        return "10-100M"
    return ">=100M"


def city_tier_py(city):
    """Classify startup ecosystem cities into Tier-1, Tier-2/3, International, or Unknown."""
    if city is None or city == "Unknown":
        return "Unknown"
    if city in TIER1_CITIES:
        return "Tier-1"
    if city in INTL_CITIES:
        return "International"
    return "Tier-2/3"


def save_single_csv(df, out_name: str):
    tmp_dir = os.path.join(RESULTS_DIR, f"_tmp_{out_name}")
    out_path = os.path.join(RESULTS_DIR, out_name)
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"file://{tmp_dir}")
    part_files = glob.glob(os.path.join(tmp_dir, "part-*.csv"))
    if not part_files:
        raise RuntimeError(f"No part file generated in {tmp_dir}")
    shutil.move(part_files[0], out_path)
    shutil.rmtree(tmp_dir)
    print(f"Saved {out_path}")


def main():
    spark = (
        SparkSession.builder.appName("03_udfs")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = spark.read.parquet(CLEAN_HDFS_PARQUET)
    df.createOrReplaceTempView("clean_rounds")

    # Register Python UDFs for use in Spark SQL.
    # Note: In production, pure SQL CASE WHEN avoids Python-JVM serialization overhead,
    # whereas spark.udf.register is ideal for complex custom domain logic.
    spark.udf.register("funding_tier", funding_tier_py, StringType())
    spark.udf.register("city_tier", city_tier_py, StringType())

    q_tier = spark.sql(
        """
        SELECT
            funding_tier(amount_usd) AS funding_tier,
            COUNT(*) AS round_count,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_disclosed,
            SUM(CAST(amount_usd AS BIGINT)) AS total_funding_usd,
            ROUND(AVG(CAST(amount_usd AS DOUBLE)), 2) AS avg_funding_usd
        FROM clean_rounds
        WHERE amount_usd IS NOT NULL
        GROUP BY funding_tier(amount_usd)
        ORDER BY total_funding_usd DESC
        """
    )
    print("\n--- UDF Query 1: Funding Tier Breakdown (disclosed amounts only) ---")
    q_tier.show(truncate=False)
    save_single_csv(q_tier, "10_udf_funding_tier.csv")

    q_city_tier = spark.sql(
        """
        SELECT
            city_tier(city) AS city_tier,
            funding_tier(amount_usd) AS funding_tier,
            COUNT(*) AS round_count,
            SUM(CAST(amount_usd AS BIGINT)) AS total_funding_usd
        FROM clean_rounds
        WHERE amount_usd IS NOT NULL
        GROUP BY city_tier(city), funding_tier(amount_usd)
        ORDER BY city_tier, total_funding_usd DESC
        """
    )
    print("\n--- UDF Query 2: City Tier x Funding Tier Breakdown ---")
    q_city_tier.show(30, truncate=False)
    save_single_csv(q_city_tier, "11_udf_city_tier_x_funding.csv")

    spark.stop()


if __name__ == "__main__":
    main()
