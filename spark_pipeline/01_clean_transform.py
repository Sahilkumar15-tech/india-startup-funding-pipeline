import glob
import os
import shutil
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


RAW_HDFS_PATH = "hdfs://localhost:9000/startup/raw/india_startup_funding_sample.csv"
CITY_REF_PATH = "file:///mnt/d/Startup-growth/data/ref/city_state.csv"
CLEAN_HDFS_PARQUET = "hdfs://localhost:9000/startup/clean"
LOCAL_CSV_TMP_DIR = "/mnt/d/Startup-growth/data/processed/_tmp_startups_clean"
LOCAL_CSV_OUT = "/mnt/d/Startup-growth/data/processed/startups_clean.csv"
CLEANING_LOG_PATH = "/mnt/d/Startup-growth/docs/cleaning_log.txt"


def main():
    spark = (
        SparkSession.builder.appName("01_clean_transform")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    log_lines = []

    def log(msg: str):
        print(msg)
        log_lines.append(msg)

    # 1. Read raw CSV from HDFS
    df = spark.read.csv(
        RAW_HDFS_PATH,
        header=True,
        inferSchema=True,
        multiLine=True,
        escape='"',
    )
    raw_count = df.count()
    log(f"=== Cleaning & Transform Log ===")
    log(f"Step 1 - Raw rows read from HDFS: {raw_count}")
    log(f"Step 1 - Distinct round_id count: {df.select('round_id').distinct().count()}")
    log(f"Step 1 - Non-null amount_usd count: {df.filter(F.col('amount_usd').isNotNull()).count()}")
    log(f"Step 1 - Null amount_usd count: {df.filter(F.col('amount_usd').isNull()).count()}")

    # 2. Trim and normalize text columns
    # Keep sector casing intact ("sector kept as is"); normalize city, lead_investor, country with initcap(trim(...))
    df = (
        df.withColumn("round_id", F.trim(F.col("round_id")))
        .withColumn("company_name", F.trim(F.col("company_name")))
        .withColumn("country", F.initcap(F.trim(F.col("country"))))
        .withColumn("city_raw", F.col("city"))
        .withColumn("city", F.initcap(F.trim(F.col("city"))))
        .withColumn("sector", F.when(F.trim(F.col("sector")) == "", F.lit(None)).otherwise(F.trim(F.col("sector"))))
        .withColumn("stage", F.trim(F.col("stage")))
        .withColumn("amount_status", F.trim(F.col("amount_status")))
        .withColumn(
            "lead_investor",
            F.when(F.trim(F.col("lead_investor")) == "", F.lit(None)).otherwise(
                F.initcap(F.trim(F.col("lead_investor")))
            ),
        )
    )
    log(f"Step 2 - After text trim/initcap normalization: {df.count()} rows")

    # 3. Clean city using Spark string functions + explicit alias fixes, then join data/ref/city_state.csv
    # For multi-city entries like "Bengaluru/Mumbai" or "New Delhi And New York", take the primary (first) city.
    city_primary = F.trim(F.split(F.col("city"), r"/|\s+And\s+").getItem(0))
    city_cleaned = F.when(F.col("city").isNull() | (F.col("city") == ""), F.lit("Unknown")).otherwise(city_primary)

    # Normalize hyphens/whitespace and known spelling variants/typos via a single map lookup
    # (avoids exponential Catalyst expression nesting from chained F.when on the same column).
    city_cleaned = F.regexp_replace(city_cleaned, r"\s+", " ")
    city_aliases = {
        "Bangalore": "Bengaluru",
        "Bengluru": "Bengaluru",
        "Bangluru": "Bengaluru",
        "Bangalore Rural": "Bengaluru",
        "Gurgaon": "Gurugram",
        "Guarguron": "Gurugram",
        "Guargaon": "Gurugram",
        "Guragram": "Gurugram",
        "Gurggram": "Gurugram",
        "Guruguram": "Gurugram",
        "Delhi": "New Delhi",
        "Delhi-ncr": "New Delhi",
        "Delhi-ncr Region": "New Delhi",
        "New-delhi": "New Delhi",
        "Dwarka": "New Delhi",
        "Bhubaneshwar": "Bhubaneswar",
        "Mangalore": "Mangaluru",
        "Mysore": "Mysuru",
        "Trichy": "Tiruchirappalli",
        "Sahibzada Ajit Singh Nagar": "Mohali",
        "Gachibowli": "Hyderabad",
        "Dona Paula": "Panaji",
    }
    map_pairs = []
    for bad, good in city_aliases.items():
        map_pairs.extend([F.lit(bad), F.lit(good)])
    alias_map = F.create_map(*map_pairs)

    df = df.withColumn("city_base", city_cleaned)
    df = df.withColumn("city", F.coalesce(alias_map[F.col("city_base")], F.col("city_base"))).drop("city_base")

    city_ref = spark.read.csv(CITY_REF_PATH, header=True, inferSchema=True).select(
        F.trim(F.col("city")).alias("ref_city"),
        F.trim(F.col("state")).alias("state"),
        F.trim(F.col("zone")).alias("zone"),
    )
    df = df.join(city_ref, df["city"] == city_ref["ref_city"], how="left").drop("ref_city")

    unmatched_cities = df.filter(F.col("state").isNull()).select("city").distinct().collect()
    unmatched_list = [r["city"] for r in unmatched_cities]
    log(f"Step 3 - Distinct cleaned cities: {df.select('city').distinct().count()}")
    log(f"Step 3 - Unmatched cities after lookup join: {len(unmatched_list)} {unmatched_list}")

    # Fill any unforeseen unmatched city state/zone defensively with Unknown
    df = df.withColumn("state", F.coalesce(F.col("state"), F.lit("Unknown"))).withColumn(
        "zone", F.coalesce(F.col("zone"), F.lit("Unknown"))
    )

    # 4. Derive date features, company_age (null out <0 or >60), amount flags, log_amount
    # Rule: company_age = year - founded_year; values < 0 or > 60 are treated as data errors and nulled out.
    raw_age = F.col("year") - F.col("founded_year")
    invalid_age_cnt = df.filter((raw_age < 0) | (raw_age > 60)).count()
    df = (
        df.withColumn("month", F.month(F.col("announced_date")))
        .withColumn("quarter", F.quarter(F.col("announced_date")))
        .withColumn(
            "company_age",
            F.when((raw_age >= 0) & (raw_age <= 60), raw_age).otherwise(F.lit(None).cast("int")),
        )
        .withColumn("has_amount", F.col("amount_usd").isNotNull())
        .withColumn(
            "log_amount",
            F.when(F.col("amount_usd").isNotNull(), F.log1p(F.col("amount_usd"))).otherwise(
                F.lit(None).cast("double")
            ),
        )
    )
    log(
        f"Step 4 - Derived month, quarter, has_amount, log_amount, company_age "
        f"(invalid age <0 or >60 nulled out: {invalid_age_cnt})"
    )

    # 5. lead_investor_group: top 30 non-null lead investors by round count, else "Other"
    top30_rows = (
        df.filter(F.col("lead_investor").isNotNull())
        .groupBy("lead_investor")
        .count()
        .orderBy(F.desc("count"), F.asc("lead_investor"))
        .limit(30)
        .collect()
    )
    top30_investors = [r["lead_investor"] for r in top30_rows]
    df = df.withColumn(
        "lead_investor_group",
        F.when(F.col("lead_investor").isin(top30_investors), F.col("lead_investor")).otherwise(F.lit("Other")),
    )
    log(f"Step 5 - Top 30 lead investors identified; remaining/missing grouped as 'Other'")

    # 6. stage_group mapping
    early_stages = ["Pre-seed", "Seed", "Angel", "Pre-Series A", "Grant", "Crowdfunding"]
    growth_stages = ["Series A", "Series B", "Series C", "Bridge", "Pre-Series B", "Pre-Series C", "Pre-Series D"]
    late_stages = ["Series D", "Series E", "Series F", "Series G", "Series H", "Growth / PE", "Strategic"]
    debt_stages = ["Debt", "Venture debt", "Convertible note"]

    df = df.withColumn(
        "stage_group",
        F.when(F.col("stage").isin(early_stages), F.lit("Early"))
        .when(F.col("stage").isin(growth_stages), F.lit("Growth"))
        .when(F.col("stage").isin(late_stages), F.lit("Late"))
        .when(F.col("stage").isin(debt_stages), F.lit("Debt"))
        .when(F.col("stage") == "Undisclosed", F.lit("Unknown"))
        .otherwise(F.lit("Unknown")),
    )
    stage_dist = df.groupBy("stage_group").count().orderBy(F.desc("count")).collect()
    log("Step 6 - stage_group counts: " + ", ".join(f"{r['stage_group']}={r['count']}" for r in stage_dist))

    # 7. Drop noisy/free-text/URL columns (keep news_mentions because Step 6 ML uses it)
    cols_to_drop = [
        "city_raw",
        "news_source",
        "news_url",
        "news_excerpt",
        "fliar_profile_url",
        "company_domain",
    ]
    df_clean = df.drop(*cols_to_drop)
    final_count = df_clean.count()
    log(f"Step 7 - Dropped {cols_to_drop} (kept news_mentions for ML). Final row count: {final_count}")

    # 8a. Write partitioned Parquet to HDFS
    df_clean.write.mode("overwrite").partitionBy("year").parquet(CLEAN_HDFS_PARQUET)
    log(f"Step 8a - Wrote partitioned Parquet to {CLEAN_HDFS_PARQUET} (partitionBy year)")

    # 8b. Write single CSV locally without toPandas
    if os.path.exists(LOCAL_CSV_TMP_DIR):
        shutil.rmtree(LOCAL_CSV_TMP_DIR)
    os.makedirs(os.path.dirname(LOCAL_CSV_OUT), exist_ok=True)

    df_clean.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"file://{LOCAL_CSV_TMP_DIR}")
    part_files = glob.glob(os.path.join(LOCAL_CSV_TMP_DIR, "part-*.csv"))
    if not part_files:
        raise RuntimeError(f"No part CSV found in {LOCAL_CSV_TMP_DIR}")
    shutil.move(part_files[0], LOCAL_CSV_OUT)
    shutil.rmtree(LOCAL_CSV_TMP_DIR)
    log(f"Step 8b - Wrote single clean CSV to {LOCAL_CSV_OUT}")

    os.makedirs(os.path.dirname(CLEANING_LOG_PATH), exist_ok=True)
    with open(CLEANING_LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    print(f"Saved log to {CLEANING_LOG_PATH}")

    spark.stop()


if __name__ == "__main__":
    main()
