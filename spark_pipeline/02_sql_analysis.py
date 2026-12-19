import glob
import os
import shutil
from pyspark.sql import SparkSession


CLEAN_HDFS_PARQUET = "hdfs://localhost:9000/startup/clean"
RESULTS_DIR = "/mnt/d/Startup-growth/docs/results"


def save_single_csv(df, out_name: str):
    """Write a small Spark DataFrame to a single named CSV in docs/results/ without toPandas."""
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
        SparkSession.builder.appName("02_sql_analysis")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.warehouse.dir", "file:///mnt/d/Startup-growth/spark-warehouse")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Read partitioned Parquet from HDFS and register temp view
    df = spark.read.parquet(CLEAN_HDFS_PARQUET)
    df.createOrReplaceTempView("clean_rounds")
    print(f"Loaded {df.count()} rows from {CLEAN_HDFS_PARQUET}")

    # DDL + DML demonstration: create partitioned Parquet table and insert from temp view
    spark.sql("CREATE DATABASE IF NOT EXISTS startup_db")
    spark.sql("USE startup_db")
    spark.sql("DROP TABLE IF EXISTS funding_rounds_part")
    spark.sql(
        """
        CREATE TABLE funding_rounds_part (
            round_id STRING,
            announced_date DATE,
            company_name STRING,
            country STRING,
            city STRING,
            state STRING,
            zone STRING,
            sector STRING,
            founded_year INT,
            stage STRING,
            stage_group STRING,
            amount_usd INT,
            log_amount DOUBLE,
            has_amount BOOLEAN,
            amount_status STRING,
            lead_investor STRING,
            lead_investor_group STRING,
            investor_count INT,
            news_mentions INT,
            company_age INT,
            month INT,
            quarter INT
        )
        USING PARQUET
        PARTITIONED BY (year INT)
        """
    )
    spark.sql("SET spark.sql.sources.partitionOverwriteMode=dynamic")
    spark.sql(
        """
        INSERT OVERWRITE TABLE funding_rounds_part PARTITION (year)
        SELECT
            round_id,
            announced_date,
            company_name,
            country,
            city,
            state,
            zone,
            sector,
            founded_year,
            stage,
            stage_group,
            amount_usd,
            log_amount,
            has_amount,
            amount_status,
            lead_investor,
            lead_investor_group,
            investor_count,
            news_mentions,
            company_age,
            month,
            quarter,
            year
        FROM clean_rounds
        """
    )
    print("DDL/DML verified: SHOW PARTITIONS funding_rounds_part:")
    spark.sql("SHOW PARTITIONS funding_rounds_part").show(20, truncate=False)

    # Note: All dollar ($) aggregates strictly filter WHERE amount_usd IS NOT NULL (no 0-imputation).

    # Query 1: Funding by city (top 20 by total funding; disclosed rows used for $ aggregates)
    q1 = spark.sql(
        """
        SELECT
            city,
            state,
            zone,
            COUNT(*) AS total_rounds,
            SUM(CASE WHEN amount_usd IS NOT NULL THEN 1 ELSE 0 END) AS disclosed_rounds,
            SUM(CASE WHEN amount_usd IS NOT NULL THEN CAST(amount_usd AS BIGINT) END) AS total_funding_usd,
            ROUND(AVG(CASE WHEN amount_usd IS NOT NULL THEN CAST(amount_usd AS DOUBLE) END), 2) AS avg_funding_usd
        FROM funding_rounds_part
        GROUP BY city, state, zone
        ORDER BY total_funding_usd DESC NULLS LAST
        LIMIT 20
        """
    )
    print("\n--- Q1: Top 20 Cities by Funding (disclosed amount_usd only for $) ---")
    q1.show(20, truncate=False)
    save_single_csv(q1, "01_funding_by_city.csv")

    # Query 2: Funding by sector (disclosed rows used for $ aggregates)
    q2 = spark.sql(
        """
        SELECT
            COALESCE(sector, 'Unknown') AS sector,
            COUNT(*) AS total_rounds,
            SUM(CASE WHEN amount_usd IS NOT NULL THEN 1 ELSE 0 END) AS disclosed_rounds,
            SUM(CASE WHEN amount_usd IS NOT NULL THEN CAST(amount_usd AS BIGINT) END) AS total_funding_usd,
            ROUND(AVG(CASE WHEN amount_usd IS NOT NULL THEN CAST(amount_usd AS DOUBLE) END), 2) AS avg_funding_usd,
            PERCENTILE_APPROX(amount_usd, 0.5) AS median_funding_usd
        FROM funding_rounds_part
        GROUP BY COALESCE(sector, 'Unknown')
        ORDER BY total_funding_usd DESC NULLS LAST
        """
    )
    print("\n--- Q2: Funding by Sector (top 15 shown) ---")
    q2.show(15, truncate=False)
    save_single_csv(q2, "02_funding_by_sector.csv")

    # Query 3: Funding by stage_group
    q3 = spark.sql(
        """
        SELECT
            stage_group,
            COUNT(*) AS total_rounds,
            SUM(CASE WHEN amount_usd IS NOT NULL THEN 1 ELSE 0 END) AS disclosed_rounds,
            SUM(CASE WHEN amount_usd IS NOT NULL THEN CAST(amount_usd AS BIGINT) END) AS total_funding_usd,
            ROUND(AVG(CASE WHEN amount_usd IS NOT NULL THEN CAST(amount_usd AS DOUBLE) END), 2) AS avg_funding_usd,
            PERCENTILE_APPROX(amount_usd, 0.5) AS median_funding_usd
        FROM funding_rounds_part
        GROUP BY stage_group
        ORDER BY total_funding_usd DESC NULLS LAST
        """
    )
    print("\n--- Q3: Funding by Stage Group ---")
    q3.show(truncate=False)
    save_single_csv(q3, "03_funding_by_stage_group.csv")

    # Query 4: Funding by year (note: 2026 covers Jan-Jun only)
    q4 = spark.sql(
        """
        SELECT
            year,
            COUNT(*) AS total_rounds,
            SUM(CASE WHEN amount_usd IS NOT NULL THEN 1 ELSE 0 END) AS disclosed_rounds,
            SUM(CASE WHEN amount_usd IS NOT NULL THEN CAST(amount_usd AS BIGINT) END) AS total_funding_usd,
            ROUND(AVG(CASE WHEN amount_usd IS NOT NULL THEN CAST(amount_usd AS DOUBLE) END), 2) AS avg_funding_usd,
            PERCENTILE_APPROX(amount_usd, 0.5) AS median_funding_usd
        FROM funding_rounds_part
        GROUP BY year
        ORDER BY year ASC
        """
    )
    print("\n--- Q4: Funding by Year (2026 is Jan-Jun only) ---")
    q4.show(15, truncate=False)
    save_single_csv(q4, "04_funding_by_year.csv")

    # Query 5: Top 15 investors by rounds (excluding NULL lead_investor)
    q5 = spark.sql(
        """
        SELECT
            lead_investor,
            COUNT(*) AS total_rounds,
            SUM(CASE WHEN amount_usd IS NOT NULL THEN 1 ELSE 0 END) AS disclosed_rounds,
            SUM(CASE WHEN amount_usd IS NOT NULL THEN CAST(amount_usd AS BIGINT) END) AS total_funding_usd,
            ROUND(AVG(CASE WHEN amount_usd IS NOT NULL THEN CAST(amount_usd AS DOUBLE) END), 2) AS avg_funding_usd
        FROM funding_rounds_part
        WHERE lead_investor IS NOT NULL
        GROUP BY lead_investor
        ORDER BY total_rounds DESC, total_funding_usd DESC
        LIMIT 15
        """
    )
    print("\n--- Q5: Top 15 Lead Investors by Rounds ---")
    q5.show(15, truncate=False)
    save_single_csv(q5, "05_top15_investors.csv")

    # Query 6: Median round via percentile_approx per stage (disclosed amounts only)
    q6 = spark.sql(
        """
        SELECT
            stage,
            stage_group,
            COUNT(*) AS disclosed_rounds,
            PERCENTILE_APPROX(amount_usd, 0.25) AS p25_usd,
            PERCENTILE_APPROX(amount_usd, 0.50) AS median_usd,
            PERCENTILE_APPROX(amount_usd, 0.75) AS p75_usd
        FROM funding_rounds_part
        WHERE amount_usd IS NOT NULL
        GROUP BY stage, stage_group
        ORDER BY median_usd DESC
        """
    )
    print("\n--- Q6: Median & Quartiles per Stage (disclosed amount_usd only) ---")
    q6.show(30, truncate=False)
    save_single_csv(q6, "06_median_round_per_stage.csv")

    # Query 7: Share of $ from rounds >= $100M (disclosed amounts only)
    q7 = spark.sql(
        """
        WITH base AS (
            SELECT
                CASE WHEN amount_usd >= 100000000 THEN '>= $100M (Mega)' ELSE '< $100M' END AS round_bucket,
                CAST(amount_usd AS BIGINT) AS amount_usd
            FROM funding_rounds_part
            WHERE amount_usd IS NOT NULL
        ),
        totals AS (
            SELECT COUNT(*) AS all_disclosed_rounds, SUM(amount_usd) AS all_funding_usd FROM base
        )
        SELECT
            b.round_bucket,
            COUNT(*) AS round_count,
            ROUND(100.0 * COUNT(*) / MAX(t.all_disclosed_rounds), 2) AS pct_of_disclosed_rounds,
            SUM(b.amount_usd) AS total_funding_usd,
            ROUND(100.0 * SUM(b.amount_usd) / MAX(t.all_funding_usd), 2) AS pct_of_total_funding
        FROM base b
        CROSS JOIN totals t
        GROUP BY b.round_bucket
        ORDER BY total_funding_usd DESC
        """
    )
    print("\n--- Q7: Share of $ from Rounds >= $100M ---")
    q7.show(truncate=False)
    save_single_csv(q7, "07_mega_rounds_share.csv")

    # Query 8: Window function RANK() of cities per year (top 5 per year by total disclosed $)
    q8 = spark.sql(
        """
        WITH city_year AS (
            SELECT
                year,
                city,
                COUNT(*) AS disclosed_rounds,
                SUM(CAST(amount_usd AS BIGINT)) AS total_funding_usd
            FROM funding_rounds_part
            WHERE amount_usd IS NOT NULL
            GROUP BY year, city
        ),
        ranked AS (
            SELECT
                year,
                city,
                disclosed_rounds,
                total_funding_usd,
                RANK() OVER (PARTITION BY year ORDER BY total_funding_usd DESC) AS city_rank
            FROM city_year
        )
        SELECT year, city_rank, city, disclosed_rounds, total_funding_usd
        FROM ranked
        WHERE city_rank <= 5
        ORDER BY year ASC, city_rank ASC
        """
    )
    print("\n--- Q8: Top 5 Cities Ranked per Year via RANK() ---")
    q8.show(25, truncate=False)
    save_single_csv(q8, "08_city_rank_per_year.csv")

    # Query 9: Null and amount_status profile
    q9 = spark.sql(
        """
        SELECT
            amount_status,
            COUNT(*) AS row_count,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_rows,
            SUM(CASE WHEN amount_usd IS NOT NULL THEN 1 ELSE 0 END) AS non_null_amount,
            SUM(CASE WHEN amount_usd IS NULL THEN 1 ELSE 0 END) AS null_amount,
            SUM(CASE WHEN sector IS NULL THEN 1 ELSE 0 END) AS null_sector,
            SUM(CASE WHEN lead_investor IS NULL THEN 1 ELSE 0 END) AS null_lead_investor,
            SUM(CASE WHEN company_age IS NULL THEN 1 ELSE 0 END) AS null_company_age
        FROM funding_rounds_part
        GROUP BY amount_status
        ORDER BY row_count DESC
        """
    )
    print("\n--- Q9: Null & amount_status Profile ---")
    q9.show(truncate=False)
    save_single_csv(q9, "09_amount_status_null_profile.csv")

    spark.stop()


if __name__ == "__main__":
    main()
