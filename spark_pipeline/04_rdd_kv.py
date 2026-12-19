import csv
import os
from pyspark.sql import SparkSession


CLEAN_HDFS_PARQUET = "hdfs://localhost:9000/startup/clean"
OUT_CSV = "/mnt/d/Startup-growth/docs/results/12_rdd_city_funding.csv"


def main():
    spark = (
        SparkSession.builder.appName("04_rdd_kv")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    sc = spark.sparkContext
    sc.setLogLevel("WARN")

    df = spark.read.parquet(CLEAN_HDFS_PARQUET)

    # Build a (city, amount_usd) pair RDD for disclosed rounds only (no 0-imputation for NULLs).
    pair_rdd = (
        df.select("city", "amount_usd")
        .rdd.filter(lambda row: row["amount_usd"] is not None)
        .map(lambda row: (row["city"], int(row["amount_usd"])))
    )
    pair_rdd.cache()

    # Why reduceByKey instead of groupByKey:
    # reduceByKey performs a map-side local combine within each partition before shuffling over the network,
    # drastically reducing network I/O and memory pressure. groupByKey shuffles every raw (key, value) record
    # across the network and buffers all values per key in memory, risking OOM on hot keys like "Bengaluru".
    total_by_city_rdd = pair_rdd.reduceByKey(lambda a, b: a + b)
    counts_by_city = pair_rdd.countByKey()

    # Sort descending by total funding using RDD sortBy
    sorted_cities = total_by_city_rdd.sortBy(lambda kv: kv[1], ascending=False).collect()

    print("\n--- RDD Pair Operations: Top 15 Cities by Total Funding (disclosed rounds) ---")
    print(f"{'Rank':<5} {'City':<20} {'Rounds':>8} {'Total Funding (USD)':>22} {'Avg Round (USD)':>18}")
    rows_to_write = []
    for idx, (city, total_amt) in enumerate(sorted_cities[:15], start=1):
        cnt = counts_by_city[city]
        avg_amt = total_amt / cnt if cnt else 0.0
        print(f"{idx:<5} {city:<20} {cnt:>8} {total_amt:>22,} {avg_amt:>18,.2f}")
        rows_to_write.append(
            {
                "rank": idx,
                "city": city,
                "disclosed_rounds": cnt,
                "total_funding_usd": total_amt,
                "avg_funding_usd": round(avg_amt, 2),
            }
        )

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["rank", "city", "disclosed_rounds", "total_funding_usd", "avg_funding_usd"],
        )
        writer.writeheader()
        writer.writerows(rows_to_write)
    print(f"\nSaved {OUT_CSV}")

    spark.stop()


if __name__ == "__main__":
    main()
