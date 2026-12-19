# Runtime Benchmark: Pandas vs PySpark

Task: Filter non-null `amount_usd`, `GROUP BY (city, stage_group)`, compute `COUNT`, `SUM`, `AVG`, and sort descending.

> **Disclosure:** The 3,000,000-row dataset is **SYNTHETIC** (resampled with +/-5% Gaussian noise from the real 5,000-row dataset) strictly for scaling comparison; all analytical and ML results use only the real dataset.

*(PySpark JVM + SparkSession cold-start overhead measured once at `1.63s`; table below shows per-dataset read + aggregation time.)*

| Dataset | Rows | Engine | Read (s) | Aggregation (s) | Total (s) |
|---|---:|---|---:|---:|---:|
| Real (5,000 rows) | 5,000 | pandas | 0.0074 | 0.0159 | 0.0232 |
| SYNTHETIC (3,000,000 rows) | 3,000,000 | pandas | 1.1954 | 1.5736 | 2.7689 |
| Real (5,000 rows) | 5,000 | pyspark | 8.2170 | 3.0186 | 11.2356 |
| SYNTHETIC (3,000,000 rows) | 3,000,000 | pyspark | 8.3744 | 4.6645 | 13.0389 |

## Honest Benchmark Takeaway
- **PySpark did not beat Pandas at either size tested** (5,000 real rows or 3,000,000 synthetic rows).
- **Different execution environments:** Pandas ran natively on Windows reading a local CSV, whereas PySpark ran inside WSL2 reading `/mnt/d/...` via `file://` (with JVM startup measured at `1.63s`, Catalyst query planning, and task dispatch overhead).
- **Fixed overhead dominates:** At both 5k rows (`11.24s` vs `0.0232s`) and 3M synthetic rows (`13.04s` vs `2.77s`), PySpark's runtime was dominated by fixed JVM/Spark initialization and planning overhead.
- **Does not prove scalability:** A single-node 3M-row synthetic test (~125 MB) still fits comfortably in local RAM and does **not** prove distributed scalability; Spark is intended for multi-node cluster workloads that exceed single-machine memory.
