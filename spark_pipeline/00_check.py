from pyspark.sql import SparkSession
spark = SparkSession.builder.appName("check").getOrCreate()
df = spark.read.csv("hdfs://localhost:9000/startup/raw/india_startup_funding_sample.csv",
                    header=True, inferSchema=True, multiLine=True, escape='"')
df.printSchema()
print("rows:", df.count())
df.select("announced_date","company_name","city","sector","stage","amount_usd").show(5, truncate=False)
