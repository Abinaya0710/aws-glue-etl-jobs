import sys
from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.sql.functions import *

# Initialize Glue Context
args = getResolvedOptions(sys.argv, ['JOB_NAME'])
sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session

job = Job(glueContext)
job.init(args['JOB_NAME'], args)

# Read CSV files from S3
prod_dyf = glueContext.create_dynamic_frame.from_options(
    connection_type="s3",
    connection_options={
        "paths": ["s3://raw-bucket-org/raw_data/"],
        "recurse": True
    },
    format="csv",
    format_options={
        "withHeader": True,
        "separator": ",",
        "quoteChar": "\""
    }
)

# Convert DynamicFrame to DataFrame
df = prod_dyf.toDF()

# Rename Columns
df = df.select(
    col("Index").alias("index"),
    col("Name").alias("name"),
    col("Description").alias("description"),
    col("Brand").alias("brand"),
    col("Category").alias("category"),
    col("Price").alias("price"),
    col("Currency").alias("currency"),
    col("Stock").alias("stock"),
    col("EAN").alias("ean"),
    col("Color").alias("color"),
    col("Size").alias("size"),
    col("Availability").alias("availability"),
    col("Internal ID").alias("internal_id")
)

# Remove duplicates
df = df.dropDuplicates(["internal_id"])

# Remove records with null product name
df = df.filter(col("name").isNotNull())

# Cast data types
df = df.withColumn("index", col("index").cast("int"))
df = df.withColumn("price", col("price").cast("double"))
df = df.withColumn("stock", col("stock").cast("int"))

# Trim spaces
df = df.withColumn("name", trim(col("name")))
df = df.withColumn("brand", trim(col("brand")))
df = df.withColumn("category", trim(col("category")))
df = df.withColumn("availability", trim(col("availability")))

# Convert to uppercase
df = df.withColumn("brand", upper(col("brand")))
df = df.withColumn("category", upper(col("category")))
df = df.withColumn("availability", upper(col("availability")))

# Product Status
df = df.withColumn(
    "product_status",
    when(col("stock") == 0, "OUT OF STOCK")
    .when(col("stock").between(1, 20), "LOW STOCK")
    .otherwise("IN STOCK")
)

# Discount Category
df = df.withColumn(
    "discount_category",
    when(col("price") < 100, "Budget")
    .when(col("price").between(100, 500), "Standard")
    .otherwise("Premium")
)

# Inventory Value
df = df.withColumn(
    "inventory_value",
    col("price") * col("stock")
)

# Load Timestamp
df = df.withColumn(
    "load_timestamp",
    current_timestamp()
)

# Keep only IN_STOCK and PRE_ORDER products
df = df.filter(
    col("availability").isin("IN_STOCK", "PRE_ORDER")
)

# Verify Output
df.printSchema()
df.show(10, truncate=False)

# Write to S3 as Partitioned Parquet
df.write \
    .mode("append") \
    .partitionBy("category") \
    .parquet("s3://dest-bucket-org/destination/")

job.commit()