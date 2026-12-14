import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import (
    RandomForestClassifier,
    LogisticRegression
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
# =====================================================
# 1. EXPERIMENT CONFIGURATION
# =====================================================
MODE = sys.argv[1] if len(sys.argv) > 1 else "sequential"
if MODE not in (
    "sequential",
    "split",
    "integrated",
    "integrated_rf",
    "integrated_lr"
):
    raise ValueError(
        "Invalid mode. Use: sequential, split, integrated, "
        "integrated_rf, integrated_lr"
    )
    
NODE = None
ALGORITHM = None

if MODE == "split":
    if len(sys.argv) != 4:
        raise ValueError(
            "Usage: final_project.py split "
            "<master|worker1|worker2> <rf|lr>"
        )

    NODE = sys.argv[2]
    ALGORITHM = sys.argv[3]

    if NODE not in ("master", "worker1", "worker2"):
        raise ValueError("Invalid node")

    if ALGORITHM not in ("rf", "lr"):
        raise ValueError("Invalid algorithm")
NUM_PARTITIONS = 4

# =====================================================
# 2. SPARK SESSION
# =====================================================
app_name = f"ForestCoverFinalProject_{MODE}"

if MODE == "split":
    app_name += f"_{NODE}_{ALGORITHM}"

spark = (
    SparkSession.builder
    .appName(app_name)
    .config("spark.scheduler.mode", "FAIR")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")
sc = spark.sparkContext
print("Spark execution mode:", sc.master)

SHUFFLE_PARTITIONS = int(
    spark.conf.get("spark.sql.shuffle.partitions")
)

print("\n========================================")
print("EXPERIMENT:", MODE)
print("Partitions:", NUM_PARTITIONS)
print("Shuffle partitions:", SHUFFLE_PARTITIONS)
print("========================================\n", flush=True)
# =====================================================
# 3. LOAD THREE CSV FILES
# =====================================================
base = "/opt/spark/shared"
paths = {
    "master": f"{base}/covtype_master.csv",
    "worker1": f"{base}/covtype_worker1.csv",
    "worker2": f"{base}/covtype_worker2.csv"
}
dfs = {
    name: spark.read.csv(
        path,
        header=True,
        inferSchema=True
    )
    for name, path in paths.items()
}
# Combine the three datasets
unified_df = (
    dfs["master"]
    .unionByName(dfs["worker1"])
    .unionByName(dfs["worker2"])
)

# Select the dataset according to the experiment
if MODE == "split":
    df = dfs[NODE]
else:
    df = unified_df
print("Original rows:", df.count())
print("Columns:", len(df.columns))
# Repartition for distributed processing
df = df.repartition(NUM_PARTITIONS)
print("Spark partitions:", df.rdd.getNumPartitions())
# =====================================================
# 4. SPARK SQL DATA EXPLORATION
# =====================================================
df.createOrReplaceTempView("forest")
print("\nFirst five rows:")
spark.sql("""
    SELECT *
    FROM forest
    LIMIT 5
""").show()
# Cover type distribution
print("\nCover type distribution:")
spark.sql("""
    SELECT
        Cover_Type,
        COUNT(*) AS total,
        ROUND(AVG(Elevation), 2) AS avg_elevation,
        ROUND(AVG(Slope), 2) AS avg_slope
    FROM forest
    GROUP BY Cover_Type
    ORDER BY Cover_Type
""").show()
# Missing values
print("\nMissing values:")
missing_query = ", ".join([
    f"""
    SUM(
        CASE
            WHEN `{c}` IS NULL OR isnan(`{c}`)
            THEN 1
            ELSE 0
        END
    ) AS `{c}`
    """
    for c in df.columns
])
spark.sql(f"""
    SELECT {missing_query}
    FROM forest
""").show(truncate=False)
# Summary statistics
continuous_cols = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points"
]
queries = []
for c in continuous_cols:
    queries.append(f"""
        SELECT
            '{c}' AS feature,
            COUNT(`{c}`) AS count,
            ROUND(AVG(`{c}`), 2) AS mean,
            ROUND(STDDEV(`{c}`), 2) AS std,
            ROUND(MIN(`{c}`), 2) AS min,
            ROUND(MAX(`{c}`), 2) AS max
        FROM forest
    """)
stats_query = "\nUNION ALL\n".join(queries)
print("\nSummary statistics:")
spark.sql(stats_query).show(truncate=False)
# =====================================================
# 5. TRANSFORM LABELS USING SPARK SQL
# =====================================================
df = spark.sql("""
    SELECT
        *,
        CAST(Cover_Type AS DOUBLE) - 1.0 AS label
    FROM forest
""")
feature_cols = [
    c for c in df.columns
    if c not in ("Cover_Type", "label")
]
print("Features:", len(feature_cols))
print("Clean rows:", df.count())
# =====================================================
# 6. RANDOM FOREST PIPELINE
# =====================================================
assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features",
    handleInvalid="skip"
)
rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    numTrees=30,
    maxDepth=16,
    seed=42
)
pipeline = Pipeline(stages=[
    assembler,
    rf
])
# =====================================================
# 7. LOGISTIC REGRESSION PIPELINE
# =====================================================
lr_assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="unscaled_features",
    handleInvalid="skip"
)
scaler = StandardScaler(
    inputCol="unscaled_features",
    outputCol="features",
    withMean=False,
    withStd=True
)
lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    family="multinomial",
    maxIter=400,
    regParam=0.0001,
    elasticNetParam=0.0
)
lr_pipeline = Pipeline(stages=[
    lr_assembler,
    scaler,
    lr
])
# =====================================================
# 8. EVALUATION METRICS
# =====================================================
accuracy_eval = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)
f1_eval = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="f1"
)
precision_eval = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="weightedPrecision"
)
# =====================================================
# 9. TRAIN / TEST SPLIT
# =====================================================

# Deterministic 80/20 train/test split
split_bucket = F.pmod(
    F.xxhash64(*feature_cols),
    F.lit(100)
)

train_all = df.filter(split_bucket < 80)

if MODE == "split":
    # Common global test dataset for comparable evaluation
    test = (
        unified_df
        .withColumn(
            "label",
            F.col("Cover_Type").cast("double") - 1.0
        )
        .filter(split_bucket >= 80)
        .repartition(NUM_PARTITIONS)
    )
else:
    test = df.filter(split_bucket >= 80)

train_all = train_all.cache()
test = test.cache()

print("\nTraining rows:", train_all.count())
print("Testing rows:", test.count())

# =====================================================
# 11. EVALUATION FUNCTION
# =====================================================
def evaluate_model(name, ml_pipeline, training_data):
    # Associate this thread's Spark jobs with a group
    sc.setJobGroup(
        name,
        f"Training and evaluation: {name}",
        interruptOnCancel=True
    )
    try:
        training_rows = training_data.count()
        print(
            f"\nSTARTING {name} "
            f"with {training_rows} rows",
            flush=True
        )
        # Training
        print(f"TRAIN_START {name}: {time.time():.6f}", flush=True)

        start_train = time.perf_counter()
        model = ml_pipeline.fit(training_data)
        training_time = time.perf_counter() - start_train

        print(f"TRAIN_END {name}: {time.time():.6f}", flush=True)
        print(
            f"{name} training finished: "
            f"{training_time:.2f} seconds",
            flush=True
        )
        # Evaluation
        start_eval = time.perf_counter()
        predictions = model.transform(test).cache()
        try:
            accuracy = accuracy_eval.evaluate(predictions)
            precision = precision_eval.evaluate(predictions)
            f1 = f1_eval.evaluate(predictions)
        finally:
            predictions.unpersist()
        evaluation_time = time.perf_counter() - start_eval
        print(
            f"{name} evaluation finished",
            flush=True
        )
        result = {
            "model": name,
            "training_rows": training_rows,
            "accuracy": accuracy,
            "precision": precision,
            "f1": f1,
            "training_time": training_time,
            "evaluation_time": evaluation_time,
            "total_time": training_time + evaluation_time
        }
        print(name, result, flush=True)
        return result
    finally:
        sc.setLocalProperty("spark.jobGroup.id", None)
        sc.setLocalProperty("spark.job.description", None)
        sc.setLocalProperty("spark.job.interruptOnCancel", None)
# =====================================================
# 12. PART ONE: SEQUENTIAL EXECUTION
# =====================================================
def run_sequential():
    print("\n========================================")
    print("PART ONE: SEQUENTIAL EXECUTION")
    print("========================================", flush=True)
    start = time.perf_counter()
    # Algorithm 1: finish completely
    rf_result = evaluate_model(
        "Random Forest",
        pipeline,
        train_all
    )
    # Algorithm 2: starts after RF finishes
    lr_result = evaluate_model(
        "Logistic Regression",
        lr_pipeline,
        train_all
    )
    duration = time.perf_counter() - start
    return [rf_result, lr_result], duration
# =====================================================
# 13. PART TWO: SIMULTANEOUS EXECUTION
# =====================================================
def run_simultaneous(rf_data, lr_data, scenario):
    print("\n========================================")
    print("PART TWO:", scenario)
    print("========================================", flush=True)
    # Coordinate the start of the training calls
    barrier = threading.Barrier(2)
    def run_model(name, ml_pipeline, training_data):
        # Ensure both workers are ready before starting
        barrier.wait()
        return evaluate_model(
            name,
            ml_pipeline,
            training_data
        )
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as executor:
        rf_future = executor.submit(
            run_model,
            "Random Forest",
            pipeline,
            rf_data
        )
        lr_future = executor.submit(
            run_model,
            "Logistic Regression",
            lr_pipeline,
            lr_data
        )
        rf_result = rf_future.result()
        lr_result = lr_future.result()
    duration = time.perf_counter() - start
    return [rf_result, lr_result], duration
# =====================================================
# 14. SELECT EXPERIMENT
# =====================================================
try:
    if MODE == "sequential":
        results, duration = run_sequential()

    elif MODE == "split":
        print(f"\nNode: {NODE}")
        print(f"Algorithm: {ALGORITHM}")

        start = time.perf_counter()

        if ALGORITHM == "rf":
            result = evaluate_model(
                "Random Forest",
                pipeline,
                train_all
            )
        else:
            result = evaluate_model(
                "Logistic Regression",
                lr_pipeline,
                train_all
            )

        duration = time.perf_counter() - start
        results = [result]
    elif MODE == "integrated":
        # Original implementation:
        # Both models run concurrently inside ONE Spark application.
        results, duration = run_simultaneous(
            train_all,
            train_all,
            "SIMULTANEOUS - INTEGRATED DATASET"
        )
    elif MODE == "integrated_rf":
        # Separate Spark application for Random Forest.
        # Uses the full integrated training dataset.
        print("\n========================================")
        print("INTEGRATED DATASET - RANDOM FOREST")
        print("SEPARATE SPARK APPLICATION")
        print("========================================", flush=True)
        start = time.perf_counter()
        rf_result = evaluate_model(
            "Random Forest",
            pipeline,
            train_all
        )
        duration = time.perf_counter() - start
        results = [rf_result]
    elif MODE == "integrated_lr":
        # Separate Spark application for Logistic Regression.
        # Uses the full integrated training dataset.
        print("\n========================================")
        print("INTEGRATED DATASET - LOGISTIC REGRESSION")
        print("SEPARATE SPARK APPLICATION")
        print("========================================", flush=True)
        start = time.perf_counter()
        lr_result = evaluate_model(
            "Logistic Regression",
            lr_pipeline,
            train_all
        )
        duration = time.perf_counter() - start
        results = [lr_result]
    # =================================================
    # 15. PRINT RESULTS
    # =================================================
    print("\n========================================")
    print("FINAL EXPERIMENT RESULTS")
    print("========================================")
    results_df = spark.createDataFrame(results)
    results_df.select(
        "model",
        "training_rows",
        "accuracy",
        "precision",
        "f1",
        "training_time",
        "evaluation_time",
        "total_time"
    ).show(truncate=False)
    print(
        f"\nExperiment: {MODE}",
        flush=True
    )
    print(
        f"Total experiment duration: "
        f"{duration:.2f} seconds",
        flush=True
    )
finally:
    train_all.unpersist()
    test.unpersist()
    spark.stop()
