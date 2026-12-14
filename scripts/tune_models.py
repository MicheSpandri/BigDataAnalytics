import time

from pyspark.sql import functions as F
from pyspark.sql import SparkSession

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import (
    RandomForestClassifier,
    LogisticRegression
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder


# =====================================================
# 1. SPARK SESSION
# =====================================================

spark = (
    SparkSession.builder
    .appName("ForestCoverModelTuning")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# =====================================================
# 2. LOAD DATASET AND PREPARE TRAINING DATA
# =====================================================

base = "/opt/spark/shared"

dfs = {
    node: spark.read.csv(
        f"{base}/covtype_{node}.csv",
        header=True,
        inferSchema=True
    )
    for node in ["master", "worker1", "worker2"]
}

df = (
    dfs["master"]
    .unionByName(dfs["worker1"])
    .unionByName(dfs["worker2"])
    .repartition(4)
)

df = df.withColumn(
    "label",
    F.col("Cover_Type").cast("double") - 1.0
)

feature_cols = [
    c for c in df.columns
    if c not in ("Cover_Type", "label")
]

# Same deterministic split as final_project.py
split_bucket = F.pmod(
    F.xxhash64(*feature_cols),
    F.lit(100)
)

train = df.filter(split_bucket < 80)

# Deterministic assignment to three CV folds
train = train.withColumn(
    "fold",
    F.pmod(
        F.xxhash64(*feature_cols, F.lit("cv")),
        F.lit(3)
    ).cast("int")
).cache()

print("Training rows:", train.count())
print("Features:", len(feature_cols))

print("\nCV fold distribution:")
train.groupBy("fold").count().orderBy("fold").show()

# =====================================================
# 3. EVALUATORS
# =====================================================

f1_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="f1"
)

def mean_training_f1(cv_model, param_index):
    scores = []

    for fold in range(3):
        fold_train = train.filter(F.col("fold") != fold)
        model = cv_model.subModels[fold][param_index]

        predictions = model.transform(fold_train)
        scores.append(f1_evaluator.evaluate(predictions))

    return sum(scores) / len(scores)


# =====================================================
# 4. RANDOM FOREST CROSS-VALIDATION
# =====================================================

print("\n========================================")
print("RANDOM FOREST CROSS-VALIDATION")
print("========================================")

rf_assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features",
    handleInvalid="skip"
)

rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    seed=42
)

rf_pipeline = Pipeline(
    stages=[
        rf_assembler,
        rf
    ]
)

rf_grid = (
    ParamGridBuilder()
    .addGrid(rf.numTrees, [30])
    .addGrid(rf.maxDepth, [14, 16])
    .build()
)

rf_cv = CrossValidator(
    estimator=rf_pipeline,
    estimatorParamMaps=rf_grid,
    evaluator=f1_evaluator,
    numFolds=3,
    foldCol="fold",
    seed=42,
    parallelism=1,
    collectSubModels=True
)

start = time.perf_counter()

rf_cv_model = rf_cv.fit(train)

rf_cv_time = time.perf_counter() - start


print("\nRandom Forest CV results:")

for i, (params, score, std) in enumerate(zip(
    rf_grid,
    rf_cv_model.avgMetrics,
    rf_cv_model.stdMetrics
)):
    train_f1 = mean_training_f1(rf_cv_model, i)

    print(
        f"numTrees={params[rf.numTrees]}, "
        f"maxDepth={params[rf.maxDepth]}, "
        f"train F1={train_f1:.6f}, "
        f"validation F1={score:.6f}, "
        f"gap={train_f1 - score:.6f}, "
        f"std={std:.6f}"
    )

rf_best_index = max(
    range(len(rf_cv_model.avgMetrics)),
    key=lambda i: rf_cv_model.avgMetrics[i]
)

rf_best_params = rf_grid[rf_best_index]

print("\nBest Random Forest parameters:")
print("numTrees:", rf_best_params[rf.numTrees])
print("maxDepth:", rf_best_params[rf.maxDepth])
print(
    "Best CV F1:",
    rf_cv_model.avgMetrics[rf_best_index]
)
print(
    f"CV duration: {rf_cv_time:.2f} seconds"
)

# =====================================================
# 5. LOGISTIC REGRESSION CROSS-VALIDATION
# =====================================================

print("\n========================================")
print("LOGISTIC REGRESSION CROSS-VALIDATION")
print("========================================")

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
    labelCol="label",
    featuresCol="features",
    family="multinomial",
    maxIter=400,
    elasticNetParam=0.0
)

lr_pipeline = Pipeline(
    stages=[
        lr_assembler,
        scaler,
        lr
    ]
)

lr_grid = (
    ParamGridBuilder()
    .addGrid(lr.regParam, [0.0, 0.0001])
    .build()
)

lr_cv = CrossValidator(
    estimator=lr_pipeline,
    estimatorParamMaps=lr_grid,
    evaluator=f1_evaluator,
    numFolds=3,
    foldCol="fold",
    seed=42,
    parallelism=1,
    collectSubModels=True
)

start = time.perf_counter()

lr_cv_model = lr_cv.fit(train)

lr_cv_time = time.perf_counter() - start


print("\nLogistic Regression CV results:")

for i, (params, score, std) in enumerate(zip(
    lr_grid,
    lr_cv_model.avgMetrics,
    lr_cv_model.stdMetrics
)):
    iterations = [
        lr_cv_model.subModels[fold][i]
        .stages[-1].summary.totalIterations
        for fold in range(3)
    ]

    train_f1 = mean_training_f1(lr_cv_model, i)

    print(
        f"regParam={params[lr.regParam]}, "
        f"train F1={train_f1:.6f}, "
        f"validation F1={score:.6f}, "
        f"gap={train_f1 - score:.6f}, "
        f"std={std:.6f}, "
        f"iterations={iterations}"
    )

lr_best_index = max(
    range(len(lr_cv_model.avgMetrics)),
    key=lambda i: lr_cv_model.avgMetrics[i]
)

lr_best_params = lr_grid[lr_best_index]

print("\nBest Logistic Regression parameters:")
print("regParam:", lr_best_params[lr.regParam])
print(
    "Best CV F1:",
    lr_cv_model.avgMetrics[lr_best_index]
)
print(
    f"CV duration: {lr_cv_time:.2f} seconds"
)

# =====================================================
# 6. FINAL SUMMARY
# =====================================================

print("\n========================================")
print("MODEL TUNING SUMMARY")
print("========================================")

print(
    "\nRandom Forest:"
    f"\n  numTrees = {rf_best_params[rf.numTrees]}"
    f"\n  maxDepth = {rf_best_params[rf.maxDepth]}"
    f"\n  CV F1 = {rf_cv_model.avgMetrics[rf_best_index]:.6f}"
)

print(
    "\nLogistic Regression:"
    f"\n  regParam = {lr_best_params[lr.regParam]}"
    f"\n  maxIter = {lr.getMaxIter()}"
    f"\n  CV F1 = {lr_cv_model.avgMetrics[lr_best_index]:.6f}"
)

train.unpersist()
spark.stop()
