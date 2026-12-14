# Big Data Analytics – Final Project

Final project for DA636E – Big Data Analytics on Cloud Computing Infrastructures, Malmö University.

**Group members:** Laila Suleiman and Michelangelo Spandri

## Project overview

The project investigates distributed machine learning using an Apache Spark cluster consisting of one master and two worker nodes running in Docker containers.

The Forest CoverType dataset contains 581,012 observations, 54 input features and seven target classes. Random Forest and multinomial Logistic Regression are implemented using Spark MLlib and evaluated in three execution scenarios:

- **Part One:** sequential execution on the integrated dataset.
- **Part Two, Scenario 1:** concurrent independent training on the three dataset portions, separately for each algorithm.
- **Part Two, Scenario 2:** concurrent distributed training of both algorithms on the integrated dataset.

All final models are evaluated on the same deterministic test set. Resource configurations and model hyperparameters were evaluated before the final benchmark.

## Repository structure

| Path | Description |
| --- | --- |
| `data/` | Original dataset and its three CSV portions |
| `shared/` | Dataset portions mounted into the Spark containers |
| `final_project.py` | Data preprocessing, ML pipelines and execution scenarios |
| `scripts/` | Dataset splitting, hyperparameter tuning and benchmarking scripts |
| `results/resource_tuning/` | Resource configuration experiments |
| `results/model_tuning/` | Cross-validation results |
| `results/verification/` | Preliminary verification of the execution scenarios |
| `results/final_benchmark/` | Raw logs, resource measurements and benchmark manifest |
| `results/final_analysis/` | Processed results and figures |

## Running the project

Prerequisites: Docker, Docker Compose and Bash. Run the following commands from the repository root.

### Start the cluster

```bash
sudo docker compose up -d --build

for NODE in master worker1 worker2; do
    sudo docker cp final_project.py "spark-${NODE}:/tmp/final_project.py"
done
```

The Spark master web interface is available at <http://localhost:8080>.

### Part One – Sequential execution

```bash
sudo docker exec spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    --driver-memory 1g \
    --executor-memory 2g \
    --executor-cores 2 \
    --total-executor-cores 4 \
    --conf spark.sql.shuffle.partitions=4 \
    --conf spark.sql.adaptive.enabled=false \
    --conf spark.dynamicAllocation.enabled=false \
    /tmp/final_project.py sequential
```

### Part Two, Scenario 1 – Split dataset

For each algorithm, three local Spark applications run concurrently:

```bash
sudo -v
for ALGORITHM in rf lr; do
    for NODE in master worker1 worker2; do
        sudo docker exec "spark-${NODE}" /opt/spark/bin/spark-submit \
            --master 'local[1]' \
            --driver-memory 2g \
            --conf spark.sql.shuffle.partitions=4 \
            --conf spark.sql.adaptive.enabled=false \
            --conf spark.dynamicAllocation.enabled=false \
            /tmp/final_project.py split "$NODE" "$ALGORITHM" &
    done
    wait
done
```

### Part Two, Scenario 2 – Integrated dataset

```bash
sudo -v
for ALGORITHM in rf lr; do
    sudo docker exec spark-master /opt/spark/bin/spark-submit \
        --master spark://spark-master:7077 \
        --driver-memory 1g \
        --executor-memory 2g \
        --executor-cores 1 \
        --total-executor-cores 2 \
        --conf spark.sql.shuffle.partitions=4 \
        --conf spark.sql.adaptive.enabled=false \
        --conf spark.dynamicAllocation.enabled=false \
        /tmp/final_project.py "integrated_${ALGORITHM}" &
done
wait
```

## Benchmark results

The final benchmark consists of three repetitions of each execution batch. Training time, classification accuracy, weighted precision, weighted F1-score, CPU utilization and memory usage are recorded and compared.

The benchmark runner is `scripts/experiments/run_final_benchmark.sh`. It requires the cluster to be running and, where `powerprofilesctl` is available, the performance power profile. It refuses to overwrite an existing `results/final_benchmark/` directory, which should be archived before rerunning the benchmark.

The submitted benchmark results are available under `results/final_benchmark/` and `results/final_analysis/`.
