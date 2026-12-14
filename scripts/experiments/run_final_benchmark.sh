#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

RESULTS="results/final_benchmark"
LOGS="${RESULTS}/logs"
STATS="${RESULTS}/stats"
MANIFEST="${RESULTS}/manifest.csv"

COOLDOWN=10
CONTAINERS=(spark-master spark-worker1 spark-worker2)

# =====================================================
# PRE-FLIGHT CHECKS
# =====================================================

if [[ -e "${RESULTS}" ]]; then
    echo "ERROR: ${RESULTS} already exists."
    echo "Archive existing results before running again."
    exit 1
fi

sudo -v

for CONTAINER in "${CONTAINERS[@]}"; do
    if [[ "$(sudo -n docker inspect -f '{{.State.Running}}' \
        "${CONTAINER}")" != "true" ]]; then

        echo "ERROR: ${CONTAINER} is not running."
        exit 1
    fi
done

if command -v powerprofilesctl >/dev/null 2>&1; then
    POWER_PROFILE=$(powerprofilesctl get)

    if [[ "${POWER_PROFILE}" != "performance" ]]; then
        echo "ERROR: Power profile is not performance."
        exit 1
    fi
fi

# Ensure every container uses the latest Python script
for CONTAINER in "${CONTAINERS[@]}"; do
    sudo -n docker cp final_project.py \
        "${CONTAINER}:/tmp/final_project.py"
done

mkdir -p "${LOGS}" "${STATS}"

exec > >(tee "${RESULTS}/runner.log") 2>&1

echo "scenario,rep,run_id,start_ns,end_ns,wall_seconds,status,log_prefix,stats_file" \
    > "${MANIFEST}"

# =====================================================
# RESOURCE MONITORING
# =====================================================

STATS_PID=""
STOP_FILE=""

start_stats() {
    local STATS_FILE="$1"

    STOP_FILE="${STATS_FILE}.stop"

    (
        while [[ ! -f "${STOP_FILE}" ]]; do
            date '+%Y-%m-%d %H:%M:%S'

            sudo -n docker stats --no-stream \
                --format 'table {{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}' \
                "${CONTAINERS[@]}" || exit 1

            sleep 1
        done
    ) > "${STATS_FILE}" 2>&1 &

    STATS_PID=$!
}

stop_stats() {
    local STATUS=0

    if [[ -n "${STATS_PID}" ]]; then
        touch "${STOP_FILE}"

        wait "${STATS_PID}" || STATUS=$?

        rm -f "${STOP_FILE}"
        STATS_PID=""
    fi

    return "${STATUS}"
}

trap 'stop_stats || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# =====================================================
# DISTRIBUTED APPLICATION
# =====================================================

run_distributed() {
    local MODE="$1"
    local EXECUTOR_CORES="$2"
    local TOTAL_CORES="$3"

    sudo -n docker exec spark-master \
        /opt/spark/bin/spark-submit \
        --master spark://spark-master:7077 \
        --driver-memory 1g \
        --executor-memory 2g \
        --executor-cores "${EXECUTOR_CORES}" \
        --total-executor-cores "${TOTAL_CORES}" \
        --conf spark.sql.shuffle.partitions=4 \
        --conf spark.sql.adaptive.enabled=false \
        --conf spark.dynamicAllocation.enabled=false \
        /tmp/final_project.py "${MODE}"
}

# =====================================================
# LOCAL APPLICATION
# =====================================================

run_local() {
    local NODE="$1"
    local ALGORITHM="$2"

    sudo -n docker exec "spark-${NODE}" \
        /opt/spark/bin/spark-submit \
        --master 'local[1]' \
        --driver-memory 2g \
        --conf spark.sql.shuffle.partitions=4 \
        --conf spark.sql.adaptive.enabled=false \
        --conf spark.dynamicAllocation.enabled=false \
        /tmp/final_project.py split "${NODE}" "${ALGORITHM}"
}

# =====================================================
# RUN ONE BENCHMARK BATCH
# =====================================================

run_batch() {
    local SCENARIO="$1"
    local REP="$2"

    local RUN_ID="${SCENARIO}_rep${REP}"
    local LOG_PREFIX="${LOGS}/${RUN_ID}"
    local STATS_FILE="${STATS}/${RUN_ID}_stats.txt"

    local START_NS END_NS ELAPSED
    local STATUS="OK"

    local PIDS=()
    local LOG_FILES=()

    # Refresh sudo credentials before launching background jobs
    sudo -v

    echo
    echo "=================================================="
    echo "Running ${RUN_ID}"
    echo "=================================================="

    start_stats "${STATS_FILE}"

    START_NS=$(date +%s%N)

    case "${SCENARIO}" in

        sequential)
            run_distributed sequential 2 4 \
                > "${LOG_PREFIX}_sequential.txt" 2>&1 &

            PIDS+=("$!")
            LOG_FILES+=("${LOG_PREFIX}_sequential.txt")
            ;;

        split_rf|split_lr)
            local ALGORITHM="${SCENARIO#split_}"

            for NODE in master worker1 worker2; do
                run_local "${NODE}" "${ALGORITHM}" \
                    > "${LOG_PREFIX}_${NODE}.txt" 2>&1 &

                PIDS+=("$!")
                LOG_FILES+=("${LOG_PREFIX}_${NODE}.txt")
            done
            ;;

        integrated)
            for ALGORITHM in rf lr; do
                run_distributed "integrated_${ALGORITHM}" 1 2 \
                    > "${LOG_PREFIX}_${ALGORITHM}.txt" 2>&1 &

                PIDS+=("$!")
                LOG_FILES+=("${LOG_PREFIX}_${ALGORITHM}.txt")
            done
            ;;

        *)
            echo "ERROR: Unknown scenario."
            exit 1
            ;;

    esac

    # Wait for every application and check its exit status
    for PID in "${PIDS[@]}"; do
        if ! wait "${PID}"; then
            STATUS="FAIL"
        fi
    done

    END_NS=$(date +%s%N)

    if ! stop_stats; then
        STATUS="FAIL"
    fi

    # Verify that every application produced final results
    for LOG_FILE in "${LOG_FILES[@]}"; do
        if ! grep -q '^Total experiment duration:' "${LOG_FILE}"; then
            STATUS="FAIL"
        fi
    done

    ELAPSED=$(awk -v ns="$((END_NS - START_NS))" \
        'BEGIN {printf "%.3f", ns/1000000000}')

    echo \
"${SCENARIO},${REP},${RUN_ID},${START_NS},${END_NS},${ELAPSED},${STATUS},${LOG_PREFIX},${STATS_FILE}" \
        >> "${MANIFEST}"

    echo "Status: ${STATUS}"
    echo "Batch wall time: ${ELAPSED} seconds"

    if [[ "${STATUS}" != "OK" ]]; then
        echo "ERROR: Inspect the logs before continuing."
        exit 1
    fi

    sleep "${COOLDOWN}"
}

# =====================================================
# FINAL BENCHMARK
# =====================================================

# Rotate scenario order to reduce execution-order bias
ORDERS=(
    "sequential split_rf split_lr integrated"
    "split_rf split_lr integrated sequential"
    "split_lr integrated sequential split_rf"
)

for REP in 1 2 3; do

    read -ra SCENARIOS <<< "${ORDERS[$((REP-1))]}"

    for SCENARIO in "${SCENARIOS[@]}"; do
        run_batch "${SCENARIO}" "${REP}"
    done

done

echo
echo "=================================================="
echo "FINAL BENCHMARK COMPLETED"
echo "=================================================="

cat "${MANIFEST}"
