#!/usr/bin/env bash

set -uo pipefail

RESULTS="results/resource_tuning"
LOGS="${RESULTS}/logs"
STATS="${RESULTS}/stats"
MANIFEST="${RESULTS}/manifest.csv"
SELECTION="${RESULTS}/selection.txt"
RUNNER_LOG="${RESULTS}/runner.log"

REPETITIONS=3
COOLDOWN=10

mkdir -p "${LOGS}" "${STATS}"

# -----------------------------------------------------
# Prevent accidental overwrite
# -----------------------------------------------------

if [[ -f "${MANIFEST}" ]]; then
    echo "ERROR: ${MANIFEST} already exists."
    echo "Move or delete results/resource_tuning before starting again."
    exit 1
fi

# Save runner output as well as displaying it.
exec > >(tee -a "${RUNNER_LOG}") 2>&1


# -----------------------------------------------------
# PRE-FLIGHT CHECKS
# -----------------------------------------------------

echo "Checking experiment environment..."

for CONTAINER in spark-master spark-worker1 spark-worker2; do
    if [[ "$(sudo docker inspect -f '{{.State.Running}}' \
        "${CONTAINER}" 2>/dev/null)" != "true" ]]; then

        echo "ERROR: ${CONTAINER} is not running."
        exit 1
    fi
done

if ! sudo docker exec spark-master \
    test -f /tmp/final_project.py; then

    echo "ERROR: /tmp/final_project.py is missing."
    exit 1
fi

if command -v powerprofilesctl >/dev/null 2>&1; then
    POWER_PROFILE=$(powerprofilesctl get)

    if [[ "${POWER_PROFILE}" != "performance" ]]; then
        echo "ERROR: power profile is '${POWER_PROFILE}', not 'performance'."
        exit 1
    fi
fi

echo "Environment OK."


# -----------------------------------------------------
# MANIFEST
# -----------------------------------------------------

echo \
"stage,run_id,rep,memory,executor_cores,total_cores,shuffle,wall_seconds,status,log_file,stats_file" \
> "${MANIFEST}"


# -----------------------------------------------------
# RESOURCE MONITORING
# -----------------------------------------------------

STATS_PID=""

stop_stats() {
    if [[ -n "${STATS_PID}" ]] &&
       kill -0 "${STATS_PID}" 2>/dev/null; then

        kill "${STATS_PID}" 2>/dev/null || true
        wait "${STATS_PID}" 2>/dev/null || true
    fi

    STATS_PID=""
}

trap stop_stats EXIT INT TERM


# -----------------------------------------------------
# RUN ONE EXPERIMENT
# -----------------------------------------------------

run_one() {

    local STAGE="$1"
    local REP="$2"
    local MEMORY="$3"
    local EXECUTOR_CORES="$4"
    local TOTAL_CORES="$5"
    local SHUFFLE="$6"

    local RUN_ID
    RUN_ID="${STAGE}_mem${MEMORY}_cores${TOTAL_CORES}_shuffle${SHUFFLE}_rep${REP}"

    local LOG_FILE="${LOGS}/${RUN_ID}.txt"
    local STATS_FILE="${STATS}/${RUN_ID}_stats.txt"

    echo
    echo "=================================================="
    echo "${RUN_ID}"
    echo "Stage:           ${STAGE}"
    echo "Memory:          ${MEMORY}"
    echo "Executor cores:  ${EXECUTOR_CORES}"
    echo "Total cores:     ${TOTAL_CORES}"
    echo "Shuffle:         ${SHUFFLE}"
    echo "=================================================="

    (
        while true; do

            date '+%Y-%m-%d %H:%M:%S'

            sudo docker stats --no-stream \
                --format 'table {{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}' \
                spark-master spark-worker1 spark-worker2

            sleep 1

        done

    ) > "${STATS_FILE}" 2>&1 &

    STATS_PID=$!

    local START_NS
    local END_NS
    local ELAPSED
    local STATUS

    START_NS=$(date +%s%N)

    if sudo docker exec spark-master \
        /opt/spark/bin/spark-submit \
        --master spark://spark-master:7077 \
        --executor-memory "${MEMORY}" \
        --executor-cores "${EXECUTOR_CORES}" \
        --total-executor-cores "${TOTAL_CORES}" \
        --conf "spark.sql.shuffle.partitions=${SHUFFLE}" \
        --conf "spark.sql.adaptive.enabled=false" \
        /tmp/final_project.py sequential \
        > "${LOG_FILE}" 2>&1
    then
        STATUS="OK"
    else
        STATUS="FAIL"
    fi

    END_NS=$(date +%s%N)

    stop_stats

    ELAPSED=$(awk \
        "BEGIN {printf \"%.3f\", (${END_NS}-${START_NS})/1000000000}")

    echo \
"${STAGE},${RUN_ID},${REP},${MEMORY},${EXECUTOR_CORES},${TOTAL_CORES},${SHUFFLE},${ELAPSED},${STATUS},${LOG_FILE},${STATS_FILE}" \
    >> "${MANIFEST}"

    echo "Status: ${STATUS}"
    echo "External wall time: ${ELAPSED} s"

    sleep "${COOLDOWN}"
}


# -----------------------------------------------------
# SELECT BEST MEMORY
# -----------------------------------------------------

select_best_memory() {

    python3 - "${MANIFEST}" <<'PY'
import csv
import statistics
import sys

manifest = sys.argv[1]
values = {}

with open(manifest, newline="") as f:
    for row in csv.DictReader(f):
        if row["stage"] != "memory" or row["status"] != "OK":
            continue

        values.setdefault(row["memory"], []).append(
            float(row["wall_seconds"])
        )

if not values:
    raise SystemExit("No successful memory experiments.")

for memory, times in sorted(values.items()):
    print(
        f"{memory}: "
        f"{statistics.mean(times):.3f} s mean "
        f"({len(times)} runs)",
        file=sys.stderr
    )

best = min(
    values,
    key=lambda m: statistics.mean(values[m])
)

print(best)
PY
}


# -----------------------------------------------------
# SELECT BEST CPU CONFIGURATION
# -----------------------------------------------------

select_best_cores() {

    local MEMORY="$1"

    python3 - "${MANIFEST}" "${MEMORY}" <<'PY'
import csv
import statistics
import sys

manifest = sys.argv[1]
memory = sys.argv[2]

values = {}

with open(manifest, newline="") as f:
    for row in csv.DictReader(f):

        if row["status"] != "OK":
            continue

        if row["memory"] != memory:
            continue

        if row["shuffle"] != "200":
            continue

        cores = int(row["total_cores"])

        if cores not in (2, 4):
            continue

        values.setdefault(cores, []).append(
            float(row["wall_seconds"])
        )

if 2 not in values or 4 not in values:
    raise SystemExit(
        "Missing successful 2-core or 4-core measurements."
    )

for cores, times in sorted(values.items()):
    print(
        f"{cores} cores: "
        f"{statistics.mean(times):.3f} s mean "
        f"({len(times)} runs)",
        file=sys.stderr
    )

best = min(
    values,
    key=lambda c: statistics.mean(values[c])
)

print(best)
PY
}


# -----------------------------------------------------
# SELECT BEST SHUFFLE
# -----------------------------------------------------

select_best_shuffle() {

    local MEMORY="$1"
    local TOTAL_CORES="$2"

    python3 - "${MANIFEST}" "${MEMORY}" "${TOTAL_CORES}" <<'PY'
import csv
import statistics
import sys

manifest = sys.argv[1]
memory = sys.argv[2]
cores = int(sys.argv[3])

values = {}

with open(manifest, newline="") as f:
    for row in csv.DictReader(f):

        if row["status"] != "OK":
            continue

        if row["memory"] != memory:
            continue

        if int(row["total_cores"]) != cores:
            continue

        shuffle = int(row["shuffle"])

        if shuffle not in (2, 4, 8, 200):
            continue

        values.setdefault(shuffle, []).append(
            float(row["wall_seconds"])
        )

for shuffle, times in sorted(values.items()):
    print(
        f"shuffle={shuffle}: "
        f"{statistics.mean(times):.3f} s mean "
        f"({len(times)} runs)",
        file=sys.stderr
    )

best = min(
    values,
    key=lambda s: statistics.mean(values[s])
)

print(best)
PY
}


# =====================================================
# WARM-UP
# =====================================================

echo
echo "=================================================="
echo "UNRECORDED WARM-UP"
echo "=================================================="

if ! sudo docker exec spark-master \
    /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    --executor-memory 1g \
    --executor-cores 1 \
    --total-executor-cores 2 \
    --conf spark.sql.shuffle.partitions=4 \
    --conf spark.sql.adaptive.enabled=false \
    /tmp/final_project.py sequential \
    > /dev/null 2>&1
then
    echo "ERROR: warm-up failed."
    exit 1
fi

echo "Warm-up completed."
sleep 20


# =====================================================
# STAGE 1 — MEMORY
# =====================================================

echo
echo "##################################################"
echo "STAGE 1: EXECUTOR MEMORY"
echo "##################################################"

# Rotate order between repetitions to reduce order bias.
MEMORY_ORDERS=(
    "512m 1g 2g"
    "1g 2g 512m"
    "2g 512m 1g"
)

for REP in 1 2 3; do

    read -ra MEMORIES <<< "${MEMORY_ORDERS[$((REP-1))]}"

    for MEMORY in "${MEMORIES[@]}"; do

        run_one \
            "memory" \
            "${REP}" \
            "${MEMORY}" \
            1 \
            2 \
            200

    done
done


echo
echo "Memory averages:"

BEST_MEMORY=$(select_best_memory)

echo
echo "Selected memory: ${BEST_MEMORY}"


# =====================================================
# STAGE 2 — CPU CORES
# =====================================================

echo
echo "##################################################"
echo "STAGE 2: CPU CORES"
echo "##################################################"

# 2-core measurements already exist from the
# selected memory configuration in Stage 1.
#
# Only the new 4-core configuration must be run.

for REP in $(seq 1 "${REPETITIONS}"); do

    run_one \
        "cores" \
        "${REP}" \
        "${BEST_MEMORY}" \
        2 \
        4 \
        200

done


echo
echo "CPU averages:"

BEST_CORES=$(select_best_cores "${BEST_MEMORY}")

if [[ "${BEST_CORES}" == "2" ]]; then
    BEST_EXECUTOR_CORES=1
else
    BEST_EXECUTOR_CORES=2
fi

echo
echo "Selected total cores: ${BEST_CORES}"


# =====================================================
# STAGE 3 — SHUFFLE PARTITIONS
# =====================================================

echo
echo "##################################################"
echo "STAGE 3: SHUFFLE PARTITIONS"
echo "##################################################"

# shuffle=200 reference already exists from
# Stage 1 or Stage 2 depending on selected cores.

SHUFFLE_ORDERS=(
    "2 4 8"
    "4 8 2"
    "8 2 4"
)

for REP in 1 2 3; do

    read -ra SHUFFLES <<< "${SHUFFLE_ORDERS[$((REP-1))]}"

    for SHUFFLE in "${SHUFFLES[@]}"; do

        run_one \
            "shuffle" \
            "${REP}" \
            "${BEST_MEMORY}" \
            "${BEST_EXECUTOR_CORES}" \
            "${BEST_CORES}" \
            "${SHUFFLE}"

    done
done


echo
echo "Shuffle averages:"

BEST_SHUFFLE=$(
    select_best_shuffle \
        "${BEST_MEMORY}" \
        "${BEST_CORES}"
)


# =====================================================
# FINAL SELECTION
# =====================================================

{
    echo "RESOURCE TUNING RESULT"
    echo
    echo "Executor memory: ${BEST_MEMORY}"
    echo "Total executor cores: ${BEST_CORES}"
    echo "Executor cores: ${BEST_EXECUTOR_CORES}"
    echo "Shuffle partitions: ${BEST_SHUFFLE}"
    echo "DataFrame partitions: 4"
    echo "AQE: disabled"
} > "${SELECTION}"


echo
echo "=================================================="
echo "RESOURCE TUNING COMPLETED"
echo "=================================================="
echo
cat "${SELECTION}"

echo
echo "Manifest:"
echo "${MANIFEST}"

echo
echo "Failed runs:"
grep ',FAIL,' "${MANIFEST}" || echo "None"
