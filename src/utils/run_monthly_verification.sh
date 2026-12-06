#!/usr/bin/env bash
# ==============================================================================
# run_monthly_verification.sh
# ------------------------------------------------------------------------------
# Runs plot_forecast_leadtime_series.py for every 6-hourly cycle (00, 06, 12,
# 18Z) of a month, in parallel across MAX_JOBS CPU workers.
#
# Forecast directories follow output/<YYYYMMDD>/t<HH>z, named after the
# forecast initial time X0; plots go to ${OUT_DIR}/<YYYYMMDD>/t<HH>z.
# Cycles without a forecast directory are skipped.
# ==============================================================================

# All relative paths below are relative to src/.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

YEAR="2026"
MONTH="01"
DAYS_IN_MONTH=31
MAX_JOBS=8  # Number of concurrent jobs

FCST_DIR="output"
TRUTH_DIR="../data/icosahedral-truth"
OUT_DIR="plots_monthly_verification"

mkdir -p "${OUT_DIR}"
LIST_FILE="${OUT_DIR}/inits_list.txt"
rm -f "${LIST_FILE}"

echo "[GENERATOR] Building initialization list for ${YEAR}-${MONTH} (00, 06, 12, 18Z)..."

# One cycle per line, as <YYYYMMDD>/t<HH>z (the forecast directory suffix)
for day in $(seq -w 1 "${DAYS_IN_MONTH}"); do
    for hour in "00" "06" "12" "18"; do
        cycle="${YEAR}${MONTH}${day}/t${hour}z"
        if [ -d "${FCST_DIR}/${cycle}" ]; then
            echo "${cycle}" >> "${LIST_FILE}"
        else
            echo "[SKIP] No forecast directory ${FCST_DIR}/${cycle}"
        fi
    done
done

if [ ! -s "${LIST_FILE}" ]; then
    echo "[ERROR] No forecast directories found under ${FCST_DIR}/ for ${YEAR}-${MONTH}." >&2
    exit 1
fi

TOTAL_CYCLES=$(wc -l < "${LIST_FILE}")
echo "[INFO] Total Initialization Cycles to Evaluate: ${TOTAL_CYCLES}"
echo "[INFO] Launching parallel verification using GNU xargs with ${MAX_JOBS} concurrent workers..."
echo "=============================================================================="

# GNU xargs parallel execution engine: one cycle per line, substituted via -I {}
xargs -P "${MAX_JOBS}" -I {} python3 utils/plot_forecast_leadtime_series.py \
    --fcst_dir "${FCST_DIR}/{}" \
    --truth_dir "${TRUTH_DIR}" \
    --out_dir "${OUT_DIR}/{}" < "${LIST_FILE}"

echo "=============================================================================="
echo "[SUCCESS] Monthly verification complete! All plots stored in '${OUT_DIR}/'."
