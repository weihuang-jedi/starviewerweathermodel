#!/bin/bash
# NOTE: submit this job (sbatch) from inside the repository, e.g. from <repo>/src;
# the repository root is located by searching upward from the submit directory.
#SBATCH --job-name=aida_forecast
#SBATCH --account=epic
#SBATCH --partition=u1-compute
#SBATCH --mem=192G
#SBATCH --nodes=1
#SBATCH --time=6:00:00
#SBATCH --output=log.forecast_%J.out
#SBATCH --export=NONE

# Locate the repository root (the directory containing svg.env) by searching
# upward from the Slurm submit directory (set even with --export=NONE), or from
# this script's directory when run directly. The repository found this way wins
# over an inherited SVGHOME; an exported SVGHOME is only a fallback.
svg_find_root() {
  local d="$1"
  while [ -n "${d}" ] && [ "${d}" != "/" ] && [ "${d}" != "." ]; do
    if [ -f "${d}/svg.env" ]; then
      echo "${d}"
      return 0
    fi
    d="$(dirname "${d}")"
  done
  return 1
}
svg_start_dir="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if svg_found="$(svg_find_root "${svg_start_dir}")"; then
  if [ -n "${SVGHOME:-}" ] && [ "$(cd "${SVGHOME}" 2>/dev/null && pwd)" != "${svg_found}" ]; then
    echo "[WARNING] Inherited SVGHOME=${SVGHOME} differs from the repository containing ${svg_start_dir}; using ${svg_found}." >&2
  fi
  SVGHOME="${svg_found}"
elif [ -z "${SVGHOME:-}" ] || [ ! -f "${SVGHOME}/svg.env" ]; then
  echo "[ERROR] Cannot locate svg.env from ${svg_start_dir}; submit this job from inside the repository." >&2
  exit 1
fi
export SVGHOME
echo "[INFO] SVGHOME=${SVGHOME}"
# shellcheck source=/dev/null
source "${SVGHOME}/svg.env"
cd "${SVGHOME}/src" || exit 1

gnn_chpt=checkpoints/aida_gnn.pt

# Define execution parameters
YEAR="2026"
MONTH="01"
STEPS=20        # 20 steps x 6h = 120h (5-day forecast)
MAX_JOBS=4      # number of concurrent forecast rollouts via GNU xargs

# Create temporary work dir for command dispatch
WORKDIR="tmp_job_dispatch_${SLURM_JOB_ID:-manual}"
mkdir -p "${WORKDIR}"
CMD_FILE="${WORKDIR}/forecast_commands.txt"
rm -f "${CMD_FILE}"

echo "[ROLLOUT] Generating monthly forecast commands for ${YEAR}-${MONTH} (00, 06, 12, 18z)..."

# Run one forecast initialised at X0 = <yyyymmdd> <cycle_hour>Z.
# Input is [X(X0 - 6h), X(X0)]; output goes to output/<yyyymmdd>/t<cycle_hour>z/
# with fLLL = lead time in hours since X0.
run_single_forecast() {
    local yyyymmdd=$1
    local cycle_hour=$2
    local gnn_ckpt=$3
    local forecast_steps=$4

    # Add UTC to prevent timezone offset interference
    base="${yyyymmdd:0:4}-${yyyymmdd:4:2}-${yyyymmdd:6:2} ${cycle_hour}:00 UTC"

    # Previous state: X0 - 6 hours
    prev_date=$(date -u -d "$base - 6 hours" "+%Y%m%d")
    prev_hour=$(date -u -d "$base - 6 hours" "+%H")

    # Output directory is named after X0 (the initial time)
    out_dir="output/${yyyymmdd}/t${cycle_hour}z"

    prev_file="../data/icosahedral-truth/icosahedral_logstate_m6.${prev_date}.t${prev_hour}z.0p25.f000.nc"
    zero_file="../data/icosahedral-truth/icosahedral_logstate_m6.${yyyymmdd}.t${cycle_hour}z.0p25.f000.nc"

    # Verify initial analysis condition files exist before dispatching
    if [ -f "${prev_file}" ] && [ -f "${zero_file}" ]; then
      # Check if out_dir is already created.
      if [ ! -d "${out_dir}" ]; then
        mkdir -p "${out_dir}"
        out_pattern="${out_dir}/fcst.0p25.f{lead:03d}.nc"

        python scripts/run_aida_forecast.py \
          -e ../graph/graph-grid/icosahedral_edge_index_m6.pt \
          -k "${gnn_ckpt}" \
          -s "${forecast_steps}" \
          -m "${prev_file}" \
          -z "${zero_file}" \
          -o "${out_pattern}"
      fi
    fi
}

export -f run_single_forecast

dayinmonth=(31 28 31 30 31 30 31 31 30 31 30 31)
if (( (YEAR % 400 == 0) || (YEAR % 4 == 0 && YEAR % 100 != 0) )); then
    dayinmonth[1]=29
else
    dayinmonth[1]=28
fi

# Build initial command queue for all cycles in the month
mn=$((10#$MONTH))
day=1
while [ "$day" -le "${dayinmonth[mn - 1]}" ]
do
    yyyymmdd=$(printf "%s%s%02d" "${YEAR}" "${MONTH}" "${day}")

    for hour in 00 06 12 18
    do
        echo "run_single_forecast ${yyyymmdd} ${hour} ${gnn_chpt} ${STEPS}" >> "${CMD_FILE}"
    done
    day=$(( day + 1 ))
done

TOTAL_JOBS=$(wc -l < "${CMD_FILE}")
echo "=============================================================================="
echo " STARTING PARALLEL MONTHLY FORECAST ROLLOUT ENGINE"
echo " Total Initializations : ${TOTAL_JOBS} cycles"
echo " Concurrent Workers    : ${MAX_JOBS} GNU xargs processes"
echo " Target Output Pattern : output/<X0 YYYYMMDD>/t<X0 HH>z/fcst.0p25.f<lead hours since X0>.nc"
echo "=============================================================================="

set -x

# Execute MAX_JOBS rollouts concurrently using GNU xargs
time xargs -a "${CMD_FILE}" -P "${MAX_JOBS}" -L 1 bash -c '"$@"' _

set +x
cd "${SVGHOME}/src" || exit 1
rm -rf "${WORKDIR}"
echo "[SUCCESS] All monthly forecast rollouts completed!"
