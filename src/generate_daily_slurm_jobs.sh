#!/bin/bash
# ==============================================================================
# generate_daily_slurm_jobs.sh
# ------------------------------------------------------------------------------
# Generates and submits one standalone SLURM batch script per day of the month
# (runfcst_day01.slurm ... runfcst_dayNN.slurm) under ./daily_slurm_scripts/.
# Each generated script runs the 4 cycles (00z, 06z, 12z, 18z) for its day.
#
# The generated jobs use --export=NONE, so the repository root detected here
# (SVGHOME, or this script's parent directory) is embedded in them.
# ==============================================================================

YEAR="2026"
MONTH="07"

# Repository root: honour an exported SVGHOME, otherwise this script's parent dir.
if [ -z "${SVGHOME:-}" ]; then
    SVGHOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
if [ ! -f "${SVGHOME}/svg.env" ]; then
    echo "[ERROR] Cannot locate ${SVGHOME}/svg.env; export SVGHOME=<repository root>." >&2
    exit 1
fi

# Leap-year handling for days in month
dayinmonth=(31 28 31 30 31 30 31 31 30 31 30 31)
if (( (YEAR % 400 == 0) || (YEAR % 4 == 0 && YEAR % 100 != 0) )); then
    dayinmonth[1]=29
else
    dayinmonth[1]=28
fi

mn=$((10#$MONTH))
total_days=${dayinmonth[$((mn - 1))]}

SCRIPT_DIR="daily_slurm_scripts"
mkdir -p "${SCRIPT_DIR}"

echo "[GENERATOR] Generating ${total_days} Slurm scripts in '${SCRIPT_DIR}/'..."

for (( day=1; day<=total_days; day++ )); do
    day_str=$(printf "%02d" "$day")
    yyyymmdd="${YEAR}${MONTH}${day_str}"
    script_file="${SCRIPT_DIR}/runfcst_day${day_str}.slurm"

    cat <<EOF > "${script_file}"
#!/bin/bash
#SBATCH --job-name=aida_fcst_${day_str}
#SBATCH --account=epic
#SBATCH --partition=u1-compute
#SBATCH --mem=192G
#SBATCH --nodes=1
#SBATCH --time=3:00:00
#SBATCH --output=log.forecast_day${day_str}_%J.out
#SBATCH --export=NONE

# Repository root (embedded by generate_daily_slurm_jobs.sh). This job uses
# --export=NONE; to override, submit with: sbatch --export=SVGHOME=/path/to/repo <script>
SVGHOME="\${SVGHOME:-${SVGHOME}}"
if [ ! -f "\${SVGHOME}/svg.env" ]; then
    echo "[ERROR] Cannot locate \${SVGHOME}/svg.env" >&2
    exit 1
fi
export SVGHOME
echo "[INFO] SVGHOME=\${SVGHOME}"
# shellcheck source=/dev/null
source "\${SVGHOME}/svg.env"
cd "\${SVGHOME}/src" || exit 1

gnn_chpt=checkpoints/aida_gnn.pt

# Fixed date execution parameters
YEAR="${YEAR}"
MONTH="${MONTH}"
DAY="${day_str}"
YYYYMMDD="${yyyymmdd}"
STEPS=20        # 20 steps x 6h = 120h (5-day forecast)
MAX_JOBS=4      # Number of concurrent forecast rollouts via GNU xargs
echo "[ROLLOUT] \${YEAR}-\${MONTH}-\${DAY}"

WORKDIR="tmp_job_dispatch_day${day_str}_\${SLURM_JOB_ID:-manual}"
mkdir -p "\${WORKDIR}"
CMD_FILE="\${WORKDIR}/forecast_commands.txt"
rm -f "\${CMD_FILE}"

# Run one forecast initialised at X0 = <yyyymmdd> <cycle_hour>Z.
# Input is [X(X0 - 6h), X(X0)]; output goes to output/<yyyymmdd>/t<cycle_hour>z/
# with fLLL = lead time in hours since X0.
run_single_forecast() {
    local yyyymmdd=\$1
    local cycle_hour=\$2
    local gnn_ckpt=\$3
    local forecast_steps=\$4

    base="\${yyyymmdd:0:4}-\${yyyymmdd:4:2}-\${yyyymmdd:6:2} \${cycle_hour}:00 UTC"

    # Previous state: X0 - 6 hours
    prev_date=\$(date -u -d "\$base - 6 hours" "+%Y%m%d")
    prev_hour=\$(date -u -d "\$base - 6 hours" "+%H")

    # Output directory is named after X0 (the initial time)
    out_dir="output/\${yyyymmdd}/t\${cycle_hour}z"

    prev_file="../data/icosahedral-truth/icosahedral_logstate_m6.\${prev_date}.t\${prev_hour}z.0p25.f000.nc"
    zero_file="../data/icosahedral-truth/icosahedral_logstate_m6.\${yyyymmdd}.t\${cycle_hour}z.0p25.f000.nc"

    if [ -f "\${prev_file}" ] && [ -f "\${zero_file}" ]; then
      if [ ! -d "\${out_dir}" ]; then
        mkdir -p "\${out_dir}"
        out_pattern="\${out_dir}/fcst.0p25.f{lead:03d}.nc"

        python scripts/run_aida_forecast.py \\
          -e ../graph/graph-grid/icosahedral_edge_index_m6.pt \\
          -k "\${gnn_ckpt}" \\
          -s "\${forecast_steps}" \\
          -m "\${prev_file}" \\
          -z "\${zero_file}" \\
          -o "\${out_pattern}"
      fi
    fi
}

export -f run_single_forecast

# Add 4 fixed cycles for Day ${day_str}
for hour in 00 06 12 18
do
    echo "run_single_forecast \${YYYYMMDD} \${hour} \${gnn_chpt} \${STEPS}" >> "\${CMD_FILE}"
done

TOTAL_JOBS=\$(wc -l < "\${CMD_FILE}")
echo "=============================================================================="
echo " STARTING PARALLEL FORECAST ROLLOUT FOR DAY ${day_str} (\${YYYYMMDD})"
echo " Total Initializations : \${TOTAL_JOBS} cycles"
echo " Concurrent Workers    : \${MAX_JOBS} GNU xargs processes"
echo " Target Output Pattern : output/\${YYYYMMDD}/tHHz/fcst.0p25.fLLL.nc (HH = X0 hour, LLL = hours since X0)"
echo "=============================================================================="

set -x

time xargs -a "\${CMD_FILE}" -P "\${MAX_JOBS}" -L 1 bash -c '"\$@"' _

set +x
cd "\${SVGHOME}/src" || exit 1
rm -rf "\${WORKDIR}"
echo "[SUCCESS] Forecast rollout for Day ${day_str} (\${YYYYMMDD}) completed!"
EOF

    sbatch "${script_file}"
done

echo "[SUCCESS] Generated ${total_days} Slurm scripts under '${SCRIPT_DIR}/'."
