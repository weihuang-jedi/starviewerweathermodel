#!/bin/bash
# NOTE: submit this job (sbatch) from inside the repository, e.g. from <repo>/src;
# the repository root is located by searching upward from the submit directory.
#SBATCH --job-name=aida_forecast
#SBATCH --account=epic
#SBATCH --gres=gpu:h100:1
#SBATCH --qos=gpuwf
#SBATCH --partition=u1-h100
##SBATCH --partition=u1-compute
#SBATCH --mem=128G
#SBATCH --nodes=1
#SBATCH --time=00:05:00
#SBATCH --output=log.forecast_%J.out
#SBATCH --export=ALL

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

# Rolling checkpoint written by train_aida_surrogate.py (paths.checkpoint_path)
gnn_chpt=checkpoints/aida_gnn.pt

# X0 = initial (analysis) time of the forecast. The model input is
# [X(X0 - 6h), X(X0)]; outputs go to output/<X0 YYYYMMDD>/t<X0 HH>z/ and
# fLLL in the file name is the lead time in hours since X0 (valid time X0 + LLL h).
init_date=20260101   # X0 date (YYYYMMDD)
init_hour=12         # X0 hour (HH)
rollout_steps=20
res="0p25"

# Add UTC to prevent timezone offset interference
base="${init_date:0:4}-${init_date:4:2}-${init_date:6:2} ${init_hour}:00 UTC"

# Previous state: X0 - 6 hours
m06h_date=$(date -u -d "$base - 6 hours" "+%Y%m%d")
m06h_hour=$(date -u -d "$base - 6 hours" "+%H")

output_dir="output/${init_date}/t${init_hour}z"
truth_dir="../data/icosahedral-truth"
m06h_file="${truth_dir}/icosahedral_logstate_m6.${m06h_date}.t${m06h_hour}z.${res}.f000.nc"
zero_file="${truth_dir}/icosahedral_logstate_m6.${init_date}.t${init_hour}z.${res}.f000.nc"

set -x

# rollout forecast
time \
python scripts/run_aida_forecast.py \
  -e ../graph/graph-grid/icosahedral_edge_index_m6.pt \
  -k "${gnn_chpt}" \
  -s "${rollout_steps}" \
  -m "${m06h_file}" \
  -z "${zero_file}" \
  -o "${output_dir}/fcst.${res}.f{lead:03d}.nc"
