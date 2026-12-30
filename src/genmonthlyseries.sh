#!/bin/bash
# NOTE: submit this job (sbatch) from inside the repository, e.g. from <repo>/src;
# the repository root is located by searching upward from the submit directory.
#SBATCH --job-name=aida_stats
#SBATCH --account=epic
#SBATCH --partition=u1-compute
#SBATCH --mem=128G
#SBATCH --nodes=1
#SBATCH --time=03:45:00
#SBATCH --output=log.stats_%J.out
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

script=utils/plot_monthly_mean_verification.py
if [ ! -f "${script}" ]; then
  echo "[ERROR] ${SVGHOME}/src/${script} is not in this repository; monthly-mean plots are unavailable." >&2
  echo "        For per-cycle lead-time verification use utils/run_monthly_verification.sh instead." >&2
  exit 1
fi

set -x

yyyymm=202607

time python "${script}" \
  --fcst_dir "output-${yyyymm}" \
  --truth_dir ../data/icosahedral-truth \
  --out_dir "plots_monthly_mean/${yyyymm}"
