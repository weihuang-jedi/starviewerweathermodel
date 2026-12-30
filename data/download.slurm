#!/bin/bash
# NOTE: submit this job (sbatch) from inside the repository, e.g. from <repo>/data;
# the repository root is located by searching upward from the submit directory.
#SBATCH --job-name=nnja-obs
#SBATCH --partition=u1-service
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --account=epic
#SBATCH --output=log.fetch_%j.out
#
# Usage: sbatch download.slurm [YEAR] [OUTPUT_DIR]
#   YEAR        year to fetch (default: $YEAR or 2024)
#   OUTPUT_DIR  output directory (default: $OUTPUT_DIR or $AIDA_OBS_DIR from svg.env)
# NOTE: fetch_all_nnja_data.py writes SYNTHETIC observation values (the BUFR
# files are downloaded but not decoded); see the script docstring.

set -x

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
cd "${SVGHOME}/data" || exit 1

YEAR="${1:-${YEAR:-2024}}"
OUTPUT_DIR="${2:-${OUTPUT_DIR:-${AIDA_OBS_DIR}}}"

#python fetch_nnja_obs.py
#python fetch_nnja_amsua_iasi_obs.py
#python fetch_nnja_amsua_iasi_hms.py
#python fetch_conv_amsua_iasi_hms_atms.py
#python fetch_conv_amsua_iasi_hms_atms_cris.py
#python fetch_conv_amsua_iasi_hms_atms_cris_seviri.py
#python fetch_conv_amsua_iasi_hms_atms_cris_seviri_gsrasr.py
#python fetch_conv_amsua_iasi_hms_atms_cris_seviri_gsrasr_gsrcsr.py
python fetch_all_nnja_data.py --year "${YEAR}" --output_dir "${OUTPUT_DIR}"
