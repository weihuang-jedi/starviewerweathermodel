#!/bin/bash
# NOTE: submit this job (sbatch) from inside the repository, e.g. from <repo>/data;
# the repository root is located by searching upward from the submit directory.
#SBATCH --job-name=re_check_data
#SBATCH --partition=u1-compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --account=epic
#SBATCH --output=log.re_check_%j.out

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

rm -rf icosahedral-grid

# 1. Re-run batch interpolation over all regular terrain-following NetCDF files
python interpolate_to_logstate_icosahedral.py \
  --input_dir terrain-regular-grid \
  --output_dir icosahedral-grid \
  -m ../graph/graph-grid/global_icosahedral_mesh_m6.nc \
  --pattern "*.nc"

# 2. Remove old corrupt Zarr directory
cd "${AIDA_DATA_DIR}" || exit 1
rm -rf icosahedral_logstate.zarr
cd "${SVGHOME}/data" || exit 1

# 3. Pack clean files into Zarr store
python pack_icosahedral_zarr.py \
  -i "icosahedral-grid/icosahedral_logstate_m6.202*.nc" \
  -o "${AIDA_DATA_DIR}/icosahedral_logstate.zarr" \
  -c 32 \
  -l 3

# 4. Verify NaN count across Zarr variables (must all print 0)
python -c "
import os
import xarray as xr, numpy as np
ds = xr.open_zarr(os.path.join(os.environ['AIDA_DATA_DIR'], 'icosahedral_logstate.zarr'))
for v in ds.data_vars:
    n_nan = np.isnan(ds[v].values).sum()
    print(f'{v:25s}: {n_nan} NaNs')
"
