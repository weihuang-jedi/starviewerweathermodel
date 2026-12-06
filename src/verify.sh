#!/bin/bash
# ==============================================================================
# LEGACY SCRIPT -- not part of this repository's pipeline.
# Written for the separate starviewerdataassimilation repository (its aida/
# directory, M4 1p00 analyses). Kept for reference only. It needs:
#   AIDA_DA_DIR        path to starviewerdataassimilation/aida
#                      (its parent must contain that repository's svg.env)
#   REGULAR_TRUTH_DIR  directory holding gfs.<YYYYMMDD>.t<HH>z.1p00.f000.nc
# ==============================================================================

: "${AIDA_DA_DIR:?Set AIDA_DA_DIR to the starviewerdataassimilation/aida directory}"
: "${REGULAR_TRUTH_DIR:?Set REGULAR_TRUTH_DIR to the regular-grid GFS truth directory}"

set -x

# python scripts/verify_aida_forecast.py -f forecasts/aida_24h_terrain_forecast.20240730.nc

# exit 1

# 1. Change to working directory
cd "${AIDA_DA_DIR}" || exit 1

# 2. Activate Conda environment
# shellcheck source=/dev/null
source "${AIDA_DA_DIR}/../svg.env"

yyyymmdd=20250106
analhour=06

icosahedral_analysis="output/global_icosahedral_m4.${yyyymmdd}.t${analhour}z.1p00.anal.nc"
gridanalysis="output/reconstructed_aida_analysis_${yyyymmdd}.t${analhour}z.1p00.nc"
truth_file="${REGULAR_TRUTH_DIR}/gfs.${yyyymmdd}.t${analhour}z.1p00.f000.nc"

if [ ! -f "${gridanalysis}" ]; then
   python icosahedral2regular.py \
      -i "${icosahedral_analysis}" \
      -o "${gridanalysis}" \
      -g "${truth_file}" \
      -r 1.0
fi

#python plot_3dvar_matrix.py \
#   --input ${gridanalysis} \
#   --output aida_increment_matrix_${yyyymmdd}T${analhour}.png

python validate_reconstruction.py \
   -i "${gridanalysis}" \
   -r "${truth_file}" \
   -o "output/verification_levels.t${analhour}z.csv"

python utils/plot_vertical_profiles.py \
   -i "output/verification_levels.t${analhour}z.csv" \
   -o output/plots/profiles

exit 0
