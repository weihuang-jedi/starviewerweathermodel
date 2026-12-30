#!/bin/bash
# Plot AIDA analysis increments (analysis minus background). Run from src/.
#   AIDA_BACKGROUND_FILE  regular-grid background NetCDF, e.g.
#                         .../regular_grid/gfs.20250106.t00z.1p00.f006.nc

: "${AIDA_BACKGROUND_FILE:?Set AIDA_BACKGROUND_FILE to the regular-grid background NetCDF file}"

set -x

#  -b ../data/regular_truth/gfs.20240106.t06z.1p00.f000.nc \

python utils/plot_aida_increments.py \
   -b "${AIDA_BACKGROUND_FILE}" \
   -a output/reconstructed_aida_analysis_20250106.t06z.1p00.nc \
   -idx 10 -o output/plots
