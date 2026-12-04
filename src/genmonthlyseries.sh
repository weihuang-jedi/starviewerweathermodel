#!/bin/bash
#SBATCH --job-name=aida_stats
#SBATCH --account=epic
#SBATCH --partition=u1-compute
#SBATCH --mem=128G
#SBATCH --nodes=1
#SBATCH --time=03:45:00
#SBATCH --output=log.stats_%J.out
#SBATCH --export=NONE

# SVGHOME=/scratch4/NAGAPE/epic/Wei.Huang/src/starviewerweathermodel
SVGHOME=/scratch5/purged/Wei.Huang/src/starviewerweathermodel
# shellcheck source=/dev/null
source "${SVGHOME}/svg.env"
cd "${SVGHOME}/src" || exit 1

set -x

yyyymm=202607

time python utils/plot_monthly_mean_verification.py \
  --fcst_dir "output-${yyyymm}" \
  --truth_dir ../data/icosahedral-truth \
  --out_dir "plots_monthly_mean/${yyyymm}"

