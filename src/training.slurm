#!/bin/bash
# NOTE: submit this job (sbatch) from inside the repository, e.g. from <repo>/src;
# the repository root is located by searching upward from the submit directory.
#SBATCH --job-name=svw_training
#SBATCH --account=epic
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=128G
#SBATCH --nodes=1
#SBATCH --partition=u1-h100
#SBATCH --qos=gpuwf
#SBATCH --time=23:45:00
#SBATCH --output=log.training_%J.out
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

# Archive the previous rolling checkpoint (the file train_aida_surrogate.py
# writes, paths.checkpoint_path) as checkpoints/aida_gnn_<n>.pt.
if [ -f checkpoints/aida_gnn.pt ]; then
   n=0
   while [ -f "checkpoints/aida_gnn_${n}.pt" ]; do
      n=$(( n + 1 ))
   done
   mv checkpoints/aida_gnn.pt "checkpoints/aida_gnn_${n}.pt"
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
#export CUDA_VISIBLE_DEVICES=0

set -x

# 1. Train surrogate
time python -u scripts/train_aida_surrogate.py --config configs/config.yaml

exit 0
