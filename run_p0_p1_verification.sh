#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${OMP_NUM_THREADS:-}" || ! "${OMP_NUM_THREADS}" =~ ^[1-9][0-9]*$ ]]; then
    export OMP_NUM_THREADS=4
fi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

DEFAULT_PYTHON="/root/miniconda3/envs/difflow/bin/python"
if [[ -x "${DEFAULT_PYTHON}" ]]; then
    PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
else
    PYTHON_BIN="${PYTHON_BIN:-python}"
fi

CLASSES="${1:-carpet,grid,screw,transistor,pcb1,chewinggum}"

echo "============================================================"
echo "[$(date '+%F %T')] Starting P0 Audit + P1 Spectral Gain Verification"
echo "Classes: ${CLASSES}"
echo "============================================================"

"${PYTHON_BIN}" verify_p0_p1_spectral_gain.py --classes "${CLASSES}"
