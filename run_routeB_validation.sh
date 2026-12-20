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

CFG="args/args_routeB_clean_dprplus_smrfa_4cls.json"
CLASS_SET="${1:-carpet,screw,transistor,pcb1}"

echo "============================================================"
echo "[$(date '+%F %T')] [Step 1/3] Training Route B (Clean-UNet + Unclipped DPR+ + Spatial-Anchored MRFA)"
echo "Config : ${CFG}"
echo "Classes: ${CLASS_SET}"
echo "============================================================"
"${PYTHON_BIN}" train_mamba_recon.py --config "${CFG}" --class-set "${CLASS_SET}"

echo "============================================================"
echo "[$(date '+%F %T')] [Step 2/3] Running Deterministic PRO Evaluation (seed=42, eta=0)"
echo "============================================================"
"${PYTHON_BIN}" eval_selectable.py \
    --config "${CFG}" \
    --class-set "${CLASS_SET}" \
    --checkpoint-type best \
    --seed 42 \
    --output-tag pro_eval \
    --no-vis

echo "============================================================"
echo "[$(date '+%F %T')] [Step 3/3] Running Post-Training Closed-Form CF-NGD Calibration & Global Summary"
echo "============================================================"
"${PYTHON_BIN}" eval_routeB_posthoc_cfngd.py --config "${CFG}" --classes "${CLASS_SET}"
"${PYTHON_BIN}" compare_review_experiments.py --classes "${CLASS_SET}"
