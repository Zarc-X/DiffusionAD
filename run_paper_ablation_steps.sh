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

TARGET="${1:-all}"
CLASS_SET="${2:-carpet,screw,transistor}"

run_one() {
    local cfg="$1"
    local tag="$2"
    echo "============================================================"
    echo "[$(date '+%F %T')] Running ${tag}: ${cfg} (classes: ${CLASS_SET})"
    echo "============================================================"
    "${PYTHON_BIN}" train_mamba_recon.py --config "${cfg}" --class-set "${CLASS_SET}"
}

case "${TARGET}" in
    a|A|stepA)
        run_one "args/args_paper_stepA_fdngd_mrfa_3cls.json" "Step A (FD-NGD + MRFA-Head)"
        ;;
    b|B|stepB)
        run_one "args/args_paper_stepB_fdngd_dpr_mrfa_3cls.json" "Step B (FD-NGD + DPR-Pyramid + MRFA-Head)"
        ;;
    all)
        run_one "args/args_paper_stepA_fdngd_mrfa_3cls.json" "Step A (FD-NGD + MRFA-Head)"
        run_one "args/args_paper_stepB_fdngd_dpr_mrfa_3cls.json" "Step B (FD-NGD + DPR-Pyramid + MRFA-Head)"
        ;;
    *)
        echo "Usage: bash run_paper_ablation_steps.sh [all|A|B] [optional_comma_class_set]"
        exit 1
        ;;
esac

echo "============================================================"
echo "[$(date '+%F %T')] Paper Ablation Summary:"
"${PYTHON_BIN}" compare_paper_ablation.py
