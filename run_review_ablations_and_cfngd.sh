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
CLASS_SET="${2:-carpet,screw,transistor,pcb1}"
# Keep innovation checkpoints intact; automatically release temporary ablation checkpoints
# after deterministic PRO evaluation CSV is verified on disk so 17 GB free disk never overflows.
CLEANUP_ABL_CKPTS="${CLEANUP_ABL_CKPTS:-1}"

is_pro_eval_complete() {
    local arg_num="$1"
    local classes_csv="$2"
    "${PYTHON_BIN}" - "$arg_num" "$classes_csv" <<'PYEOF'
import os, sys, pandas as pd
arg_num, classes_csv = sys.argv[1], sys.argv[2]
req = {c.strip() for c in classes_csv.split(",") if c.strip()}
pro_p = f"outputs_mamba_recon/metrics/ARGS={arg_num}/200_400t_1condition_bestck_pro_eval.csv"
if not os.path.exists(pro_p):
    sys.exit(1)
df = pd.read_csv(pro_p)
done = set(df["classname"].astype(str).tolist())
sys.exit(0 if req.issubset(done) else 1)
PYEOF
}

run_one_exp() {
    local cfg="$1"
    local arg_num="$2"
    local tag="$3"
    local is_ablation="$4"

    echo "============================================================"
    echo "[$(date '+%F %T')] Experiment: ${tag} (${cfg})"
    echo "Classes: ${CLASS_SET}"
    echo "============================================================"

    if is_pro_eval_complete "${arg_num}" "${CLASS_SET}"; then
        echo "[Skip] ${arg_num} already has complete pro_eval.csv for all requested classes."
        return
    fi

    # 1. Train (automatically resumes or skips completed classes)
    "${PYTHON_BIN}" train_mamba_recon.py --config "${cfg}" --class-set "${CLASS_SET}"

    # 2. Deterministic offline evaluation with Pixel-PRO (seed=42, no PNG overhead)
    "${PYTHON_BIN}" eval_selectable.py \
        --config "${cfg}" \
        --class-set "${CLASS_SET}" \
        --checkpoint-type best \
        --seed 42 \
        --output-tag pro_eval \
        --no-vis

    # 3. Optional disk-guard cleanup for intermediate ablation weights after pro_eval.csv is verified
    if [[ "${is_ablation}" == "1" && "${CLEANUP_ABL_CKPTS}" == "1" ]]; then
        if is_pro_eval_complete "${arg_num}" "${CLASS_SET}"; then
            IFS=',' read -r -a cls_arr <<< "${CLASS_SET}"
            for c in "${cls_arr[@]}"; do
                c_trimmed="$(echo "${c}" | xargs)"
                mdir="outputs_mamba_recon/model/diff-params-ARGS=${arg_num}/${c_trimmed}"
                if [[ -d "${mdir}" ]]; then
                    touch "${mdir}/.completed"
                    rm -f "${mdir}/params-best.pt" "${mdir}/params-last.pt" "${mdir}/params-resume.pt"
                fi
            done
            echo "[DiskGuard] Released temporary ablation weights for ${arg_num} (metrics & .completed preserved)."
        fi
    fi
}

case "${TARGET}" in
    innov)
        run_one_exp "args/args_rev_p2_cfngd_4cls.json"         "rev_p2_cfngd_4cls"         "P2-Main (CF-NGD + DPR + MRFA)"       "0"
        run_one_exp "args/args_rev_p2_cfngd_dprplus_4cls.json" "rev_p2_cfngd_dprplus_4cls" "P2-Full (CF-NGD + DPR+ + MRFA)"      "0"
        ;;
    abl)
        run_one_exp "args/args_rev_abl1_no_fdngd_4cls.json"     "rev_abl1_no_fdngd_4cls"     "Abl-1 (w/o FD-NGD)"                 "1"
        run_one_exp "args/args_rev_abl2_dpr_jumponly_4cls.json" "rev_abl2_dpr_jumponly_4cls" "Abl-2 (DPR Jump-Only, w/o L_perc)"  "1"
        run_one_exp "args/args_rev_abl3_dpr_perconly_4cls.json" "rev_abl3_dpr_perconly_4cls" "Abl-3 (DPR L_perc-Only, w/o Jump)"  "1"
        run_one_exp "args/args_rev_abl4_mrfa_equal_4cls.json"   "rev_abl4_mrfa_equal_4cls"   "Abl-4 (MRFA Equal 1/4 Weights)"     "1"
        run_one_exp "args/args_rev_abl5_legacy_head_4cls.json"  "rev_abl5_legacy_head_4cls"  "Abl-5 (Legacy 3x3 OutHead)"         "1"
        run_one_exp "args/args_rev_abl6_rgb_detach_4cls.json"   "rev_abl6_rgb_detach_4cls"   "Abl-6 (Strict RGB Detach)"          "1"
        ;;
    core)
        # Fast high-priority subset: 2 innovations + 3 core DPR/FD interaction ablations (Abl 1-3)
        run_one_exp "args/args_rev_p2_cfngd_4cls.json"          "rev_p2_cfngd_4cls"          "P2-Main (CF-NGD + DPR + MRFA)"      "0"
        run_one_exp "args/args_rev_p2_cfngd_dprplus_4cls.json"  "rev_p2_cfngd_dprplus_4cls"  "P2-Full (CF-NGD + DPR+ + MRFA)"     "0"
        run_one_exp "args/args_rev_abl1_no_fdngd_4cls.json"     "rev_abl1_no_fdngd_4cls"     "Abl-1 (w/o FD-NGD)"                 "1"
        run_one_exp "args/args_rev_abl2_dpr_jumponly_4cls.json" "rev_abl2_dpr_jumponly_4cls" "Abl-2 (DPR Jump-Only, w/o L_perc)"  "1"
        run_one_exp "args/args_rev_abl3_dpr_perconly_4cls.json" "rev_abl3_dpr_perconly_4cls" "Abl-3 (DPR L_perc-Only, w/o Jump)"  "1"
        ;;
    all)
        run_one_exp "args/args_rev_p2_cfngd_4cls.json"          "rev_p2_cfngd_4cls"          "P2-Main (CF-NGD + DPR + MRFA)"      "0"
        run_one_exp "args/args_rev_p2_cfngd_dprplus_4cls.json"  "rev_p2_cfngd_dprplus_4cls"  "P2-Full (CF-NGD + DPR+ + MRFA)"     "0"
        run_one_exp "args/args_rev_abl1_no_fdngd_4cls.json"     "rev_abl1_no_fdngd_4cls"     "Abl-1 (w/o FD-NGD)"                 "1"
        run_one_exp "args/args_rev_abl2_dpr_jumponly_4cls.json" "rev_abl2_dpr_jumponly_4cls" "Abl-2 (DPR Jump-Only, w/o L_perc)"  "1"
        run_one_exp "args/args_rev_abl3_dpr_perconly_4cls.json" "rev_abl3_dpr_perconly_4cls" "Abl-3 (DPR L_perc-Only, w/o Jump)"  "1"
        run_one_exp "args/args_rev_abl4_mrfa_equal_4cls.json"   "rev_abl4_mrfa_equal_4cls"   "Abl-4 (MRFA Equal 1/4 Weights)"     "1"
        run_one_exp "args/args_rev_abl5_legacy_head_4cls.json"  "rev_abl5_legacy_head_4cls"  "Abl-5 (Legacy 3x3 OutHead)"         "1"
        run_one_exp "args/args_rev_abl6_rgb_detach_4cls.json"   "rev_abl6_rgb_detach_4cls"   "Abl-6 (Strict RGB Detach)"          "1"
        ;;
    cfngd)
        run_one_exp "args/args_rev_p2_cfngd_4cls.json"          "rev_p2_cfngd_4cls"          "P2-Main (CF-NGD + DPR + MRFA)"      "0"
        ;;
    dprplus)
        run_one_exp "args/args_rev_p2_cfngd_dprplus_4cls.json"  "rev_p2_cfngd_dprplus_4cls"  "P2-Full (CF-NGD + DPR+ + MRFA)"     "0"
        ;;
    abl1) run_one_exp "args/args_rev_abl1_no_fdngd_4cls.json"     "rev_abl1_no_fdngd_4cls"     "Abl-1 (w/o FD-NGD)"                "1" ;;
    abl2) run_one_exp "args/args_rev_abl2_dpr_jumponly_4cls.json" "rev_abl2_dpr_jumponly_4cls" "Abl-2 (DPR Jump-Only, w/o L_perc)" "1" ;;
    abl3) run_one_exp "args/args_rev_abl3_dpr_perconly_4cls.json" "rev_abl3_dpr_perconly_4cls" "Abl-3 (DPR L_perc-Only, w/o Jump)" "1" ;;
    abl4) run_one_exp "args/args_rev_abl4_mrfa_equal_4cls.json"   "rev_abl4_mrfa_equal_4cls"   "Abl-4 (MRFA Equal 1/4 Weights)"    "1" ;;
    abl5) run_one_exp "args/args_rev_abl5_legacy_head_4cls.json"  "rev_abl5_legacy_head_4cls"  "Abl-5 (Legacy 3x3 OutHead)"        "1" ;;
    abl6) run_one_exp "args/args_rev_abl6_rgb_detach_4cls.json"   "rev_abl6_rgb_detach_4cls"   "Abl-6 (Strict RGB Detach)"         "1" ;;
    *)
        echo "Usage: bash run_review_ablations_and_cfngd.sh [all|core|innov|abl|cfngd|dprplus|abl1..abl6] [optional_classes_csv]"
        exit 1
        ;;
esac

echo "============================================================"
echo "[$(date '+%F %T')] Generating Consolidated Comparison Table:"
"${PYTHON_BIN}" compare_review_experiments.py --classes "${CLASS_SET}"
