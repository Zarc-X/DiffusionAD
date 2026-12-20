#!/usr/bin/env python3
"""
Aggregates and compares all Reviewer Module-Interaction Ablations (Abl 1-6) and
Closed-Form Spectral Gain / DPR+ Training Runs (P2) against Pure Single-Path, Step A, and Step B
across both MVTec-3cls (carpet, screw, transistor) and the 4-class suite (+ VisA pcb1).
"""

import argparse
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


DEFAULT_CLASSES = ["carpet", "screw", "transistor", "pcb1"]
METRICS_PRO = ["Image-AUROC", "Pixel-AUROC", "Pixel-AUPRO", "Pixel-AP", "Pixel-F1", "Eval-FPS"]


def load_merged_experiment(metrics_root: str, arg_nums: List[str]) -> Optional[pd.DataFrame]:
    """
    Loads deterministic `pro_eval.csv` if available, falling back to `train_mamba.csv`
    (from MVTec and VisA summary CSVs) for any class whose `pro_eval` has not run yet.
    """
    frames = []
    for arg_num in arg_nums:
        exp_dir = os.path.join(metrics_root, f"ARGS={arg_num}")
        if not os.path.isdir(exp_dir):
            continue

        pro_p = os.path.join(exp_dir, "200_400t_1condition_bestck_pro_eval.csv")
        if os.path.exists(pro_p):
            df_pro = pd.read_csv(pro_p).drop_duplicates(subset=["classname"], keep="last")
            frames.append(df_pro)

        for ctype in ["MVTec", "VisA"]:
            tr_p = os.path.join(exp_dir, f"200_400t_1_{ctype}_image_pixel_auroc_train_mamba.csv")
            if os.path.exists(tr_p):
                df_tr = pd.read_csv(tr_p).drop_duplicates(subset=["classname"], keep="last")
                if "Pixel-AUPRO" not in df_tr.columns:
                    df_tr["Pixel-AUPRO"] = np.nan
                frames.append(df_tr)

    if not frames:
        return None

    # Prefer pro_eval rows (which have Pixel-AUPRO) over train_mamba rows when both exist
    merged_rows: Dict[str, pd.Series] = {}
    for df in frames:
        for _, row in df.iterrows():
            cls = str(row["classname"])
            if cls not in merged_rows:
                merged_rows[cls] = row
            else:
                prev_has_pro = pd.notna(merged_rows[cls].get("Pixel-AUPRO", np.nan))
                curr_has_pro = pd.notna(row.get("Pixel-AUPRO", np.nan))
                if curr_has_pro and not prev_has_pro:
                    merged_rows[cls] = row

    if not merged_rows:
        return None
    return pd.DataFrame(list(merged_rows.values())).set_index("classname")


def format_val(v: float) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "  --  "
    return f"{v:6.2f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", default=",".join(DEFAULT_CLASSES))
    parser.add_argument("--metrics-root", default="outputs_mamba_recon/metrics")
    parser.add_argument("--out-md", default="outputs_mamba_recon/metrics/review_ablations_and_cfngd_summary.md")
    args = parser.parse_args()

    target_classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    mvtec_sub = [c for c in target_classes if c in {"carpet", "screw", "transistor"}]

    experiments = [
        (
            "0. Pure Single-Path (shortfix_v1)",
            [
                "attn_unidir_singlepath_tschedule_shortfix_v1_allcls",
                "attn_unidir_singlepath_tschedule_shortfix_v1_visa_allcls",
                "attn_unidir_singlepath_tschedule_shortfix_v1_3cls",
            ],
        ),
        (
            "1. Step A: FD-NGD + MRFA (no DPR)",
            ["paper_stepA_fdngd_mrfa_3cls"],
        ),
        (
            "2. Step B: FD-NGD + DPR + MRFA (Ref)",
            [
                "paper_stepB_fdngd_dpr_mrfa_mvtec_allcls",
                "paper_stepB_fdngd_dpr_mrfa_visa_allcls",
                "paper_stepB_fdngd_dpr_mrfa_3cls",
            ],
        ),
        ("Abl-1: w/o FD-NGD (DPR + MRFA)", ["rev_abl1_no_fdngd_4cls"]),
        ("Abl-2: DPR Jump-Only (w/o L_perc)", ["rev_abl2_dpr_jumponly_4cls"]),
        ("Abl-3: DPR L_perc-Only (w/o Jump)", ["rev_abl3_dpr_perconly_4cls"]),
        ("Abl-4: MRFA Equal-Weight (no Router)", ["rev_abl4_mrfa_equal_4cls"]),
        ("Abl-5: Legacy 3x3 Head (no MRFA)", ["rev_abl5_legacy_head_4cls"]),
        ("Abl-6: Strict RGB Detach Isolation", ["rev_abl6_rgb_detach_4cls"]),
        ("P2-Main: CF-NGD + DPR + MRFA", ["rev_p2_cfngd_4cls"]),
        ("P2-Full: CF-NGD + DPR+ + MRFA", ["rev_p2_cfngd_dprplus_4cls"]),
        ("Route B: Clean + DPR+ + S-MRFA", ["routeB_clean_dprplus_smrfa_4cls"]),
        ("Route B + Post-Hoc CF-NGD", ["routeB_clean_dprplus_smrfa_4cls_postcf"]),
    ]

    loaded = [(name, load_merged_experiment(args.metrics_root, keys)) for name, keys in experiments]

    lines = ["# 回执模块交互消融与闭式频带增益入训对比汇总", ""]

    for suite_title, cls_list in [
        (f"Target Suite ({len(target_classes)} classes: {', '.join(target_classes)})", target_classes),
        ("MVTec-3cls Subset (carpet, screw, transistor)", mvtec_sub),
    ]:
        if not cls_list:
            continue
        header = (
            f"{'Experiment Variant':38s} | {'Done':>4s} | "
            f"{'ImgAUC':>6s} | {'PxAUC':>6s} | {'PxPRO':>6s} | {'PxAP':>6s} | {'PxF1':>6s} | {'FPS':>6s}"
        )
        print(f"\n=== {suite_title} ===")
        print(header)
        print("-" * len(header))

        lines.append(f"## {suite_title}")
        lines.append("")
        lines.append("| Experiment Variant | Done | ImgAUC | PxAUC | PxPRO | PxAP | PxF1 | FPS |")
        lines.append("| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")

        for name, df in loaded:
            if df is None:
                row_txt = f"{name:38s} | 0/{len(cls_list):<2d} | (not started)"
                print(row_txt)
                lines.append(f"| {name} | 0/{len(cls_list)} | -- | -- | -- | -- | -- | -- |")
                continue
            present = [c for c in cls_list if c in df.index]
            if not present:
                print(f"{name:38s} | 0/{len(cls_list):<2d} | (not started)")
                lines.append(f"| {name} | 0/{len(cls_list)} | -- | -- | -- | -- | -- | -- |")
                continue
            m = df.loc[present, METRICS_PRO].mean(numeric_only=True)
            print(
                f"{name:38s} | {len(present):d}/{len(cls_list):<2d} | "
                f"{format_val(m['Image-AUROC'])} | {format_val(m['Pixel-AUROC'])} | "
                f"{format_val(m['Pixel-AUPRO'])} | {format_val(m['Pixel-AP'])} | "
                f"{format_val(m['Pixel-F1'])} | {format_val(m['Eval-FPS'])}"
            )
            lines.append(
                f"| {name} | {len(present)}/{len(cls_list)} | "
                f"{format_val(m['Image-AUROC']).strip()} | {format_val(m['Pixel-AUROC']).strip()} | "
                f"{format_val(m['Pixel-AUPRO']).strip()} | {format_val(m['Pixel-AP']).strip()} | "
                f"{format_val(m['Pixel-F1']).strip()} | {format_val(m['Eval-FPS']).strip()} |"
            )
        lines.append("")

    print("\n=== Per-Class Breakdown ===")
    lines.append("## 逐类别明细")
    lines.append("")
    for cls in target_classes:
        print(f"[{cls}]")
        lines.append(f"### `{cls}`")
        lines.append("| Variant | ImgAUC | PxAUC | PxPRO | PxAP | PxF1 | FPS |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for name, df in loaded:
            if df is not None and cls in df.index:
                r = df.loc[cls]
                print(
                    f"  {name:38s}: ImgAUC={format_val(r['Image-AUROC'])} "
                    f"PxAUC={format_val(r['Pixel-AUROC'])} PxPRO={format_val(r['Pixel-AUPRO'])} "
                    f"PxAP={format_val(r['Pixel-AP'])} PxF1={format_val(r['Pixel-F1'])}"
                )
                lines.append(
                    f"| {name} | {format_val(r['Image-AUROC']).strip()} | "
                    f"{format_val(r['Pixel-AUROC']).strip()} | {format_val(r['Pixel-AUPRO']).strip()} | "
                    f"{format_val(r['Pixel-AP']).strip()} | {format_val(r['Pixel-F1']).strip()} | "
                    f"{format_val(r['Eval-FPS']).strip()} |"
                )
        lines.append("")

    os.makedirs(os.path.dirname(args.out_md), exist_ok=True)
    with open(args.out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[Saved] Summary Markdown -> {args.out_md}")


if __name__ == "__main__":
    main()
