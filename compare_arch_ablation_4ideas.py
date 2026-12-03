import os
import pandas as pd

MVTEC_3CLS = ["carpet", "screw", "transistor"]
VISA_3CLS = ["candle", "chewinggum", "pipe_fryum"]
ALL_6CLS = MVTEC_3CLS + VISA_3CLS
METRICS = ["Image-AUROC", "Pixel-AUROC", "Image-AP", "Pixel-AP", "Image-F1", "Pixel-F1", "Eval-FPS"]

PAPER_REF = pd.DataFrame.from_dict(
    {
        "carpet":     {"Image-AUROC": 99.2, "Pixel-AUROC": 99.3, "Image-AP": 99.8, "Pixel-AP": 82.8, "Image-F1": 98.3, "Pixel-F1": 75.2, "Eval-FPS": 7.88},
        "screw":      {"Image-AUROC": 98.0, "Pixel-AUROC": 98.7, "Image-AP": 99.3, "Pixel-AP": 62.3, "Image-F1": 97.1, "Pixel-F1": 60.3, "Eval-FPS": 8.28},
        "transistor": {"Image-AUROC": 98.8, "Pixel-AUROC": 86.6, "Image-AP": 98.2, "Pixel-AP": 49.8, "Image-F1": 96.3, "Pixel-F1": 50.0, "Eval-FPS": 8.36},
        "candle":     {"Image-AUROC": 98.7, "Pixel-AUROC": 99.2, "Image-AP": float("nan"), "Pixel-AP": 49.7, "Image-F1": float("nan"), "Pixel-F1": float("nan"), "Eval-FPS": 10.69},
        "chewinggum": {"Image-AUROC": 99.9, "Pixel-AUROC": 99.3, "Image-AP": float("nan"), "Pixel-AP": 50.0, "Image-F1": float("nan"), "Pixel-F1": float("nan"), "Eval-FPS": 10.69},
        "pipe_fryum": {"Image-AUROC": 99.8, "Pixel-AUROC": 99.0, "Image-AP": float("nan"), "Pixel-AP": 64.9, "Image-F1": float("nan"), "Pixel-F1": float("nan"), "Eval-FPS": 10.69},
    },
    orient="index",
)


def load_6cls_experiment(mvtec_csv: str, visa_csv: str):
    parts = []
    for p in (mvtec_csv, visa_csv):
        if os.path.exists(p):
            df = pd.read_csv(p).drop_duplicates(subset=["classname"], keep="last")
            parts.append(df)
    if not parts:
        return None
    merged = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["classname"], keep="last")
    return merged.set_index("classname")


def main():
    root = "outputs_mamba_recon/metrics"
    exps = [
        ("Paper (Dual-Path Ref)", PAPER_REF),
        (
            "Baseline (shortfix_v1)",
            load_6cls_experiment(
                f"{root}/ARGS=attn_unidir_singlepath_tschedule_shortfix_v1_3cls/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv",
                f"{root}/ARGS=attn_unidir_singlepath_tschedule_shortfix_v1_visa_allcls/200_400t_1_VisA_image_pixel_auroc_train_mamba.csv",
            ),
        ),
        (
            "Idea 1: LDB Bridge",
            load_6cls_experiment(
                f"{root}/ARGS=attn_shortfix_idea1_ldb_6cls/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv",
                f"{root}/ARGS=attn_shortfix_idea1_ldb_6cls/200_400t_1_VisA_image_pixel_auroc_train_mamba.csv",
            ),
        ),
        (
            "Idea 2: CGSC SkipGate",
            load_6cls_experiment(
                f"{root}/ARGS=attn_shortfix_idea2_cgsc_6cls/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv",
                f"{root}/ARGS=attn_shortfix_idea2_cgsc_6cls/200_400t_1_VisA_image_pixel_auroc_train_mamba.csv",
            ),
        ),
        (
            "Idea 3: SegHead+MSOut",
            load_6cls_experiment(
                f"{root}/ARGS=attn_shortfix_idea3_seghead_6cls/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv",
                f"{root}/ARGS=attn_shortfix_idea3_seghead_6cls/200_400t_1_VisA_image_pixel_auroc_train_mamba.csv",
            ),
        ),
        (
            "Idea 4: Fast256 DW5x5",
            load_6cls_experiment(
                f"{root}/ARGS=attn_shortfix_idea4_fast256_6cls/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv",
                f"{root}/ARGS=attn_shortfix_idea4_fast256_6cls/200_400t_1_VisA_image_pixel_auroc_train_mamba.csv",
            ),
        ),
    ]

    print("\n=== MVTec-3cls (carpet / screw / transistor) Summary ===")
    print(
        f"{'Experiment':24s} | {'Done':>4s} | {'ImgAUC':>6s} {'PxAUC':>6s} {'ImgAP':>6s} {'PxAP':>6s} {'ImgF1':>6s} {'PxF1':>6s} | {'FPS':>6s}"
    )
    print("-" * 90)
    for name, df in exps:
        if df is None:
            print(f"{name:24s} |  0/{len(MVTEC_3CLS)} | (not started yet)")
            continue
        present = [c for c in MVTEC_3CLS if c in df.index]
        if not present:
            print(f"{name:24s} |  0/{len(MVTEC_3CLS)} | (not started yet)")
            continue
        m = df.loc[present, METRICS].mean()
        print(
            f"{name:24s} | {len(present):2d}/{len(MVTEC_3CLS)} | "
            f"{m['Image-AUROC']:6.2f} {m['Pixel-AUROC']:6.2f} {m['Image-AP']:6.2f} "
            f"{m['Pixel-AP']:6.2f} {m['Image-F1']:6.2f} {m['Pixel-F1']:6.2f} | {m['Eval-FPS']:6.2f}"
        )

    print("\n=== Per-Class Breakdown (MVTec-3cls) ===")
    for cls in MVTEC_3CLS:
        print(f"[{cls}]")
        for name, df in exps:
            if df is not None and cls in df.index:
                r = df.loc[cls]
                print(
                    f"  {name:24s}: ImgAUC={r['Image-AUROC']:5.1f} PxAUC={r['Pixel-AUROC']:5.1f} "
                    f"ImgAP={r['Image-AP']:5.1f} PxAP={r['Pixel-AP']:5.1f} "
                    f"ImgF1={r['Image-F1']:5.1f} PxF1={r['Pixel-F1']:5.1f} | FPS={r['Eval-FPS']:5.2f}"
                )


if __name__ == "__main__":
    main()
