import os
import pandas as pd

MVTEC_3CLS = ["carpet", "screw", "transistor"]
METRICS = ["Image-AUROC", "Pixel-AUROC", "Image-AP", "Pixel-AP", "Image-F1", "Pixel-F1", "Eval-FPS"]

PAPER_REF = pd.DataFrame.from_dict(
    {
        "carpet":     {"Image-AUROC": 99.2, "Pixel-AUROC": 99.3, "Image-AP": 99.8, "Pixel-AP": 82.8, "Image-F1": 98.3, "Pixel-F1": 75.2, "Eval-FPS": 7.88},
        "screw":      {"Image-AUROC": 98.0, "Pixel-AUROC": 98.7, "Image-AP": 99.3, "Pixel-AP": 62.3, "Image-F1": 97.1, "Pixel-F1": 60.3, "Eval-FPS": 8.28},
        "transistor": {"Image-AUROC": 98.8, "Pixel-AUROC": 86.6, "Image-AP": 98.2, "Pixel-AP": 49.8, "Image-F1": 96.3, "Pixel-F1": 50.0, "Eval-FPS": 8.36},
    },
    orient="index",
)


def load_csv(path: str):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path).drop_duplicates(subset=["classname"], keep="last")
    return df.set_index("classname")


def main():
    root = "outputs_mamba_recon/metrics"
    exps = [
        ("Paper (Dual-Path Ref)", PAPER_REF),
        ("Pure Single-Path (shortfix)", load_csv(f"{root}/ARGS=attn_unidir_singlepath_tschedule_shortfix_v1_3cls/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv")),
        ("Step A: +FD-NGD +MRFA-Head", load_csv(f"{root}/ARGS=paper_stepA_fdngd_mrfa_3cls/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv")),
        ("Step B: +DPR-Pyramid (Full)", load_csv(f"{root}/ARGS=paper_stepB_fdngd_dpr_mrfa_3cls/200_400t_1_MVTec_image_pixel_auroc_train_mamba.csv")),
    ]

    print("\n=== Paper Method Ablation Ladder on MVTec-3cls (carpet / screw / transistor) ===")
    print(
        f"{'Method Variant':28s} | {'Done':>4s} | {'ImgAUC':>6s} {'PxAUC':>6s} {'ImgAP':>6s} {'PxAP':>6s} {'ImgF1':>6s} {'PxF1':>6s} | {'FPS':>6s}"
    )
    print("-" * 96)
    for name, df in exps:
        if df is None:
            print(f"{name:28s} |  0/3 | (not started yet)")
            continue
        present = [c for c in MVTEC_3CLS if c in df.index]
        if not present:
            print(f"{name:28s} |  0/3 | (not started yet)")
            continue
        m = df.loc[present, METRICS].mean()
        print(
            f"{name:28s} | {len(present):2d}/3 | "
            f"{m['Image-AUROC']:6.2f} {m['Pixel-AUROC']:6.2f} {m['Image-AP']:6.2f} "
            f"{m['Pixel-AP']:6.2f} {m['Image-F1']:6.2f} {m['Pixel-F1']:6.2f} | {m['Eval-FPS']:6.2f}"
        )

    print("\n=== Per-Class Breakdown ===")
    for cls in MVTEC_3CLS:
        print(f"[{cls}]")
        for name, df in exps:
            if df is not None and cls in df.index:
                r = df.loc[cls]
                print(
                    f"  {name:28s}: ImgAUC={r['Image-AUROC']:5.1f} PxAUC={r['Pixel-AUROC']:5.1f} "
                    f"ImgAP={r['Image-AP']:5.1f} PxAP={r['Pixel-AP']:5.1f} "
                    f"ImgF1={r['Image-F1']:5.1f} PxF1={r['Pixel-F1']:5.1f} | FPS={r['Eval-FPS']:5.2f}"
                )


if __name__ == "__main__":
    main()
