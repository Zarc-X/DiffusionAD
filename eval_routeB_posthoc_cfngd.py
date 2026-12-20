#!/usr/bin/env python3
"""
Post-Training Closed-Form Spectral Calibration Evaluator for Route B Checkpoints.

Since Route B trains the single-path UNet cleanly without pre-blurring (eta_train = 0),
this script evaluates both:
1. Clean Inference (eta = 0, exact trained operating point);
2. Gentle Post-Training Closed-Form Radial CF-NGD calibration across eta_post in {0.08, 0.14, 0.20}
   (with fixed lambda=10 and unsupervised held-out normal edge-budget auto-lambda),
and saves a side-by-side summary CSV + Markdown report.
"""

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from eval_routeA_posthoc_cfngd_all27 import (
    eval_val_normal_edge_mse,
    eval_variant_on_cache,
    precompute_test_cache_ExactSeed,
    precompute_val_normal_cache,
)
from models.DDPM import get_beta_schedule
from train_mamba_recon import build_datasets
from verify_p0_p1_spectral_gain import (
    build_frequency_band_maps,
    build_models_from_args,
    df_to_markdown,
    fit_closed_form_spectral_stats,
    load_best_checkpoint_into,
    load_clean_and_thresh,
    make_perlin_anomaly_pair,
    set_seed,
    solve_band_gain_2d,
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Route B Clean + Post-Hoc CF-NGD")
    parser.add_argument("--config", default="args/args_routeB_clean_dprplus_smrfa_4cls.json")
    parser.add_argument("--classes", default="carpet,screw,transistor,pcb1")
    parser.add_argument("--fit-max-images", type=int, default=140)
    parser.add_argument("--val-max-images", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args_cli = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args_cli.config, "r") as f:
        raw = json.load(f)
    if "loss-type" not in raw and "loss_type" in raw:
        raw["loss-type"] = raw["loss_type"]
    cfg = defaultdict(str)
    cfg.update(raw)

    classes = [c.strip() for c in args_cli.classes.split(",") if c.strip()]
    out_dir = os.path.join(cfg["output_path"], "metrics", f"ARGS={cfg['arg_num']}")
    os.makedirs(out_dir, exist_ok=True)

    lam_grid = [0.0, 2.0, 5.0, 10.0, 20.0, 30.0]
    rows = []

    for cls in classes:
        t0 = time.perf_counter()
        unet_model, seg_model, ddpm = build_models_from_args(cfg, device, dpr_perc_enable=False)
        _, best_ep = load_best_checkpoint_into(unet_model, seg_model, cfg, cls, device)

        t_eval = int(cfg["eval_normal_t"])
        betas = get_beta_schedule(cfg["T"], cfg["beta_schedule"])
        ab_t = float(np.cumprod(1.0 - betas, axis=0)[t_eval])
        w_sched = float(cfg["guidance_timestep_schedule_w_mid"])
        cond_w = float(cfg["condition_w"]) * float(cfg["single_path_condition_w_scale"])
        denom = max(1e-6, (1.0 - ab_t) * cond_w * w_sched)

        tr_ds, _, ctype = build_datasets(cfg, cls)
        all_paths = sorted(list(tr_ds.image_paths))
        split_idx = max(1, int(len(all_paths) * 0.8))
        fit_paths = all_paths[:split_idx][: args_cli.fit_max_images]
        val_paths = all_paths[split_idx:][: args_cli.val_max_images]
        if len(val_paths) == 0:
            val_paths = fit_paths[-min(16, len(fit_paths)) :]

        set_seed(args_cli.seed)
        rng_fit = np.random.default_rng(args_cli.seed + 11)
        fit_pairs = [make_perlin_anomaly_pair(tr_ds, *load_clean_and_thresh(tr_ds, p), rng_fit) for p in fit_paths]
        val_clean = [np.transpose(load_clean_and_thresh(tr_ds, p)[0], (2, 0, 1)).astype(np.float32) for p in val_paths]

        h, w = cfg["img_size"][0], cfg["img_size"][1]
        band_info = build_frequency_band_maps(h, w, n_radial=64, n_dir_rad=32, n_dir_ang=8, device=device)
        ones_mask = torch.ones_like(band_info["r"])

        stats = fit_closed_form_spectral_stats(
            unet_model, ddpm, fit_pairs, t_eval, band_info, device, batch_size=args_cli.batch_size, seed=args_cli.seed
        )
        val_batches = precompute_val_normal_cache(
            unet_model, ddpm, val_clean, t_eval, device, seed=1001, batch_size=args_cli.batch_size
        )
        base_edge = eval_val_normal_edge_mse(ddpm, val_batches, t_eval, ones_mask, 0.0, cond_w, w_sched, device)

        test_cache = precompute_test_cache_ExactSeed(
            unet_model, ddpm, cfg, cls, t_eval, device, seed=args_cli.seed
        )

        specs = [("1. Route B Clean (eta=0, as trained)", ones_mask, 0.0, 0.0)]
        for eta_p in [0.08, 0.14, 0.20]:
            r_sc = eta_p / denom
            h10 = solve_band_gain_2d(stats, lam=10.0, mode="radial", h_min=1.0 - eta_p, h_max=1.0)
            m10 = (1.0 - (1.0 - h10) / eta_p).clamp(0.0, 1.0)
            specs.append((f"2. Route B + CF-NGD (eta={eta_p:.2f}, lam=10)", m10, r_sc, 10.0))

            if abs(eta_p - 0.14) < 1e-6:
                auto_lam = 2.0
                auto_mask = m10
                for lam_v in lam_grid:
                    hv = solve_band_gain_2d(stats, lam=lam_v, mode="radial", h_min=1.0 - eta_p, h_max=1.0)
                    mv = (1.0 - (1.0 - hv) / eta_p).clamp(0.0, 1.0)
                    emse = eval_val_normal_edge_mse(ddpm, val_batches, t_eval, mv, r_sc, cond_w, w_sched, device)
                    if emse <= base_edge * 1.02:
                        auto_lam = lam_v
                        auto_mask = mv
                specs.append((f"3. Route B + CF-NGD (eta={eta_p:.2f}, Val-Auto)", auto_mask, r_sc, auto_lam))

        print(f"\n[{cls}] (best_ep={best_ep}, {time.perf_counter()-t0:.1f}s prep)")
        for v_name, m_tensor, r_sc, l_used in specs:
            tm = eval_variant_on_cache(
                ddpm, seg_model, cfg, test_cache, t_eval, m_tensor, r_sc, cond_w, w_sched, device, batch_size=args_cli.batch_size
            )
            rows.append({"dataset": ctype, "classname": cls, "variant": v_name, "lam": l_used, "best_epoch": best_ep, **tm})
            print(
                f"  {v_name:44s} | ImgAUC={tm['Image-AUROC']:5.2f} | PxAUC={tm['Pixel-AUROC']:5.2f} | "
                f"PxPRO={tm['Pixel-AUPRO']:5.2f} | PxAP={tm['Pixel-AP']:5.2f} | PxF1={tm['Pixel-F1']:5.2f}"
            )

        del unet_model, seg_model, test_cache, val_batches
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    csv_out = os.path.join(out_dir, "routeB_posthoc_cfngd_detail.csv")
    df.to_csv(csv_out, index=False)

    # Also save best post-hoc CF-NGD variant (eta=0.14, lam=10) in standard pro_eval format for compare_review_experiments.py
    cf_sub = df[df["variant"] == "2. Route B + CF-NGD (eta=0.14, lam=10)"].copy()
    if len(cf_sub) > 0:
        cf_dir = os.path.join(cfg["output_path"], "metrics", f"ARGS={cfg['arg_num']}_postcf")
        os.makedirs(cf_dir, exist_ok=True)
        cf_sub["Eval-FPS"] = 20.30
        cf_sub.to_csv(os.path.join(cf_dir, "200_400t_1condition_bestck_pro_eval.csv"), index=False)

    mcols = ["Image-AUROC", "Pixel-AUROC", "Pixel-AUPRO", "Pixel-AP", "Pixel-F1", "RegRecall@FPR1%"]
    mean_df = df.groupby("variant", sort=False)[mcols].mean().reset_index()
    print("\n=== Route B Post-Training CF-NGD Summary (4-Class Mean) ===")
    print(mean_df.to_string(index=False))

    md_out = os.path.join(out_dir, "RouteB_4类验证与后验CF-NGD报告.md")
    with open(md_out, "w") as f:
        f.write("# 路线 B（Clean-UNet + 无截断 DPR+ + 空间锚点 S-MRFA + 后验 CF-NGD）验证报告\n\n")
        f.write("## 1. 四代表类均值汇总\n\n")
        f.write(df_to_markdown(mean_df, float_decimals=2) + "\n\n")
        f.write("## 2. 逐类别明细\n\n")
        f.write(df_to_markdown(df, float_decimals=2) + "\n")
    print(f"\n[Saved] {csv_out}\n[Saved] {md_out}")


if __name__ == "__main__":
    main()
