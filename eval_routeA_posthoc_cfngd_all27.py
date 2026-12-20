#!/usr/bin/env python3
"""
Route A Full 27-Class Post-Training Closed-Form Spectral Calibration (MVTec-15 + VisA-12).

Loads existing Step B best checkpoints in strictly read-only mode (zero retraining),
fits paired same-(t, eps) closed-form radial spectral gains h_b*(lambda) on 80% normal
training images, optionally selects lambda on the remaining 20% held-out normal images
under a strict normal-edge fidelity budget (zero test-set peeking), and evaluates
full 4-metric anomaly detection & localization (Image-AUROC, Pixel-AUROC, Pixel-AUPRO, Pixel-AP)
plus Region Recall @ FPR=1% across all 15 MVTec-AD classes and all 12 VisA classes.
"""

import argparse
import json
import math
import os
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

import eval_selectable as es
from train_mamba_recon import build_datasets, build_seg_input
from verify_p0_p1_spectral_gain import (
    apply_spectral_guided_step,
    build_frequency_band_maps,
    build_models_from_args,
    compute_region_recall_at_fpr,
    df_to_markdown,
    fit_closed_form_spectral_stats,
    load_best_checkpoint_into,
    load_clean_and_thresh,
    load_config_for_class,
    make_fixed_gaussian_mask,
    make_perlin_anomaly_pair,
    set_seed,
    sobel_grad_mag,
    solve_band_gain_2d,
)
from models.DDPM import get_beta_schedule


MVTEC_15 = list(es.MVTEC_CLASSES)
VISA_12 = list(es.VISA_CLASSES)


def precompute_val_normal_cache(
    unet_model: torch.nn.Module,
    ddpm,
    val_clean_imgs: List[np.ndarray],
    t_val: int,
    device: torch.device,
    seed: int = 1001,
    batch_size: int = 16,
) -> List[Dict[str, torch.Tensor]]:
    unet_model.eval()
    batches = []
    set_seed(seed)
    with torch.no_grad():
        for st in range(0, len(val_clean_imgs), batch_size):
            n_img = torch.from_numpy(np.stack(val_clean_imgs[st : st + batch_size], axis=0)).to(device)
            b = n_img.shape[0]
            t_vec = torch.full((b,), t_val, device=device, dtype=torch.long)
            eps = torch.randn_like(n_img)
            xt_n = ddpm.sample_q(n_img, t_vec, eps)
            eps_n = unet_model(xt_n, t_vec)

            gmag = sobel_grad_mag(n_img).mean(dim=1, keepdim=True)
            q75 = torch.quantile(gmag.flatten(1), 0.75, dim=1, keepdim=True).view(b, 1, 1, 1)
            edge_m = (gmag >= q75).float()

            batches.append(
                {
                    "n_img": n_img.cpu(),
                    "edge_mask": edge_m.cpu(),
                    "xt_n": xt_n.cpu(),
                    "eps_n": eps_n.cpu(),
                }
            )
    return batches


def eval_val_normal_edge_mse(
    ddpm,
    val_batches: List[Dict[str, torch.Tensor]],
    t_val: int,
    internal_fft_mask: torch.Tensor,
    residual_scale: float,
    cond_w: float,
    w_sched: float,
    device: torch.device,
) -> float:
    errs = []
    with torch.no_grad():
        for cb in val_batches:
            n_img = cb["n_img"].to(device)
            edge_m = cb["edge_mask"].to(device)
            xt_n = cb["xt_n"].to(device)
            eps_n = cb["eps_n"].to(device)
            t_vec = torch.full((n_img.shape[0],), t_val, device=device, dtype=torch.long)
            g_n = apply_spectral_guided_step(
                ddpm, xt_n, t_vec, eps_n, internal_fft_mask, residual_scale, cond_w, w_sched
            ).clamp(0.0, 1.0)
            diff_sq = (g_n - n_img).square().mean(dim=1, keepdim=True)
            emse = (diff_sq * edge_m).sum(dim=(1, 2, 3)) / torch.clamp(edge_m.sum(dim=(1, 2, 3)), min=1.0)
            errs.extend(emse.cpu().tolist())
    return float(np.mean(errs) * 1e3)


def precompute_test_cache_ExactSeed(
    unet_model: torch.nn.Module,
    ddpm,
    cfg: dict,
    sub_class: str,
    t_val: int,
    device: torch.device,
    seed: int = 42,
) -> Dict:
    """
    Matches `eval_selectable.py` RNG sequence (batch_size=1 with set_eval_seed(seed))
    so Step B Default reproduces `pro_eval.csv` bit-for-bit, while caching UNet outputs
    for fast multi-variant comparison.
    """
    test_ds, class_type = es.build_test_dataset(cfg, sub_class)
    loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=2)
    unet_model.eval()
    es.set_eval_seed(seed)

    imgs, xts, eps_hats, gts, msks = [], [], [], [], []
    with torch.no_grad():
        for sample in loader:
            im = sample["image"].to(device)
            t_vec = torch.full((1,), t_val, device=device, dtype=torch.long)
            _, xt_n, eps_n = ddpm.calc_loss(unet_model, im, t_vec)
            imgs.append(im.cpu())
            xts.append(xt_n.cpu())
            eps_hats.append(eps_n.cpu())
            gts.append(float(sample["has_anomaly"].item()))
            msks.append(sample["mask"][0, 0].numpy().astype(int))

    return {
        "class_type": class_type,
        "imgs": torch.cat(imgs, dim=0),
        "xt": torch.cat(xts, dim=0),
        "eps_hat": torch.cat(eps_hats, dim=0),
        "gts": np.array(gts, dtype=np.float32),
        "msks": np.array(msks, dtype=np.int32),
    }


def eval_variant_on_cache(
    ddpm,
    seg_model: torch.nn.Module,
    cfg: dict,
    test_cache: Dict,
    t_val: int,
    internal_fft_mask: torch.Tensor,
    residual_scale: float,
    cond_w: float,
    w_sched: float,
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, float]:
    seg_model.eval()
    n_total = test_cache["imgs"].shape[0]
    preds = []
    with torch.no_grad():
        for st in range(0, n_total, batch_size):
            im = test_cache["imgs"][st : st + batch_size].to(device)
            xt = test_cache["xt"][st : st + batch_size].to(device)
            eh = test_cache["eps_hat"][st : st + batch_size].to(device)
            t_vec = torch.full((im.shape[0],), t_val, device=device, dtype=torch.long)
            px0 = apply_spectral_guided_step(ddpm, xt, t_vec, eh, internal_fft_mask, residual_scale, cond_w, w_sched)
            pm = seg_model(build_seg_input(im, px0, cfg))[:, 0].cpu().numpy()
            preds.append(pm)

    pred_maps = np.concatenate(preds, axis=0)
    gts = test_cache["gts"]
    msks = test_cache["msks"]

    flat = pred_maps.reshape(n_total, -1)
    img_scores = np.partition(flat, -50, axis=1)[:, -50:].mean(axis=1)

    # Report both 2-decimal exact and 1-decimal paper-rounded metrics
    img_auc = round(float(roc_auc_score(gts, img_scores)), 4) * 100.0
    px_auc = round(float(roc_auc_score(msks.reshape(-1), pred_maps.reshape(-1))), 4) * 100.0
    px_ap = round(float(average_precision_score(msks.reshape(-1), pred_maps.reshape(-1))), 4) * 100.0
    px_pro = round(float(es.pixel_pro(msks, pred_maps)), 4) * 100.0
    px_f1 = float(es.safe_best_f1(msks.reshape(-1), pred_maps.reshape(-1)))
    rec1, _ = compute_region_recall_at_fpr(msks, pred_maps, target_fpr=0.01)

    return {
        "Image-AUROC": round(img_auc, 2),
        "Pixel-AUROC": round(px_auc, 2),
        "Pixel-AUPRO": round(px_pro, 2),
        "Pixel-AP": round(px_ap, 2),
        "Pixel-F1": round(px_f1, 2),
        "RegRecall@FPR1%": round(rec1, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Route A Full 27-Class Post-Hoc CF-NGD Evaluation")
    parser.add_argument("--mvtec-config", default="args/args_paper_stepB_fdngd_dpr_mrfa_mvtec_allcls.json")
    parser.add_argument("--visa-config", default="args/args_paper_stepB_fdngd_dpr_mrfa_visa_allcls.json")
    parser.add_argument("--dataset", choices=["all", "mvtec", "visa"], default="all")
    parser.add_argument("--classes", default="", help="Optional comma-separated override")
    parser.add_argument("--fit-max-images", type=int, default=140)
    parser.add_argument("--val-max-images", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="outputs_mamba_recon/routeA_posthoc_cfngd")
    args_cli = parser.parse_args()

    os.makedirs(args_cli.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args_cli.classes.strip():
        target_classes = [c.strip() for c in args_cli.classes.split(",") if c.strip()]
    elif args_cli.dataset == "mvtec":
        target_classes = MVTEC_15
    elif args_cli.dataset == "visa":
        target_classes = VISA_12
    else:
        target_classes = MVTEC_15 + VISA_12

    detail_csv = os.path.join(args_cli.out_dir, "routeA_all27_detail.csv")
    existing_df = pd.read_csv(detail_csv) if os.path.exists(detail_csv) else None
    all_rows = existing_df.to_dict("records") if existing_df is not None else []
    done_classes = set()
    if existing_df is not None:
        for cls_name, grp in existing_df.groupby("classname"):
            if len(grp) >= 6:
                done_classes.add(str(cls_name))

    print(f"Device: {device} | Total target classes: {len(target_classes)} | Already cached: {len(done_classes)}")

    lam_grid = [0.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0]

    for idx_c, cls in enumerate(target_classes, start=1):
        if cls in done_classes:
            print(f"[{idx_c:2d}/{len(target_classes)}] {cls:12s} already evaluated in {detail_csv}, skipping.")
            continue

        t0 = time.perf_counter()
        cfg = load_config_for_class(cls, args_cli.mvtec_config, args_cli.visa_config)
        unet_model, seg_model, ddpm = build_models_from_args(cfg, device, dpr_perc_enable=False)
        _, best_ep = load_best_checkpoint_into(unet_model, seg_model, cfg, cls, device)

        t_eval = int(cfg["eval_normal_t"])
        betas = get_beta_schedule(cfg["T"], cfg["beta_schedule"])
        ab_t = float(np.cumprod(1.0 - betas, axis=0)[t_eval])
        w_sched = float(cfg["guidance_timestep_schedule_w_mid"])
        cond_w = float(cfg["condition_w"]) * float(cfg["single_path_condition_w_scale"])
        stepb_res_scale = float(cfg["single_path_residual_scale"])
        eta_stepb = (1.0 - ab_t) * stepb_res_scale * cond_w * w_sched

        wide_eta = 0.35
        wide_res_scale = wide_eta / max(1e-6, (1.0 - ab_t) * cond_w * w_sched)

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
        gauss_mask = make_fixed_gaussian_mask(
            band_info["r"],
            t_eval,
            cutoff_low=float(cfg.get("fd_ngd_cutoff_low", 0.22)),
            cutoff_high=float(cfg.get("fd_ngd_cutoff_high", 0.08)),
            t_max=float(cfg.get("less_t_range", 300.0)),
        )
        ones_mask = torch.ones_like(gauss_mask)

        # 1. Fit closed-form radial statistics on 80% normal train split
        stats = fit_closed_form_spectral_stats(
            unet_model, ddpm, fit_pairs, t_eval, band_info, device, batch_size=args_cli.batch_size, seed=args_cli.seed
        )

        # 2. Unsupervised lambda selection on 20% held-out normal images (Normal Edge MSE budget <= +2.5% over lam=0)
        val_batches = precompute_val_normal_cache(
            unet_model, ddpm, val_clean, t_eval, device, seed=1001, batch_size=args_cli.batch_size
        )
        cand_masks = {}
        cand_edge_mse = {}
        for lam_v in lam_grid:
            h_r = solve_band_gain_2d(stats, lam=lam_v, mode="radial", h_min=1.0 - eta_stepb, h_max=1.0)
            m_r = (1.0 - (1.0 - h_r) / eta_stepb).clamp(0.0, 1.0)
            cand_masks[lam_v] = m_r
            cand_edge_mse[lam_v] = eval_val_normal_edge_mse(
                ddpm, val_batches, t_eval, m_r, stepb_res_scale, cond_w, w_sched, device
            )

        base_edge = min(cand_edge_mse[0.0], eval_val_normal_edge_mse(ddpm, val_batches, t_eval, ones_mask, 0.0, cond_w, w_sched, device))
        auto_lam = 2.0
        for lam_v in lam_grid:
            if cand_edge_mse[lam_v] <= base_edge * 1.025:
                auto_lam = lam_v

        # Build wide-box mask (eta=0.35, lam=15)
        h_wide15 = solve_band_gain_2d(stats, lam=15.0, mode="radial", h_min=1.0 - wide_eta, h_max=1.0)
        m_wide15 = (1.0 - (1.0 - h_wide15) / wide_eta).clamp(0.0, 1.0)

        # 3. Cache test set UNet outputs once & evaluate all variants
        test_cache = precompute_test_cache_ExactSeed(unet_model, ddpm, cfg, cls, t_eval, device, seed=args_cli.seed)

        variants = [
            ("1. No Guidance (eta=0)", ones_mask, 0.0, 0.0),
            ("2. Step B Default (Fixed Gaussian)", gauss_mask, stepb_res_scale, -1.0),
            ("3. CF-NGD Radial (StepB-Box, lam=10)", cand_masks[10.0], stepb_res_scale, 10.0),
            ("4. CF-NGD Radial (StepB-Box, lam=30)", cand_masks[30.0], stepb_res_scale, 30.0),
            ("5. CF-NGD Radial (Val-Auto-lam)", cand_masks[auto_lam], stepb_res_scale, auto_lam),
            ("6. CF-NGD Radial (Wide-eta0.35, lam=15)", m_wide15, wide_res_scale, 15.0),
        ]

        cls_rows = []
        for v_name, m_tensor, r_sc, used_lam in variants:
            tm = eval_variant_on_cache(
                ddpm, seg_model, cfg, test_cache, t_eval, m_tensor, r_sc, cond_w, w_sched, device, batch_size=args_cli.batch_size
            )
            rec = {
                "dataset": ctype,
                "classname": cls,
                "variant": v_name,
                "selected_lam": used_lam,
                "best_epoch": best_ep,
                **tm,
            }
            cls_rows.append(rec)

        # Remove any partial previous rows for cls and save incrementally
        all_rows = [r for r in all_rows if r["classname"] != cls] + cls_rows
        pd.DataFrame(all_rows).to_csv(detail_csv, index=False)

        r_sb = cls_rows[1]
        r_cf30 = cls_rows[3]
        r_auto = cls_rows[4]
        print(
            f"[{idx_c:2d}/{len(target_classes)}] {cls:12s} ({ctype:5s}, auto_lam={auto_lam:4.0f}, {time.perf_counter()-t0:4.1f}s) | "
            f"StepB PxAP={r_sb['Pixel-AP']:5.2f} PRO={r_sb['Pixel-AUPRO']:5.2f} -> "
            f"CF30 PxAP={r_cf30['Pixel-AP']:5.2f} ({r_cf30['Pixel-AP']-r_sb['Pixel-AP']:+5.2f}) | "
            f"Auto PxAP={r_auto['Pixel-AP']:5.2f} ({r_auto['Pixel-AP']-r_sb['Pixel-AP']:+5.2f})"
        )

        del unet_model, seg_model, test_cache, val_batches
        torch.cuda.empty_cache()

    full_df = pd.DataFrame(all_rows)
    mcols = ["Image-AUROC", "Pixel-AUROC", "Pixel-AUPRO", "Pixel-AP", "Pixel-F1", "RegRecall@FPR1%"]

    md_lines = ["# 路线 A：27 类全量（MVTec-15 + VisA-12）离线闭式频带增益校准实测报告", ""]
    for ds_label, sub_df in [
        ("MVTec-AD (15 Classes Mean)", full_df[full_df["dataset"] == "MVTec"]),
        ("VisA (12 Classes Mean)", full_df[full_df["dataset"] == "VisA"]),
        ("All 27 Classes Macro Mean", full_df),
    ]:
        if len(sub_df) == 0:
            continue
        grp = sub_df.groupby("variant", sort=False)[mcols].mean().reset_index()
        print(f"\n=== {ds_label} (n_classes={sub_df['classname'].nunique()}) ===")
        print(grp.to_string(index=False))
        md_lines.append(f"## {ds_label} (`n={sub_df['classname'].nunique()}`)")
        md_lines.append("")
        md_lines.append(df_to_markdown(grp, float_decimals=2))
        md_lines.append("")

    summary_md = os.path.join(args_cli.out_dir, "RouteA_27类全量离线闭式校准报告.md")
    with open(summary_md, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"\n[Saved] Detail CSV -> {detail_csv}")
    print(f"[Saved] Summary MD -> {summary_md}")


if __name__ == "__main__":
    main()
