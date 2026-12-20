#!/usr/bin/env python3
"""
Step 1 Verification & Closed-Form Spectral Gain PoC (P0 + P1 from FD-DPR_阶段性研究回执.md).

Non-invasive standalone script that:
1. [P0] Audits actual Step B configs, pixel value ranges, noise schedule constants (alpha_bar_200, eta_200),
   parameter counts, UNet forward call counts (via forward hooks), exact output equivalence between
   `self` proxy and unmodified `C(u)` (even when clipping triggers non-zero intermediate residuals),
   and separated backward gradient norms across RGB seg path vs. DPR perceptual path.
2. [P1] Fits closed-form optimal spectral band gains h_b*(lambda) (both Radial isotropic bands and
   Radial x Directional anisotropic bands) using paired same-(t, epsilon) reconstructions (N, A) on
   80% normal training images, then evaluates:
   - Fidelity-Leakage-Spillover Pareto curves on the held-out 20% normal images under BOTH
     in-distribution (Perlin+DTD) and out-of-distribution (Structural CutPaste / Smooth Blotch) anomalies;
   - Real defect localization on official MVTec-AD & VisA test sets (Image-AUROC, Pixel-AUROC,
     Pixel-AUPRO, Pixel-AP, and Per-Region Recall @ FPR=1% / 5%).
"""

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.measure import label, regionprops
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

import eval_selectable as es
from data.dataset_beta_thresh import (
    MVTecTestDataset,
    MVTecTrainDataset,
    VisATestDataset,
    VisATrainDataset,
)
from models.DDPM import GaussianDiffusionModel, extract, get_beta_schedule
from models.Recon_subnetwork_mamba import UNetModelMamba
from models.Seg_subnetwork import SegmentationSubNetwork
from train_mamba_recon import (
    BinaryFocalLoss,
    build_datasets,
    build_seg_input,
    get_arg_bool,
    get_arg_float,
    get_arg_int,
    get_seg_in_channels,
)


MVTEC_CLASSES = set(es.MVTEC_CLASSES)
VISA_CLASSES = set(es.VISA_CLASSES)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config_for_class(sub_class: str, mvtec_cfg_path: str, visa_cfg_path: str) -> dict:
    cfg_path = visa_cfg_path if sub_class in VISA_CLASSES else mvtec_cfg_path
    with open(cfg_path, "r") as f:
        raw = json.load(f)
    if "loss-type" not in raw and "loss_type" in raw:
        raw["loss-type"] = raw["loss_type"]
    args = defaultdict(str)
    args.update(raw)
    args["_config_path"] = cfg_path
    return args


def build_models_from_args(args: dict, device: torch.device, dpr_perc_enable: bool = False):
    in_channels = int(args["channels"])
    unet_model = UNetModelMamba(
        img_size=args["img_size"][0],
        base_channels=args["base_channels"],
        channel_mults=args["channel_mults"],
        dropout=args["dropout"],
        n_heads=args["num_heads"],
        n_head_channels=args["num_head_channels"],
        in_channels=in_channels,
        mamba_mode=args["recon_mamba_mode"],
        mamba_resolutions=args["mamba_resolutions"],
        mamba_d_state=get_arg_int(args, "mamba_d_state", 16),
        mamba_d_conv=get_arg_int(args, "mamba_d_conv", 4),
        mamba_expand=get_arg_int(args, "mamba_expand", 2),
        mamba_dropout=get_arg_float(args, "mamba_dropout", 0.0),
        mamba_bidirectional=get_arg_bool(args, "mamba_bidirectional", False),
        mamba_medium_min_ds=get_arg_int(args, "mamba_medium_min_ds", 8),
    ).to(device)

    seg_model = SegmentationSubNetwork(
        in_channels=get_seg_in_channels(args),
        out_channels=1,
        base_channels=get_arg_int(args, "seg_base_channels", 64),
        arch_mode=str(args.get("seg_arch_mode", "legacy")).strip().lower(),
        decoder_mode=str(args.get("seg_decoder_mode", "legacy")).strip().lower(),
        multiscale_out_enable=get_arg_bool(args, "seg_multiscale_out_enable", True),
        multiscale_use_router=get_arg_bool(args, "seg_multiscale_use_router", True),
        multiscale_router_mode=str(args.get("seg_multiscale_router_mode", "global")),
        decoupled_img_head_enable=get_arg_bool(args, "seg_decoupled_head_enable", False),
        dpr_enable=get_arg_bool(args, "dpr_enable", True),
        dpr_jump_enable=get_arg_bool(args, "dpr_jump_enable", True),
        dpr_mid_channels=get_arg_int(args, "dpr_mid_channels", 96),
        dpr_weights_path=str(args.get("dpr_weights_path", "")),
        dpr_perceptual_loss_enable=dpr_perc_enable,
        dpr_mag_loss_weight=get_arg_float(args, "dpr_mag_loss_weight", 0.0),
        dpr_norm_diff_enable=get_arg_bool(args, "dpr_norm_diff_enable", False),
        dpr_calib_enable=get_arg_bool(args, "dpr_calib_enable", False),
        dpr_calib_mode=str(args.get("dpr_calib_mode", "zscore")),
    ).to(device)

    betas = get_beta_schedule(args["T"], args["beta_schedule"])
    ddpm_sample = GaussianDiffusionModel(
        args["img_size"],
        betas,
        loss_weight=args["loss_weight"],
        loss_type=args["loss-type"],
        noise=args["noise_fn"],
        img_channels=in_channels,
    )
    return unet_model, seg_model, ddpm_sample


def load_best_checkpoint_into(unet_model: nn.Module, seg_model: nn.Module, args: dict, sub_class: str, device: torch.device):
    ck_path = (
        f'{args["output_path"]}/model/diff-params-ARGS={args["arg_num"]}/{sub_class}/params-best.pt'
    )
    if not os.path.exists(ck_path):
        raise FileNotFoundError(f"Missing best checkpoint for {sub_class}: {ck_path}")
    ckpt = torch.load(ck_path, map_location=device, weights_only=False)
    unet_model.load_state_dict(ckpt["unet_model_state_dict"])
    seg_model.load_state_dict(ckpt["seg_model_state_dict"])
    return ck_path, ckpt.get("n_epoch", -1)


def grad_l2_norm(params) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            sq += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(sq)


# ==============================================================================
# PART 1: P0 Implementation, Equivalence & Gradient Audit
# ==============================================================================

def run_p0_audit(mvtec_cfg_path: str, visa_cfg_path: str, device: torch.device, out_dir: str) -> Dict:
    print("\n" + "=" * 88)
    print("[P0] Running Implementation, Algebraic Equivalence & Gradient Isolation Audit")
    print("=" * 88)

    args = load_config_for_class("carpet", mvtec_cfg_path, visa_cfg_path)
    visa_args = load_config_for_class("pcb1", mvtec_cfg_path, visa_cfg_path)

    # 1. Constants & Schedule Audit
    betas = get_beta_schedule(args["T"], args["beta_schedule"])
    alphas_cumprod = np.cumprod(1.0 - betas, axis=0)
    t_eval = int(args["eval_normal_t"])
    ab_t = float(alphas_cumprod[t_eval])
    sab_t = math.sqrt(ab_t)
    s1mab_t = math.sqrt(1.0 - ab_t)

    t1 = int(args["guidance_timestep_schedule_t1"])
    t2 = int(args["guidance_timestep_schedule_t2"])
    if t_eval <= t1:
        w_t = float(args["guidance_timestep_schedule_w_early"])
    elif t_eval >= t2:
        w_t = float(args["guidance_timestep_schedule_w_late"])
    else:
        w_t = float(args["guidance_timestep_schedule_w_mid"])

    res_scale = float(args["single_path_residual_scale"])
    cond_w = float(args["condition_w"]) * float(args["single_path_condition_w_scale"])
    rho = float(args["fd_ngd_mix"])
    eta_t = (1.0 - ab_t) * res_scale * cond_w * w_t

    # 2. Dataset Value Range Check
    set_seed(42)
    tr_ds, te_ds, _ = build_datasets(args, "carpet")
    tr_mins, tr_maxs, aug_mins, aug_maxs = [], [], [], []
    for i in range(min(16, len(tr_ds))):
        s = tr_ds[i]
        tr_mins.append(float(s["image"].min()))
        tr_maxs.append(float(s["image"].max()))
        aug_mins.append(float(s["augmented_image"].min()))
        aug_maxs.append(float(s["augmented_image"].max()))
    te_mins = [float(te_ds[i]["image"].min()) for i in range(min(16, len(te_ds)))]
    te_maxs = [float(te_ds[i]["image"].max()) for i in range(min(16, len(te_ds)))]

    # 3. Parameter Count & State-Dict Exclusion Check
    unet_model, seg_model, ddpm = build_models_from_args(args, device, dpr_perc_enable=True)
    load_best_checkpoint_into(unet_model, seg_model, args, "carpet", device)

    seg_legacy = SegmentationSubNetwork(
        in_channels=6, out_channels=1, base_channels=64, multiscale_out_enable=0, dpr_enable=0
    )
    unet_trainable = sum(p.numel() for p in unet_model.parameters() if p.requires_grad)
    seg_legacy_trainable = sum(p.numel() for p in seg_legacy.parameters() if p.requires_grad)
    seg_stepb_trainable = sum(p.numel() for p in seg_model.parameters() if p.requires_grad)
    dpr_trainable = sum(p.numel() for p in seg_model.dpr_adapters.parameters() if p.requires_grad)
    mrfa_delta = (seg_stepb_trainable - dpr_trainable) - seg_legacy_trainable
    dpr_ext = seg_model.get_dpr_extractor()
    resnet_total_params = sum(p.numel() for p in dpr_ext.parameters())
    resnet_trainable_params = sum(p.numel() for p in dpr_ext.parameters() if p.requires_grad)
    resnet_in_state_dict = any("layer1" in k or "conv1" in k for k in seg_model.state_dict().keys())

    # 4. Forward Call Count Hook (Train & Eval)
    call_counter = {"n": 0}
    hook_handle = unet_model.register_forward_pre_hook(lambda _m, _inp: call_counter.__setitem__("n", call_counter["n"] + 1))

    set_seed(42)
    sample_b = next(iter(DataLoader(tr_ds, batch_size=4, shuffle=False)))
    aug_img = sample_b["augmented_image"].to(device)
    clean_img = sample_b["image"].to(device)
    anom_msk = sample_b["anomaly_mask"].to(device)
    anom_lbl = sample_b["has_anomaly"].to(device).squeeze()

    unet_model.eval()
    seg_model.eval()
    with torch.no_grad():
        call_counter["n"] = 0
        _ = ddpm.norm_guided_one_step_denoising(unet_model, aug_img, anom_lbl, args, clean_x_0=clean_img, anomaly_mask=anom_msk)
        train_unet_calls = call_counter["n"]

        call_counter["n"] = 0
        t_n = torch.full((1,), t_eval, device=device, dtype=torch.long)
        t_h = torch.full((1,), int(args["eval_noisier_t"]), device=device, dtype=torch.long)
        _ = ddpm.norm_guided_one_step_denoising_eval(unet_model, aug_img[:1], t_n, t_h, args)
        eval_unet_calls = call_counter["n"]

        dual_args = defaultdict(str, dict(args))
        dual_args["diffusion_single_path"] = 0
        call_counter["n"] = 0
        _ = ddpm.norm_guided_one_step_denoising_eval(unet_model, aug_img[:1], t_n, t_h, dual_args)
        dual_eval_unet_calls = call_counter["n"]

    hook_handle.remove()

    # 5. Output Equivalence: `self` vs `unmodified C(u)` vs `fd_ngd` (on real test batch & clipping-triggered batch)
    equiv_rows = []
    with torch.no_grad():
        te_batch = torch.stack([torch.from_numpy(te_ds[i]["image"]) for i in range(8)], dim=0).to(device)
        t_vec = torch.full((te_batch.shape[0],), t_eval, device=device, dtype=torch.long)

        for case_name, x_in, noise_mult in [
            ("Real Test Images [0,1] @ t=200", te_batch, 1.0),
            ("Extreme Overshoot Stress (3x noise, forces |u|>1 clipping)", te_batch, 3.0),
        ]:
            set_seed(123)
            eps = torch.randn_like(x_in) * noise_mult
            x_t = ddpm.sample_q(x_in, t_vec, eps)
            eps_hat = unet_model(x_t, t_vec)
            u_raw = ddpm.predict_x_0_from_eps(x_t, t_vec, eps_hat)
            u_clip = u_raw.clamp(-1.0, 1.0)
            clip_m1_p1_frac = float(((u_raw < -1.0) | (u_raw > 1.0)).float().mean().item())
            neg_lt0_frac = float((u_clip < 0.0).float().mean().item())

            for sc_label, r_sc in [("StepB scale=0.5 (eta=0.198)", 0.5), ("shortfix scale=0.9 (eta=0.356)", 0.9)]:
                a_self = defaultdict(str, dict(args))
                a_self["single_path_proxy_mode"] = "self"
                a_self["single_path_residual_scale"] = r_sc
                _, p_xt_self, _, _ = ddpm._build_single_path_proxy(unet_model, x_t, t_vec, eps_hat, a_self)
                res_self = (p_xt_self - x_t) * r_sc
                g_scale = ddpm._build_guidance_scale(t_vec, a_self, x_t, base_scale=cond_w)
                eps_hat_self = eps_hat - extract(ddpm.sqrt_one_minus_alphas_cumprod, t_vec, x_t.shape, device) * g_scale * res_self
                g_self = ddpm.predict_x_0_from_eps(x_t, t_vec, eps_hat_self).clamp(-1.0, 1.0)

                a_fd = defaultdict(str, dict(args))
                a_fd["single_path_proxy_mode"] = "fd_ngd"
                a_fd["single_path_residual_scale"] = r_sc
                _, p_xt_fd, _, _ = ddpm._build_single_path_proxy(unet_model, x_t, t_vec, eps_hat, a_fd)
                res_fd = (p_xt_fd - x_t) * r_sc
                eps_hat_fd = eps_hat - extract(ddpm.sqrt_one_minus_alphas_cumprod, t_vec, x_t.shape, device) * g_scale * res_fd
                g_fd = ddpm.predict_x_0_from_eps(x_t, t_vec, eps_hat_fd).clamp(-1.0, 1.0)

                equiv_rows.append(
                    {
                        "case": case_name,
                        "scale_setting": sc_label,
                        "u_outside_[-1,1]_pct": round(clip_m1_p1_frac * 100.0, 4),
                        "u_below_0_pct": round(neg_lt0_frac * 100.0, 4),
                        "max_|r_self|": float(res_self.abs().max().item()),
                        "max_|g_self - C(u)|": float((g_self - u_clip).abs().max().item()),
                        "mean_|g_self - C(u)|": float((g_self - u_clip).abs().mean().item()),
                        "max_|g_fd - C(u)|": float((g_fd - u_clip).abs().max().item()),
                        "mean_|g_fd - C(u)|": float((g_fd - u_clip).abs().mean().item()),
                    }
                )

    equiv_df = pd.DataFrame(equiv_rows)
    equiv_df.to_csv(os.path.join(out_dir, "p0_equivalence_audit.csv"), index=False)

    # 6. Gradient Flow Audit (Mixed Batch: 2 normal y=0, 2 anomalous y=1)
    # Construct deterministic mixed batch with guaranteed 2 normal + 2 synthetic anomalous samples
    set_seed(99)
    norm_imgs, aug_imgs, msk_imgs, lbls = [], [], [], []
    idx_ptr = 0
    while len(norm_imgs) < 4 and idx_ptr < len(tr_ds) * 4:
        s = tr_ds[idx_ptr % len(tr_ds)]
        idx_ptr += 1
        is_anom = float(s["has_anomaly"].item()) > 0.5
        if len(norm_imgs) < 2 and not is_anom:
            norm_imgs.append(torch.from_numpy(s["image"]))
            aug_imgs.append(torch.from_numpy(s["augmented_image"]))
            msk_imgs.append(torch.from_numpy(s["anomaly_mask"]))
            lbls.append(0.0)
        elif 2 <= len(norm_imgs) < 4 and is_anom and float(s["anomaly_mask"].sum()) > 32:
            norm_imgs.append(torch.from_numpy(s["image"]))
            aug_imgs.append(torch.from_numpy(s["augmented_image"]))
            msk_imgs.append(torch.from_numpy(s["anomaly_mask"]))
            lbls.append(1.0)

    clean_b = torch.stack(norm_imgs, dim=0).to(device)
    aug_b = torch.stack(aug_imgs, dim=0).to(device)
    mask_b = torch.stack(msk_imgs, dim=0).to(device)
    label_b = torch.tensor(lbls, device=device, dtype=torch.float32)

    loss_focal = BinaryFocalLoss().to(device)
    loss_sml1 = nn.SmoothL1Loss().to(device)
    w_focal = get_arg_float(args, "train_loss_w_focal", 4.5)
    w_sml1 = get_arg_float(args, "train_loss_w_smooth_l1", 1.2)
    w_perc = get_arg_float(args, "dpr_perceptual_loss_weight", 0.15)

    seg_base_params = [
        p for n, p in seg_model.named_parameters() if p.requires_grad and not n.startswith("dpr_adapters.")
    ]
    dpr_adapter_params = [p for p in seg_model.dpr_adapters.parameters() if p.requires_grad]
    resnet_params = list(seg_model.get_dpr_extractor().parameters())

    grad_rows = []
    for detach_rgb_for_seg, loss_kind in [
        (False, "seg_loss_only (Current Default: RGB pred_x0 NOT detached)"),
        (False, "perc_loss_only (0.15 * L_perc on y=0)"),
        (True,  "seg_loss_only (Reviewer Fix: RGB pred_x0.detach(), DPR perc separate)"),
        (True,  "perc_loss_only (Reviewer Fix: RGB pred_x0.detach(), DPR perc separate)"),
        (True,  "joint_noise+seg+perc (Reviewer Fix Full Step)"),
    ]:
        unet_model.train()
        seg_model.train()
        unet_model.zero_grad(set_to_none=True)
        seg_model.zero_grad(set_to_none=True)

        set_seed(777)
        noise_loss, pred_x0, _, _, _ = ddpm.norm_guided_one_step_denoising(
            unet_model, aug_b, label_b, args, clean_x_0=clean_b, anomaly_mask=mask_b
        )
        seg_recon_in = pred_x0.detach() if detach_rgb_for_seg else pred_x0
        pred_mask = seg_model(
            build_seg_input(aug_b, seg_recon_in, args),
            clean_image=clean_b,
            anomaly_label=label_b,
        )

        # When detach_rgb_for_seg=True, compute normal-only perceptual alignment directly on un-detached pred_x0
        if detach_rgb_for_seg:
            normal_idx = label_b.view(-1) == 0
            ext = seg_model.get_dpr_extractor()
            (f1_x, f2_x, f3_x), (f1_r, f2_r, f3_r) = ext.extract_pair(
                aug_b[normal_idx], pred_x0[normal_idx], allow_recon_grad=True
            )
            perc_terms = []
            for fx_s, fr_s in ((f1_x, f1_r), (f2_x, f2_r), (f3_x, f3_r)):
                nx_n = F.normalize(fx_s.detach().float(), dim=1, eps=1e-6)
                nr_n = F.normalize(fr_s.float(), dim=1, eps=1e-6)
                perc_terms.append((1.0 - (nx_n * nr_n).sum(dim=1)).mean())
            perc_loss = torch.stack(perc_terms, dim=0).mean()
        else:
            perc_loss = seg_model.get_last_dpr_perceptual_loss()

        seg_loss = w_focal * loss_focal(pred_mask, mask_b) + w_sml1 * loss_sml1(pred_mask, mask_b)

        if loss_kind.startswith("seg_loss_only"):
            total_l = seg_loss
        elif loss_kind.startswith("perc_loss_only"):
            total_l = w_perc * perc_loss
        else:
            total_l = noise_loss + seg_loss + w_perc * perc_loss

        total_l.backward()
        grad_rows.append(
            {
                "scenario": loss_kind,
                "detach_rgb_seg": detach_rgb_for_seg,
                "loss_val": round(float(total_l.item()), 6),
                "unet_grad_norm": round(grad_l2_norm(unet_model.parameters()), 6),
                "seg_base_grad_norm": round(grad_l2_norm(seg_base_params), 6),
                "dpr_adapter_grad_norm": round(grad_l2_norm(dpr_adapter_params), 6),
                "resnet18_grad_norm": round(grad_l2_norm(resnet_params), 6),
                "resnet18_is_eval": (not seg_model.get_dpr_extractor().training),
            }
        )

    grad_df = pd.DataFrame(grad_rows)
    grad_df.to_csv(os.path.join(out_dir, "p0_gradient_audit.csv"), index=False)

    p0_summary = {
        "mvtec_config": mvtec_cfg_path,
        "visa_config": visa_cfg_path,
        "visa_root_path": visa_args["visa_root_path"],
        "beta_schedule": args["beta_schedule"],
        "T": int(args["T"]),
        "eval_normal_t": t_eval,
        "alpha_bar_200": round(ab_t, 6),
        "sqrt_alpha_bar_200": round(sab_t, 6),
        "sqrt_one_minus_alpha_bar_200": round(s1mab_t, 6),
        "w_200": w_t,
        "single_path_residual_scale": res_scale,
        "fd_ngd_mix_rho": rho,
        "eta_200": round(eta_t, 6),
        "dpr_enable": int(get_arg_bool(args, "dpr_enable", False)),
        "dpr_perceptual_loss_weight": float(args["dpr_perceptual_loss_weight"]),
        "train_clean_range": [round(min(tr_mins), 4), round(max(tr_maxs), 4)],
        "train_aug_range": [round(min(aug_mins), 4), round(max(aug_maxs), 4)],
        "test_img_range": [round(min(te_mins), 4), round(max(te_maxs), 4)],
        "train_unet_calls_per_step": train_unet_calls,
        "eval_unet_calls_per_step": eval_unet_calls,
        "dual_eval_unet_calls_per_step": dual_eval_unet_calls,
        "unet_trainable_params": unet_trainable,
        "seg_legacy_trainable_params": seg_legacy_trainable,
        "dpr_adapters_trainable_params": dpr_trainable,
        "mrfa_head_net_params": mrfa_delta,
        "frozen_resnet18_params": resnet_total_params,
        "frozen_resnet18_trainable": resnet_trainable_params,
        "resnet18_in_seg_state_dict": resnet_in_state_dict,
    }
    with open(os.path.join(out_dir, "p0_config_constants_summary.json"), "w") as f:
        json.dump(p0_summary, f, indent=2, ensure_ascii=False)

    print("\n--- [P0-1] Config & Constants Verification ---")
    for k, v in p0_summary.items():
        print(f"  {k:34s}: {v}")
    print("\n--- [P0-2] `self` vs `C(u)` vs `FD-NGD` Output Equivalence ---")
    print(equiv_df.to_string(index=False))
    print("\n--- [P0-3] Separated Backward Gradient Norm Audit ---")
    print(grad_df.to_string(index=False))

    del unet_model, seg_model, seg_legacy
    torch.cuda.empty_cache()
    return {"summary": p0_summary, "equiv_df": equiv_df, "grad_df": grad_df}


# ==============================================================================
# PART 2: P1 Paired Same-Noise Spectral Gain & Fidelity-Leakage / Real Test Eval
# ==============================================================================

def load_clean_and_thresh(train_ds, image_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    h, w = train_ds.resize_shape[0], train_ds.resize_shape[1]
    bgr = cv2.imread(image_path)
    rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_u8 = cv2.resize(rgb_u8, dsize=(w, h))
    if hasattr(train_ds, "get_foreground_mvtec"):
        thresh_path = train_ds.get_foreground_mvtec(image_path)
    else:
        thresh_path = train_ds.get_foreground(image_path)
    thr = cv2.imread(thresh_path, 0)
    if thr is None:
        thr = np.full((h, w), 255, dtype=np.uint8)
    else:
        thr = cv2.resize(thr, dsize=(w, h))
    thresh_f = thr.astype(np.float32) / 255.0
    image_f = rgb_u8.astype(np.float32) / 255.0
    return image_f, thresh_f, rgb_u8, thresh_path


def make_perlin_anomaly_pair(train_ds, image_f: np.ndarray, thresh_f: np.ndarray, rgb_u8: np.ndarray, thresh_path: str, rng: np.random.Generator):
    n_dtd = len(train_ds.anomaly_source_paths)
    for _ in range(15):
        anom_idx = int(rng.integers(0, n_dtd))
        anom_path = train_ds.anomaly_source_paths[anom_idx]
        aug_f, msk_f, has_a = train_ds.perlin_synthetic(image_f, thresh_f, anom_path, rgb_u8, thresh_path)
        if float(has_a[0]) > 0.5 and float(msk_f.sum()) >= 20.0:
            return (
                np.transpose(image_f, (2, 0, 1)).astype(np.float32),
                np.transpose(np.clip(aug_f, 0.0, 1.0), (2, 0, 1)).astype(np.float32),
                np.transpose((msk_f > 0.5).astype(np.float32), (2, 0, 1)),
            )
    # Guaranteed fallback patch if random no_anomaly branch triggered 15 times in a row
    return make_ood_structural_pair(image_f, thresh_f, rng)


def make_ood_structural_pair(image_f: np.ndarray, thresh_f: np.ndarray, rng: np.random.Generator):
    """
    Out-of-distribution (non-Perlin, non-DTD) anomaly synthesis for held-out validation:
    Alternates between (1) rotated/shifted foreground CutPaste structural displacement/scar
    and (2) low-contrast smooth elliptical blotch / thin hairline scratch.
    """
    h, w, _ = image_f.shape
    fg_ys, fg_xs = np.where(thresh_f > 0.5)
    if len(fg_ys) < 64:
        fg_ys, fg_xs = np.where(np.ones((h, w), dtype=bool))

    pick = int(rng.integers(0, len(fg_ys)))
    cy, cx = int(fg_ys[pick]), int(fg_xs[pick])
    mask_2d = np.zeros((h, w), dtype=np.float32)

    mode = int(rng.integers(0, 2))
    if mode == 0:
        # Structural CutPaste patch (rotated foreground patch pasted onto another foreground location)
        ph = int(rng.integers(18, 48))
        pw = int(rng.integers(18, 48))
        if rng.random() < 0.4:
            # Elongated structural bar / lead defect
            ph, pw = int(rng.integers(6, 14)), int(rng.integers(32, 68))
        y0 = int(np.clip(cy - ph // 2, 0, h - ph))
        x0 = int(np.clip(cx - pw // 2, 0, w - pw))

        pick_src = int(rng.integers(0, len(fg_ys)))
        sy0 = int(np.clip(int(fg_ys[pick_src]) - ph // 2, 0, h - ph))
        sx0 = int(np.clip(int(fg_xs[pick_src]) - pw // 2, 0, w - pw))
        src_patch = image_f[sy0 : sy0 + ph, sx0 : sx0 + pw].copy()

        angle = float(rng.uniform(25.0, 155.0))
        rot_m = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle, 1.0)
        src_patch = cv2.warpAffine(src_patch, rot_m, (pw, ph), borderMode=cv2.BORDER_REFLECT)
        gain = float(rng.uniform(0.65, 1.35))
        bias = float(rng.uniform(-0.12, 0.12))
        src_patch = np.clip(src_patch * gain + bias, 0.0, 1.0)

        sub_m = np.ones((ph, pw), dtype=np.float32)
        if thresh_f.mean() < 0.95:
            sub_m = sub_m * (thresh_f[y0 : y0 + ph, x0 : x0 + pw] > 0.3).astype(np.float32)
        if sub_m.sum() < 12:
            sub_m = np.ones((ph, pw), dtype=np.float32)
        mask_2d[y0 : y0 + ph, x0 : x0 + pw] = sub_m
        soft_m = cv2.GaussianBlur(mask_2d, (5, 5), 0)[..., None]
        canvas = image_f.copy()
        canvas[y0 : y0 + ph, x0 : x0 + pw] = src_patch
        aug_f = image_f * (1.0 - soft_m) + canvas * soft_m
    else:
        # Smooth low-contrast elliptical stain or thin scratch (no Perlin, no DTD)
        ax1 = int(rng.integers(8, 28))
        ax2 = int(rng.integers(3, 16))
        ang = float(rng.uniform(0.0, 180.0))
        cv2.ellipse(mask_2d, (cx, cy), (ax1, ax2), ang, 0, 360, 1.0, -1)
        if thresh_f.mean() < 0.95:
            clipped_m = mask_2d * (thresh_f > 0.3).astype(np.float32)
            if clipped_m.sum() >= 12:
                mask_2d = clipped_m
        soft_m = cv2.GaussianBlur(mask_2d, (7, 7), 0)[..., None]
        delta_c = rng.uniform(-0.28, 0.28, size=(1, 1, 3)).astype(np.float32)
        if np.linalg.norm(delta_c) < 0.14:
            delta_c = np.sign(delta_c + 1e-3) * 0.18
        blurred = cv2.GaussianBlur(image_f, (9, 9), 2.0)
        aug_f = image_f * (1.0 - soft_m) + np.clip(blurred + delta_c, 0.0, 1.0) * soft_m

    aug_f = np.clip(aug_f, 0.0, 1.0).astype(np.float32)
    bin_m = (mask_2d > 0.25).astype(np.float32)
    return (
        np.transpose(image_f, (2, 0, 1)).astype(np.float32),
        np.transpose(aug_f, (2, 0, 1)).astype(np.float32),
        bin_m[None, :, :],
    )


def build_frequency_band_maps(h: int, w: int, n_radial: int = 64, n_dir_rad: int = 32, n_dir_ang: int = 8, device: torch.device = torch.device("cpu")):
    fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32).view(h, 1).expand(h, w // 2 + 1)
    fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32).view(1, w // 2 + 1).expand(h, w // 2 + 1)
    r = torch.sqrt(fx * fx + fy * fy)
    r_max = math.sqrt(0.5) + 1e-8

    # Parseval multiplicity for rfft2 half-plane
    parseval_w = torch.full((h, w // 2 + 1), 2.0, device=device, dtype=torch.float64)
    parseval_w[:, 0] = 1.0
    if w % 2 == 0:
        parseval_w[:, -1] = 1.0

    # 1. Isotropic radial bins: bin 0 = DC (0,0), bins 1..n_radial cover (0, r_max]
    rad_idx = torch.clamp((r / r_max * n_radial).long() + 1, min=1, max=n_radial)
    rad_idx[0, 0] = 0
    n_rad_total = n_radial + 1

    # 2. Directional (Radial x Orientation in [0, pi)) bins: bin 0 = DC
    r_sub = torch.clamp((r / r_max * n_dir_rad).long(), min=0, max=n_dir_rad - 1)
    theta = torch.remainder(torch.atan2(fy, fx), math.pi)
    a_sub = torch.clamp((theta / math.pi * n_dir_ang).long(), min=0, max=n_dir_ang - 1)
    dir_idx = 1 + r_sub * n_dir_ang + a_sub
    dir_idx[0, 0] = 0
    n_dir_total = 1 + n_dir_rad * n_dir_ang

    return {
        "r": r,
        "parseval_w": parseval_w,
        "rad_idx": rad_idx,
        "n_rad_total": n_rad_total,
        "dir_idx": dir_idx,
        "n_dir_total": n_dir_total,
    }


def make_fixed_gaussian_mask(r: torch.Tensor, t_val: int, cutoff_low: float = 0.22, cutoff_high: float = 0.08, t_max: float = 300.0) -> torch.Tensor:
    t_ratio = min(1.0, max(0.0, float(t_val) / max(1.0, float(t_max))))
    sigma_f = max(0.03, min(0.5, float(cutoff_low) - (float(cutoff_low) - float(cutoff_high)) * t_ratio))
    return torch.exp(-(r * r) / (2.0 * sigma_f * sigma_f))


def fit_closed_form_spectral_stats(
    unet_model: nn.Module,
    ddpm: GaussianDiffusionModel,
    pairs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    t_val: int,
    band_info: Dict,
    device: torch.device,
    batch_size: int = 16,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    Accumulates exact Parseval-weighted cross-spectrum Re E[U^N conj(N)], normal power E|U^N|^2,
    and same-noise counterfactual anomaly leakage power E|U^A - U^N|^2 per 2D rFFT bin.
    """
    unet_model.eval()
    h, w = pairs[0][0].shape[-2:]
    fw = w // 2 + 1
    s_un = torch.zeros((h, fw), device=device, dtype=torch.float64)
    s_uu = torch.zeros((h, fw), device=device, dtype=torch.float64)
    s_dd = torch.zeros((h, fw), device=device, dtype=torch.float64)

    set_seed(seed)
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            n_img = torch.from_numpy(np.stack([x[0] for x in chunk], axis=0)).to(device)
            a_img = torch.from_numpy(np.stack([x[1] for x in chunk], axis=0)).to(device)
            b = n_img.shape[0]
            t_vec = torch.full((b,), t_val, device=device, dtype=torch.long)

            # CRITICAL: Identical noise tensor eps for normal N and anomalous A!
            eps = torch.randn_like(n_img)
            xt_n = ddpm.sample_q(n_img, t_vec, eps)
            xt_a = ddpm.sample_q(a_img, t_vec, eps)

            # Single batched forward for speed while preserving exact per-sample outputs
            xt_cat = torch.cat([xt_n, xt_a], dim=0)
            t_cat = torch.cat([t_vec, t_vec], dim=0)
            eps_cat = unet_model(xt_cat, t_cat)
            eps_n, eps_a = eps_cat[:b], eps_cat[b:]

            u_n = ddpm.predict_x_0_from_eps(xt_n, t_vec, eps_n).clamp(-1.0, 1.0)
            u_a = ddpm.predict_x_0_from_eps(xt_a, t_vec, eps_a).clamp(-1.0, 1.0)

            U_n = torch.fft.rfft2(u_n.float(), dim=(-2, -1))
            U_a = torch.fft.rfft2(u_a.float(), dim=(-2, -1))
            N_f = torch.fft.rfft2(n_img.float(), dim=(-2, -1))
            D_f = U_a - U_n

            # Sum over batch and RGB channels
            s_un += (U_n.real * N_f.real + U_n.imag * N_f.imag).to(torch.float64).sum(dim=(0, 1))
            s_uu += (U_n.real.square() + U_n.imag.square()).to(torch.float64).sum(dim=(0, 1))
            s_dd += (D_f.real.square() + D_f.imag.square()).to(torch.float64).sum(dim=(0, 1))

    return {"s_un": s_un, "s_uu": s_uu, "s_dd": s_dd, "band_info": band_info}


def solve_band_gain_2d(
    stats: Dict[str, torch.Tensor],
    lam: float,
    mode: str,
    h_min: float,
    h_max: float = 1.0,
) -> torch.Tensor:
    """
    Closed-form band gain from Appendix D:
      h_b* = clip( sum_{k in b} w_p Re E[U^N conj(N)] / (sum_{k in b} w_p (E|U^N|^2 + lam E|U^A - U^N|^2)), h_min, h_max )
    """
    bi = stats["band_info"]
    wp = bi["parseval_w"]
    if mode == "radial":
        b_idx = bi["rad_idx"].reshape(-1)
        n_bands = bi["n_rad_total"]
    elif mode == "directional":
        b_idx = bi["dir_idx"].reshape(-1)
        n_bands = bi["n_dir_total"]
    else:
        raise ValueError(f"Unknown band mode: {mode}")

    num_per_bin = (wp * stats["s_un"]).reshape(-1)
    den_per_bin = (wp * (stats["s_uu"] + float(lam) * stats["s_dd"])).reshape(-1)

    num_b = torch.zeros(n_bands, device=num_per_bin.device, dtype=torch.float64)
    den_b = torch.zeros(n_bands, device=num_per_bin.device, dtype=torch.float64)
    num_b.scatter_add_(0, b_idx, num_per_bin)
    den_b.scatter_add_(0, b_idx, den_per_bin)

    h_b = num_b / torch.clamp(den_b, min=1e-12)
    h_b = torch.clamp(h_b, min=float(h_min), max=float(h_max))
    h_b[0] = 1.0  # Preserve DC mean brightness exactly
    return h_b[b_idx].view_as(bi["r"]).to(dtype=torch.float32)


def apply_spectral_guided_step(
    ddpm: GaussianDiffusionModel,
    x_t: torch.Tensor,
    t_vec: torch.Tensor,
    eps_hat: torch.Tensor,
    internal_fft_mask: torch.Tensor,
    residual_scale: float,
    cond_w: float,
    w_sched: float,
    rho: float = 1.0,
) -> torch.Tensor:
    """
    Executes the exact DDPM single-path spectral guidance pipeline (including [-1, 1] clipping)
    given cached (x_t, eps_hat), internal FFT mask m(omega), and residual_scale.
    """
    h, w = x_t.shape[-2:]
    pred_x_0_normal = ddpm.predict_x_0_from_eps(x_t, t_vec, eps_hat).clamp(-1.0, 1.0)
    if residual_scale == 0.0 or cond_w == 0.0:
        return pred_x_0_normal

    pred_x_t_self = ddpm.sample_q(pred_x_0_normal, t_vec, eps_hat)
    x_freq = torch.fft.rfft2(pred_x_0_normal.float(), dim=(-2, -1))
    pred_x_0_low = torch.fft.irfft2(x_freq * internal_fft_mask.view(1, 1, h, w // 2 + 1), s=(h, w), dim=(-2, -1))
    pred_x_0_low = pred_x_0_low.to(dtype=x_t.dtype).clamp(-1.0, 1.0)
    pred_x_t_low = ddpm.sample_q(pred_x_0_low, t_vec, eps_hat)

    pred_x_t_proxy = (1.0 - rho) * pred_x_t_self + rho * pred_x_t_low
    residual = (pred_x_t_proxy - x_t) * float(residual_scale)
    g_scale = float(cond_w) * float(w_sched)
    eps_guided = eps_hat - extract(ddpm.sqrt_one_minus_alphas_cumprod, t_vec, x_t.shape, x_t.device) * g_scale * residual
    return ddpm.predict_x_0_from_eps(x_t, t_vec, eps_guided).clamp(-1.0, 1.0)


def sobel_grad_mag(x: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x.device, dtype=torch.float32).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    c = x.shape[1]
    gx = F.conv2d(x.float(), kx.expand(c, 1, 3, 3), padding=1, groups=c)
    gy = F.conv2d(x.float(), ky.expand(c, 1, 3, 3), padding=1, groups=c)
    return torch.sqrt(gx * gx + gy * gy + 1e-12)


def precompute_heldout_unet_cache(
    unet_model: nn.Module,
    ddpm: GaussianDiffusionModel,
    pairs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    t_val: int,
    device: torch.device,
    seed: int = 1001,
    batch_size: int = 16,
):
    unet_model.eval()
    cached_batches = []
    set_seed(seed)
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            n_img = torch.from_numpy(np.stack([x[0] for x in chunk], axis=0)).to(device)
            a_img = torch.from_numpy(np.stack([x[1] for x in chunk], axis=0)).to(device)
            m_img = torch.from_numpy(np.stack([x[2] for x in chunk], axis=0)).to(device)
            b = n_img.shape[0]
            t_vec = torch.full((b,), t_val, device=device, dtype=torch.long)

            eps = torch.randn_like(n_img)
            xt_n = ddpm.sample_q(n_img, t_vec, eps)
            xt_a = ddpm.sample_q(a_img, t_vec, eps)
            eps_cat = unet_model(torch.cat([xt_n, xt_a], dim=0), torch.cat([t_vec, t_vec], dim=0))
            eps_n, eps_a = eps_cat[:b], eps_cat[b:]

            # Precompute top-25% strong-edge mask on clean normal image N
            gmag_n = sobel_grad_mag(n_img).mean(dim=1, keepdim=True)
            q75 = torch.quantile(gmag_n.flatten(1), 0.75, dim=1, keepdim=True).view(b, 1, 1, 1)
            edge_mask = (gmag_n >= q75).float()

            cached_batches.append(
                {
                    "n_img": n_img.cpu(),
                    "m_img": m_img.cpu(),
                    "edge_mask": edge_mask.cpu(),
                    "xt_n": xt_n.cpu(),
                    "xt_a": xt_a.cpu(),
                    "eps_n": eps_n.cpu(),
                    "eps_a": eps_a.cpu(),
                }
            )
    return cached_batches


def evaluate_fidelity_leakage_point(
    ddpm: GaussianDiffusionModel,
    cached_batches: List[Dict[str, torch.Tensor]],
    t_val: int,
    internal_fft_mask: torch.Tensor,
    residual_scale: float,
    cond_w: float,
    w_sched: float,
    device: torch.device,
) -> Dict[str, float]:
    edge_mse_list, grad_mse_list, full_mse_list = [], [], []
    leak_mse_list, out_spill_list = [], []

    with torch.no_grad():
        for cb in cached_batches:
            n_img = cb["n_img"].to(device)
            m_img = cb["m_img"].to(device)
            edge_m = cb["edge_mask"].to(device)
            xt_n = cb["xt_n"].to(device)
            xt_a = cb["xt_a"].to(device)
            eps_n = cb["eps_n"].to(device)
            eps_a = cb["eps_a"].to(device)
            t_vec = torch.full((n_img.shape[0],), t_val, device=device, dtype=torch.long)

            g_n = apply_spectral_guided_step(ddpm, xt_n, t_vec, eps_n, internal_fft_mask, residual_scale, cond_w, w_sched).clamp(0.0, 1.0)
            g_a = apply_spectral_guided_step(ddpm, xt_a, t_vec, eps_a, internal_fft_mask, residual_scale, cond_w, w_sched).clamp(0.0, 1.0)

            diff_norm_sq = (g_n - n_img).square().mean(dim=1, keepdim=True)
            full_mse_list.extend(diff_norm_sq.mean(dim=(1, 2, 3)).cpu().tolist())
            edge_mse = (diff_norm_sq * edge_m).sum(dim=(1, 2, 3)) / torch.clamp(edge_m.sum(dim=(1, 2, 3)), min=1.0)
            edge_mse_list.extend(edge_mse.cpu().tolist())

            grad_diff_sq = (sobel_grad_mag(g_n) - sobel_grad_mag(n_img)).square().mean(dim=(1, 2, 3))
            grad_mse_list.extend(grad_diff_sq.cpu().tolist())

            pair_diff_sq = (g_a - g_n).square().mean(dim=1, keepdim=True)
            in_leak = (pair_diff_sq * m_img).sum(dim=(1, 2, 3)) / torch.clamp(m_img.sum(dim=(1, 2, 3)), min=1.0)
            bg_m = 1.0 - m_img
            out_spill = (pair_diff_sq * bg_m).sum(dim=(1, 2, 3)) / torch.clamp(bg_m.sum(dim=(1, 2, 3)), min=1.0)
            leak_mse_list.extend(in_leak.cpu().tolist())
            out_spill_list.extend(out_spill.cpu().tolist())

    return {
        "normal_edge_mse_1e3": float(np.mean(edge_mse_list) * 1e3),
        "normal_grad_mse_1e3": float(np.mean(grad_mse_list) * 1e3),
        "normal_full_mse_1e3": float(np.mean(full_mse_list) * 1e3),
        "inmask_leakage_1e3": float(np.mean(leak_mse_list) * 1e3),
        "outmask_spill_1e5": float(np.mean(out_spill_list) * 1e5),
    }


def compute_region_recall_at_fpr(gt_masks: np.ndarray, pred_maps: np.ndarray, target_fpr: float = 0.01) -> Tuple[float, float]:
    """
    Computes (1) Mean Per-Region Overlap (Recall) and (2) Region Detection Rate (overlap >= 30%)
    at a strict fixed pixel False Positive Rate (e.g., FPR = 1% or 5%).
    """
    gt_bool = np.asarray(gt_masks, dtype=bool)
    neg_scores = pred_maps[~gt_bool]
    if neg_scores.size == 0:
        return float("nan"), float("nan")
    thr = float(np.quantile(neg_scores, 1.0 - target_fpr))
    bin_pred = pred_maps > thr

    overlaps = []
    for i in range(len(gt_bool)):
        if not gt_bool[i].any():
            continue
        lmap = label(gt_bool[i], connectivity=2)
        for prop in regionprops(lmap):
            x0, y0, x1, y1 = prop.bbox
            inter = np.logical_and(bin_pred[i, x0:x1, y0:y1], prop.filled_image).sum()
            overlaps.append(float(inter) / float(prop.area))
    if not overlaps:
        return float("nan"), float("nan")
    arr = np.array(overlaps, dtype=np.float64)
    return float(arr.mean() * 100.0), float((arr >= 0.30).mean() * 100.0)


def precompute_test_unet_cache(unet_model: nn.Module, ddpm: GaussianDiffusionModel, args: dict, sub_class: str, t_val: int, device: torch.device, seed: int = 42):
    test_ds, class_type = es.build_test_dataset(args, sub_class)
    loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=2)
    unet_model.eval()
    set_seed(seed)

    imgs, xt_list, eps_hat_list, gts, msks = [], [], [], [], []
    with torch.no_grad():
        for sample in loader:
            im = sample["image"].to(device)
            t_vec = torch.full((1,), t_val, device=device, dtype=torch.long)
            _, xt_n, eps_n = ddpm.calc_loss(unet_model, im, t_vec)
            imgs.append(im.cpu())
            xt_list.append(xt_n.cpu())
            eps_hat_list.append(eps_n.cpu())
            gts.append(float(sample["has_anomaly"].item()))
            msks.append(sample["mask"][0, 0].numpy().astype(int))

    return {
        "class_type": class_type,
        "imgs": torch.cat(imgs, dim=0),
        "xt": torch.cat(xt_list, dim=0),
        "eps_hat": torch.cat(eps_hat_list, dim=0),
        "gts": np.array(gts, dtype=np.float32),
        "msks": np.array(msks, dtype=np.int32),
    }


def evaluate_real_test_variant(
    ddpm: GaussianDiffusionModel,
    seg_model: nn.Module,
    args: dict,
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
        for start in range(0, n_total, batch_size):
            im = test_cache["imgs"][start : start + batch_size].to(device)
            xt = test_cache["xt"][start : start + batch_size].to(device)
            eh = test_cache["eps_hat"][start : start + batch_size].to(device)
            t_vec = torch.full((im.shape[0],), t_val, device=device, dtype=torch.long)
            px0 = apply_spectral_guided_step(ddpm, xt, t_vec, eh, internal_fft_mask, residual_scale, cond_w, w_sched)
            pm = seg_model(build_seg_input(im, px0, args))[:, 0].cpu().numpy()
            preds.append(pm)

    pred_maps = np.concatenate(preds, axis=0)
    gts = test_cache["gts"]
    msks = test_cache["msks"]

    flat = pred_maps.reshape(n_total, -1)
    img_scores = np.partition(flat, -50, axis=1)[:, -50:].mean(axis=1)

    img_auc = round(float(roc_auc_score(gts, img_scores)) * 100.0, 2)
    px_auc = round(float(roc_auc_score(msks.reshape(-1), pred_maps.reshape(-1))) * 100.0, 2)
    px_ap = round(float(average_precision_score(msks.reshape(-1), pred_maps.reshape(-1))) * 100.0, 2)
    px_pro = round(float(es.pixel_pro(msks, pred_maps)) * 100.0, 2)
    rec_fpr1, det_fpr1 = compute_region_recall_at_fpr(msks, pred_maps, target_fpr=0.01)
    rec_fpr5, _ = compute_region_recall_at_fpr(msks, pred_maps, target_fpr=0.05)

    return {
        "Image-AUROC": img_auc,
        "Pixel-AUROC": px_auc,
        "Pixel-AUPRO": px_pro,
        "Pixel-AP": px_ap,
        "RegRecall@FPR1%": round(rec_fpr1, 2),
        "RegDet30@FPR1%": round(det_fpr1, 2),
        "RegRecall@FPR5%": round(rec_fpr5, 2),
    }


def plot_pareto_curves(curve_df: pd.DataFrame, split_tag: str, out_path: str):
    classes = list(curve_df["classname"].unique())
    n_cls = len(classes)
    ncols = min(3, n_cls)
    nrows = int(math.ceil(n_cls / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.4 * nrows), squeeze=False)

    styles = {
        "No Guidance (eta=0)": ("#111111", "s", "--"),
        "Fixed Gaussian Sweep": ("#d95f02", "o", "-"),
        "Closed-Form Radial (StepB-Box)": ("#1b9e77", "^", "-."),
        "Closed-Form Directional (StepB-Box)": ("#7570b3", "D", "-"),
        "Closed-Form Directional (Full-Box)": ("#e7298a", "v", ":"),
    }

    for idx, cls in enumerate(classes):
        ax = axes[idx // ncols][idx % ncols]
        sub = curve_df[(curve_df["classname"] == cls) & (curve_df["synth_split"] == split_tag)]
        for fam, (color, marker, ls) in styles.items():
            fsub = sub[sub["family"] == fam].sort_values("inmask_leakage_1e3", ascending=False)
            if len(fsub) == 0:
                continue
            if len(fsub) == 1:
                ax.scatter(fsub["inmask_leakage_1e3"], fsub["normal_edge_mse_1e3"], color=color, marker=marker, s=65, zorder=5, label=fam)
            else:
                ax.plot(fsub["inmask_leakage_1e3"], fsub["normal_edge_mse_1e3"], color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=5, label=fam)
        ax.set_title(f"{cls} ({split_tag})", fontsize=11, fontweight="bold")
        ax.set_xlabel("In-Mask Anomaly Leakage Energy (x1e-3, lower=better)")
        ax.set_ylabel("Normal Edge Recon MSE (x1e-3, lower=better)")
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=7.5, loc="best")

    for idx in range(n_cls, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def df_to_markdown(df: pd.DataFrame, float_decimals: int = 4) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = []
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    cells.append("nan")
                else:
                    cells.append(f"{float(v):.{float_decimals}f}")
            else:
                cells.append(str(v))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + body)


def write_markdown_report(out_dir: str, p0_res: Dict, curve_df: pd.DataFrame, test_df: pd.DataFrame):
    s = p0_res["summary"]
    md_path = os.path.join(out_dir, "P0_P1_核验与频带增益实测报告.md")

    # Aggregate mean across evaluated classes per method variant
    metric_cols = ["Image-AUROC", "Pixel-AUROC", "Pixel-AUPRO", "Pixel-AP", "RegRecall@FPR1%", "RegDet30@FPR1%", "RegRecall@FPR5%"]
    mean_test = test_df.groupby("variant", sort=False)[metric_cols].mean().reset_index()

    lines = [
        "# P0 实现核验与 P1 同噪声闭式频带增益实测报告",
        "",
        "## 一、 P0 配置、等价性与梯度隔离核验结果",
        "",
        "### 1.1 配置参数与输入值域实测核对",
        f"- **MVTec / VisA 配置文件**：`{s['mvtec_config']}` / `{s['visa_config']}`",
        f"- **输入图像真实值域**：训练干净图 `{s['train_clean_range']}`、训练合成图 `{s['train_aug_range']}`、测试图 `{s['test_img_range']}`（确认为 `[0, 1]`，因此冻结 ResNet-18 入口 `clamp(0, 1)` 未压平正常图像半轴）。",
        f"- **噪声日程与推理有效步长**：`beta_schedule = {s['beta_schedule']}` (`T={s['T']}`)，在 `t = {s['eval_normal_t']}` 处：",
        f"  - $\\bar{{\\alpha}}_{{200}} = {s['alpha_bar_200']:.6f}$，$\\sqrt{{\\bar{{\\alpha}}_{{200}}}} = {s['sqrt_alpha_bar_200']:.6f}$，$\\sqrt{{1-\\bar{{\\alpha}}_{{200}}}} = {s['sqrt_one_minus_alpha_bar_200']:.6f}$",
        f"  - $w(200) = {s['w_200']}$，$\\rho = {s['fd_ngd_mix_rho']}$，`residual_scale` $= {s['single_path_residual_scale']}$ $\\Rightarrow$ **有效步长 $\\eta_{{200}} = {s['eta_200']:.6f}$**",
        f"- **单次前向钩子实测**：训练步 UNet 调用次数 = **`{s['train_unet_calls_per_step']}`**，推理步 UNet 调用次数 = **`{s['eval_unet_calls_per_step']}`**（双路径对照为 `{s['dual_eval_unet_calls_per_step']}`）。",
        f"- **参数量精确统计**：UNet 可训练 `{s['unet_trainable_params']:,}`；原分割网 `{s['seg_legacy_trainable_params']:,}`；`DPR` 适配器新增 `{s['dpr_adapters_trainable_params']:,}`；`MRFA-Head` 净增 `{s['mrfa_head_net_params']:,}`；冻结 ResNet-18 共 `{s['frozen_resnet18_params']:,}`（可训练 `{s['frozen_resnet18_trainable']}`，写入 `state_dict` = `{s['resnet18_in_seg_state_dict']}`）。",
        "",
        "### 1.2 `self` 模式与无修正 `C(u)` 最终输出等价性实证",
        "",
        df_to_markdown(p0_res["equiv_df"], float_decimals=6),
        "",
        "### 1.3 分割损失与正常感知损失的反向梯度流实测",
        "",
        df_to_markdown(p0_res["grad_df"], float_decimals=6),
        "",
        "## 二、 P1 真实缺陷测试集定位对比（固定同一训练权重，仅切换推理频谱引导）",
        "",
        "### 2.1 评测类别整体均值",
        "",
        df_to_markdown(mean_test, float_decimals=2),
        "",
        "### 2.2 逐类别详细指标",
        "",
        df_to_markdown(test_df, float_decimals=2),
        "",
        "## 三、 保真–泄漏曲线与伪影检查文件索引",
        "- 留出集（Perlin+DTD 同分布扰动）保真–泄漏 Pareto 图：`fidelity_leakage_pareto_perlin.png`",
        "- 留出集（CutPaste/色斑 异分布扰动）保真–泄漏 Pareto 图：`fidelity_leakage_pareto_ood.png`",
        "- 完整曲线数值表：`p1_fidelity_leakage_curves.csv`",
    ]
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[Saved] Markdown report -> {md_path}")


def main():
    parser = argparse.ArgumentParser(description="P0 Audit & P1 Paired Same-Noise Closed-Form Spectral Gain PoC")
    parser.add_argument("--mvtec-config", default="args/args_paper_stepB_fdngd_dpr_mrfa_mvtec_allcls.json")
    parser.add_argument("--visa-config", default="args/args_paper_stepB_fdngd_dpr_mrfa_visa_allcls.json")
    parser.add_argument(
        "--classes",
        default="carpet,grid,screw,transistor,pcb1,chewinggum",
        help="Comma-separated representative classes covering texture, periodic, fine, structural, PCB, and low-contrast",
    )
    parser.add_argument("--fit-max-images", type=int, default=180, help="Max 80%% normal train images used to fit h_b*")
    parser.add_argument("--val-max-images", type=int, default=45, help="Max held-out 20%% normal train images for Pareto curve")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="outputs_mamba_recon/p0_p1_verification")
    args_cli = parser.parse_args()

    os.makedirs(args_cli.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    # Step 1: Run P0 Audit
    p0_res = run_p0_audit(args_cli.mvtec_config, args_cli.visa_config, device, args_cli.out_dir)

    # Step 2: Run P1 Closed-Form Spectral Gain & Evaluation per class
    classes = [c.strip() for c in args_cli.classes.split(",") if c.strip()]
    curve_rows = []
    test_rows = []

    print("\n" + "=" * 88)
    print(f"[P1] Fitting Paired Same-Noise Spectral Gains & Evaluating on {len(classes)} Classes: {classes}")
    print("=" * 88)

    for cls in classes:
        t0 = time.perf_counter()
        cfg = load_config_for_class(cls, args_cli.mvtec_config, args_cli.visa_config)
        unet_model, seg_model, ddpm = build_models_from_args(cfg, device, dpr_perc_enable=False)
        ck_path, best_ep = load_best_checkpoint_into(unet_model, seg_model, cfg, cls, device)

        t_eval = int(cfg["eval_normal_t"])
        betas = get_beta_schedule(cfg["T"], cfg["beta_schedule"])
        ab_t = float(np.cumprod(1.0 - betas, axis=0)[t_eval])
        w_sched = float(cfg["guidance_timestep_schedule_w_mid"])
        cond_w = float(cfg["condition_w"]) * float(cfg["single_path_condition_w_scale"])
        stepb_res_scale = float(cfg["single_path_residual_scale"])
        eta_stepb = (1.0 - ab_t) * stepb_res_scale * cond_w * w_sched
        full_box_res_scale = 1.0 / max(1e-6, (1.0 - ab_t) * cond_w * w_sched)  # makes eta_eff = 1.0

        # Strictly disjoint 80% Fit / 20% Held-Out split of normal training image_paths
        tr_ds, _, _ = build_datasets(cfg, cls)
        all_paths = sorted(list(tr_ds.image_paths))
        split_idx = max(1, int(len(all_paths) * 0.8))
        fit_paths = all_paths[:split_idx][: args_cli.fit_max_images]
        val_paths = all_paths[split_idx:][: args_cli.val_max_images]

        set_seed(args_cli.seed)
        rng_fit = np.random.default_rng(args_cli.seed + 11)
        rng_val_id = np.random.default_rng(args_cli.seed + 23)
        rng_val_ood = np.random.default_rng(args_cli.seed + 37)

        fit_pairs = [make_perlin_anomaly_pair(tr_ds, *load_clean_and_thresh(tr_ds, p), rng_fit) for p in fit_paths]
        val_pairs_perlin = [make_perlin_anomaly_pair(tr_ds, *load_clean_and_thresh(tr_ds, p), rng_val_id) for p in val_paths]
        val_pairs_ood = [make_ood_structural_pair(*load_clean_and_thresh(tr_ds, p)[:2], rng_val_ood) for p in val_paths]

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

        # Fit closed-form spectral statistics on 80% normal train split
        stats = fit_closed_form_spectral_stats(
            unet_model, ddpm, fit_pairs, t_eval, band_info, device, batch_size=args_cli.batch_size, seed=args_cli.seed
        )

        # Cache UNet outputs on held-out 20% splits (both Perlin+DTD and OOD Structural/Blotch)
        cache_perlin = precompute_heldout_unet_cache(unet_model, ddpm, val_pairs_perlin, t_eval, device, seed=1001, batch_size=args_cli.batch_size)
        cache_ood = precompute_heldout_unet_cache(unet_model, ddpm, val_pairs_ood, t_eval, device, seed=2002, batch_size=args_cli.batch_size)

        # Evaluate Fidelity-Leakage-Spillover Pareto sweeps
        pareto_specs = [("No Guidance (eta=0)", "eta=0", ones_mask, 0.0)]
        for gs in [0.25, 0.50, 0.75, 1.0, 1.5, 2.0]:
            pareto_specs.append(("Fixed Gaussian Sweep", f"scale={gs}", gauss_mask, gs))
        for lam in [0.0, 1.0, 5.0, 15.0, 40.0, 120.0]:
            h_rad = solve_band_gain_2d(stats, lam=lam, mode="radial", h_min=1.0 - eta_stepb, h_max=1.0)
            m_rad = (1.0 - (1.0 - h_rad) / eta_stepb).clamp(0.0, 1.0)
            pareto_specs.append(("Closed-Form Radial (StepB-Box)", f"lam={lam}", m_rad, stepb_res_scale))

            h_dir = solve_band_gain_2d(stats, lam=lam, mode="directional", h_min=1.0 - eta_stepb, h_max=1.0)
            m_dir = (1.0 - (1.0 - h_dir) / eta_stepb).clamp(0.0, 1.0)
            pareto_specs.append(("Closed-Form Directional (StepB-Box)", f"lam={lam}", m_dir, stepb_res_scale))

            h_dir_full = solve_band_gain_2d(stats, lam=lam, mode="directional", h_min=0.0, h_max=1.0)
            pareto_specs.append(("Closed-Form Directional (Full-Box)", f"lam={lam}", h_dir_full, full_box_res_scale))

        for split_tag, h_cache in [("HeldOut-Perlin", cache_perlin), ("HeldOut-OOD-Struct", cache_ood)]:
            for fam, param_tag, m_tensor, r_sc in pareto_specs:
                fl_metrics = evaluate_fidelity_leakage_point(ddpm, h_cache, t_eval, m_tensor, r_sc, cond_w, w_sched, device)
                curve_rows.append(
                    {
                        "classname": cls,
                        "synth_split": split_tag,
                        "family": fam,
                        "param": param_tag,
                        **fl_metrics,
                    }
                )

        # Evaluate Real Official Test Set Localization
        test_cache = precompute_test_unet_cache(unet_model, ddpm, cfg, cls, t_eval, device, seed=args_cli.seed)

        test_specs = [
            ("1. No Guidance (eta=0)", ones_mask, 0.0),
            ("2. Fixed Gaussian (Step B Default, scale=0.5)", gauss_mask, stepb_res_scale),
        ]
        for lam in [2.0, 10.0, 30.0]:
            h_rad = solve_band_gain_2d(stats, lam=lam, mode="radial", h_min=1.0 - eta_stepb, h_max=1.0)
            m_rad = (1.0 - (1.0 - h_rad) / eta_stepb).clamp(0.0, 1.0)
            test_specs.append((f"3. Closed-Form Radial (StepB-Box, lam={lam:g})", m_rad, stepb_res_scale))

        for lam in [2.0, 10.0, 30.0]:
            h_dir = solve_band_gain_2d(stats, lam=lam, mode="directional", h_min=1.0 - eta_stepb, h_max=1.0)
            m_dir = (1.0 - (1.0 - h_dir) / eta_stepb).clamp(0.0, 1.0)
            test_specs.append((f"4. Closed-Form Directional (StepB-Box, lam={lam:g})", m_dir, stepb_res_scale))

        for lam in [5.0, 20.0]:
            h_dir_full = solve_band_gain_2d(stats, lam=lam, mode="directional", h_min=0.0, h_max=1.0)
            test_specs.append((f"5. Closed-Form Directional (Full-Box, lam={lam:g})", h_dir_full, full_box_res_scale))

        print(f"\n[{cls}] (best_ep={best_ep}, fit_n={len(fit_pairs)}, heldout_n={len(val_pairs_perlin)}, test_n={len(test_cache['gts'])})")
        for v_name, m_tensor, r_sc in test_specs:
            tm = evaluate_real_test_variant(
                ddpm, seg_model, cfg, test_cache, t_eval, m_tensor, r_sc, cond_w, w_sched, device, batch_size=args_cli.batch_size
            )
            test_rows.append({"classname": cls, "variant": v_name, **tm})
            print(
                f"  {v_name:48s} | ImgAUC={tm['Image-AUROC']:5.1f} | PxAUC={tm['Pixel-AUROC']:5.1f} | "
                f"PxPRO={tm['Pixel-AUPRO']:5.1f} | PxAP={tm['Pixel-AP']:5.1f} | Rec@1%FPR={tm['RegRecall@FPR1%']:5.1f}"
            )

        print(f"  -> Done {cls} in {time.perf_counter() - t0:.1f}s")
        del unet_model, seg_model, test_cache, cache_perlin, cache_ood
        torch.cuda.empty_cache()

    curve_df = pd.DataFrame(curve_rows)
    test_df = pd.DataFrame(test_rows)
    curve_df.to_csv(os.path.join(args_cli.out_dir, "p1_fidelity_leakage_curves.csv"), index=False)
    test_df.to_csv(os.path.join(args_cli.out_dir, "p1_real_test_metrics.csv"), index=False)

    plot_pareto_curves(curve_df, "HeldOut-Perlin", os.path.join(args_cli.out_dir, "fidelity_leakage_pareto_perlin.png"))
    plot_pareto_curves(curve_df, "HeldOut-OOD-Struct", os.path.join(args_cli.out_dir, "fidelity_leakage_pareto_ood.png"))
    write_markdown_report(args_cli.out_dir, p0_res, curve_df, test_df)


if __name__ == "__main__":
    main()
