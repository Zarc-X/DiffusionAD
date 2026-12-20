import argparse
import contextlib
import csv
import os
import json
import random
import shutil
import time
import tempfile
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from data.dataset_beta_thresh import (
    MVTecTrainDataset,
    MVTecTestDataset,
    VisATrainDataset,
    VisATestDataset,
    DAGMTrainDataset,
    DAGMTestDataset,
    MPDDTestDataset,
    MPDDTrainDataset,
)
from models.DDPM import GaussianDiffusionModel, get_beta_schedule
from models.Recon_subnetwork_mamba import UNetModelMamba, MAMBA_AVAILABLE
from models.Seg_subnetwork import SegmentationSubNetwork


SUMMARY_COLUMNS = [
    "classname",
    "Image-AUROC",
    "Pixel-AUROC",
    "Image-AP",
    "Pixel-AP",
    "Image-F1",
    "Pixel-F1",
    "Image-BestThreshold",
    "Pixel-BestThreshold",
    "Eval-FPS",
    "Eval-ms-per-img",
    "epoch",
    "recon_mamba_mode",
]

LEGACY_SUMMARY_COLUMNS = [
    "classname",
    "Image-AUROC",
    "Pixel-AUROC",
    "epoch",
    "recon_mamba_mode",
]


def resolve_config_path(config_arg: str) -> str:
    """Resolve config path with fallbacks for args/ directory usage."""
    candidates = []
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cwd = os.getcwd()

    if os.path.isabs(config_arg):
        candidates.append(config_arg)
    else:
        base_name = os.path.basename(config_arg)
        candidates.extend(
            [
                config_arg,
                os.path.join(cwd, config_arg),
                os.path.join(script_dir, config_arg),
            ]
        )
        # If user passes "args_mamba_low.json", also try "args/args_mamba_low.json".
        if not config_arg.startswith("args/"):
            candidates.extend(
                [
                    os.path.join("args", base_name),
                    os.path.join(cwd, "args", base_name),
                    os.path.join(script_dir, "args", base_name),
                ]
            )

    deduped = []
    seen = set()
    for c in candidates:
        c_norm = os.path.normpath(c)
        if c_norm not in seen:
            deduped.append(c_norm)
            seen.add(c_norm)

    for c in deduped:
        if os.path.exists(c):
            return c

    raise FileNotFoundError(
        f"Config file not found: {config_arg}. Tried: {deduped}"
    )


def defaultdict_from_json(json_dict):
    dd = defaultdict(str)
    dd.update(json_dict)
    return dd


def normalize_summary_csv(csv_path: str):
    """
    Normalize summary CSV to a single schema with headers.

    Supports:
    - legacy rows with 5 fields: classname,image_auroc,pixel_auroc,epoch,mode
    - new rows with 13 fields matching SUMMARY_COLUMNS order
    """
    if not os.path.exists(csv_path):
        return

    with open(csv_path, "r", newline="") as f:
        rows = list(csv.reader(f))

    if not rows:
        return

    header_present = rows[0] == SUMMARY_COLUMNS
    data_rows = rows[1:] if header_present else rows

    has_legacy_or_malformed = False
    normalized_rows = []
    for row in data_rows:
        if not row:
            continue
        if row == SUMMARY_COLUMNS:
            continue

        if len(row) == len(SUMMARY_COLUMNS):
            rec = dict(zip(SUMMARY_COLUMNS, row))
        elif len(row) == len(LEGACY_SUMMARY_COLUMNS):
            has_legacy_or_malformed = True
            rec = {k: np.nan for k in SUMMARY_COLUMNS}
            rec["classname"] = row[0]
            rec["Image-AUROC"] = row[1]
            rec["Pixel-AUROC"] = row[2]
            rec["epoch"] = row[3]
            rec["recon_mamba_mode"] = row[4]
        else:
            has_legacy_or_malformed = True
            padded = row[: len(SUMMARY_COLUMNS)] + [""] * (len(SUMMARY_COLUMNS) - len(row))
            rec = dict(zip(SUMMARY_COLUMNS, padded))

        normalized_rows.append(rec)

    if header_present and not has_legacy_or_malformed:
        return

    backup_path = f"{csv_path}.bak_{int(time.time())}"
    shutil.copy2(csv_path, backup_path)

    normalized_df = pd.DataFrame(normalized_rows, columns=SUMMARY_COLUMNS)
    normalized_df.to_csv(csv_path, index=False)
    print(f"[CSV MIGRATION] normalized summary file: {csv_path}")
    print(f"[CSV MIGRATION] backup saved to: {backup_path}")


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=4, logits=False, reduce=True):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.logits = logits
        self.reduce = reduce

    def forward(self, inputs, targets):
        if self.logits:
            bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        else:
            bce_loss = F.binary_cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-bce_loss)
        f_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return torch.mean(f_loss) if self.reduce else f_loss


def safe_auroc(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return round(roc_auc_score(y_true, y_score), 3) * 100


def safe_ap(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return round(average_precision_score(y_true, y_score), 3) * 100


def safe_best_f1(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return float("nan"), float("nan")

    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    denom = precision + recall
    f1_scores = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    best_idx = int(np.nanargmax(f1_scores))
    best_f1 = round(float(f1_scores[best_idx]), 3) * 100

    if thresholds.size == 0:
        best_threshold = float("nan")
    else:
        threshold_idx = min(best_idx, thresholds.size - 1)
        best_threshold = round(float(thresholds[threshold_idx]), 6)

    return best_f1, best_threshold


def get_arg_int(args, key, default):
    value = args[key]
    if value == "" or value is None:
        return default
    return int(value)


def get_arg_float(args, key, default):
    value = args[key]
    if value == "" or value is None:
        return default
    return float(value)


def get_arg_bool(args, key, default):
    value = args[key]
    if value == "" or value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def set_global_seed(seed_value: int, deterministic: bool = True):
    os.environ["PYTHONHASHSEED"] = str(seed_value)

    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_monitor_score(metrics, args):
    weighted_terms = [
        ("image_auroc", get_arg_float(args, "early_stop_w_image_auroc", 1.0)),
        ("pixel_auroc", get_arg_float(args, "early_stop_w_pixel_auroc", 1.0)),
        ("image_ap", get_arg_float(args, "early_stop_w_image_ap", 1.0)),
        ("pixel_ap", get_arg_float(args, "early_stop_w_pixel_ap", 1.0)),
        ("image_f1", get_arg_float(args, "early_stop_w_image_f1", 1.0)),
        ("pixel_f1", get_arg_float(args, "early_stop_w_pixel_f1", 1.0)),
    ]

    score = 0.0
    used_count = 0
    for metric_name, weight in weighted_terms:
        if weight == 0:
            continue
        value = metrics.get(metric_name, float("nan"))
        if np.isfinite(value):
            score += weight * float(value)
            used_count += 1

    if used_count == 0:
        return float("-inf")
    return score


def configure_runtime_environment(args):
    requested_tmp = args["mp_tmp_root"]
    if requested_tmp:
        tmp_root = requested_tmp
    elif os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK | os.X_OK):
        tmp_root = "/dev/shm/diffusionad_mp_tmp"
    else:
        tmp_root = os.path.join(os.getcwd(), ".diffusionad_mp_tmp")

    os.makedirs(tmp_root, exist_ok=True)
    os.environ["TMPDIR"] = tmp_root
    os.environ["TMP"] = tmp_root
    os.environ["TEMP"] = tmp_root
    tempfile.tempdir = tmp_root

    sharing_strategy = args["torch_sharing_strategy"] if args["torch_sharing_strategy"] else "file_system"
    try:
        torch.multiprocessing.set_sharing_strategy(sharing_strategy)
    except RuntimeError as e:
        print(f"[runtime] warning: failed to set torch sharing strategy to {sharing_strategy}: {e}")

    print(f"[runtime] tmpdir={tmp_root}, torch_sharing_strategy={sharing_strategy}")


def get_seg_in_channels(args):
    in_ch = get_arg_int(args, "channels", 3)
    mode = str(args.get("seg_input_mode", "concat")).strip().lower()
    if mode in {"concat_abs_diff", "concat_diff", "9ch"}:
        return in_ch * 3
    return in_ch * 2


def build_seg_input(image, pred_x0, args):
    mode = str(args.get("seg_input_mode", "concat")).strip().lower()
    if mode in {"concat_abs_diff", "concat_diff", "9ch"}:
        diff = (image - pred_x0).abs()
        return torch.cat((image, pred_x0, diff), dim=1)
    return torch.cat((image, pred_x0), dim=1)


def calc_ldb_align_loss(seg_model, anomaly_mask):
    raw_seg = seg_model.module if hasattr(seg_model, "module") else seg_model
    cos_dists = raw_seg.get_last_ldb_cos_dists() if hasattr(raw_seg, "get_last_ldb_cos_dists") else None
    if not cos_dists:
        return None

    losses = []
    for cos_map in cos_dists:
        if anomaly_mask is not None:
            fg = anomaly_mask.to(dtype=cos_map.dtype, device=cos_map.device)
            if fg.ndim == 3:
                fg = fg.unsqueeze(1)
            if fg.shape[-2:] != cos_map.shape[-2:]:
                fg = F.interpolate(fg.float(), size=cos_map.shape[-2:], mode="bilinear", align_corners=False)
            bg = (1.0 - fg.clamp(0.0, 1.0)).clamp(0.0, 1.0)
            denom = bg.sum()
            if denom > 1e-6:
                losses.append((cos_map * bg).sum() / (denom + 1e-6))
            else:
                losses.append(cos_map.new_zeros(()))
        else:
            losses.append(cos_map.mean())
    return torch.stack(losses, dim=0).mean()


def evaluate(testing_dataset_loader, args, unet_model, seg_model, sub_class, device):
    unet_model.eval()
    seg_model.eval()
    os.makedirs(f'{args["output_path"]}/metrics/ARGS={args["arg_num"]}/{sub_class}/', exist_ok=True)

    in_channels = args["channels"]
    betas = get_beta_schedule(args["T"], args["beta_schedule"])
    ddpm_sample = GaussianDiffusionModel(
        args["img_size"],
        betas,
        loss_weight=args["loss_weight"],
        loss_type=args["loss-type"],
        noise=args["noise_fn"],
        img_channels=in_channels,
    )

    total_image_pred = np.array([])
    total_image_gt = np.array([])
    total_pixel_gt = np.array([])
    total_pixel_pred = np.array([])
    total_infer_time = 0.0
    total_images = 0

    with torch.no_grad():
        tbar = tqdm(testing_dataset_loader, desc=f"{sub_class} Eval", leave=False)
        for sample in tbar:
            image = sample["image"].to(device)
            target = sample["has_anomaly"].to(device)
            gt_mask = sample["mask"].to(device)

            normal_t_tensor = torch.tensor([args["eval_normal_t"]], device=image.device).repeat(image.shape[0])
            noiser_t_tensor = torch.tensor([args["eval_noisier_t"]], device=image.device).repeat(image.shape[0])

            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_start = time.perf_counter()

            (
                _loss,
                pred_x_0_condition,
                _pred_x_0_normal,
                _pred_x_0_noisier,
                _x_normal_t,
                _x_noiser_t,
                _pred_x_t_noisier,
            ) = ddpm_sample.norm_guided_one_step_denoising_eval(unet_model, image, normal_t_tensor, noiser_t_tensor, args)

            bridge_feats = unet_model.get_bridge_features() if hasattr(unet_model, "get_bridge_features") else None
            pred_mask = seg_model(build_seg_input(image, pred_x_0_condition, args), bridge_features=bridge_feats)
            out_mask = pred_mask

            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_end = time.perf_counter()

            total_infer_time += infer_end - infer_start
            total_images += int(image.shape[0])
            if total_infer_time > 0:
                tbar.set_postfix(fps=f"{(total_images / total_infer_time):.2f}")

            topk_out_mask = torch.flatten(out_mask[0], start_dim=1)
            topk_out_mask = torch.topk(topk_out_mask, 50, dim=1, largest=True)[0]
            top50_score = torch.mean(topk_out_mask)
            img_logit = seg_model.get_last_image_logit() if hasattr(seg_model, "get_last_image_logit") else None
            if img_logit is not None:
                score_alpha = get_arg_float(args, "seg_img_score_alpha", 0.5)
                head_prob = torch.sigmoid(img_logit[0]).view_as(top50_score)
                image_score = (1.0 - score_alpha) * top50_score + score_alpha * head_prob
            else:
                image_score = top50_score

            total_image_pred = np.append(total_image_pred, image_score.detach().cpu().numpy())
            total_image_gt = np.append(total_image_gt, target[0].detach().cpu().numpy())

            flatten_pred_mask = out_mask[0].flatten().detach().cpu().numpy()
            flatten_gt_mask = gt_mask[0].flatten().detach().cpu().numpy().astype(int)
            total_pixel_gt = np.append(total_pixel_gt, flatten_gt_mask)
            total_pixel_pred = np.append(total_pixel_pred, flatten_pred_mask)

    metrics = {
        "image_auroc": safe_auroc(total_image_gt, total_image_pred),
        "pixel_auroc": safe_auroc(total_pixel_gt, total_pixel_pred),
        "image_ap": safe_ap(total_image_gt, total_image_pred),
        "pixel_ap": safe_ap(total_pixel_gt, total_pixel_pred),
    }
    metrics["image_f1"], metrics["image_f1_threshold"] = safe_best_f1(total_image_gt, total_image_pred)
    metrics["pixel_f1"], metrics["pixel_f1_threshold"] = safe_best_f1(total_pixel_gt, total_pixel_pred)

    if total_infer_time > 0:
        metrics["fps"] = total_images / total_infer_time
    else:
        metrics["fps"] = float("nan")

    if total_images > 0:
        metrics["ms_per_img"] = (total_infer_time / total_images) * 1000.0
    else:
        metrics["ms_per_img"] = float("nan")

    return metrics


def save_models(
    unet_model,
    seg_model,
    args,
    final,
    epoch,
    sub_class,
    optimizer_ddpm=None,
    optimizer_seg=None,
    scheduler_seg=None,
):
    save_path = (
        f'{args["output_path"]}/model/diff-params-ARGS={args["arg_num"]}/{sub_class}/'
        f'params-{final}.pt'
    )
    payload = {
        "n_epoch": epoch,
        "unet_model_state_dict": unet_model.state_dict(),
        "seg_model_state_dict": seg_model.state_dict(),
        "args": args,
    }
    if optimizer_ddpm is not None:
        payload["optimizer_ddpm_state_dict"] = optimizer_ddpm.state_dict()
    if optimizer_seg is not None:
        payload["optimizer_seg_state_dict"] = optimizer_seg.state_dict()
    if scheduler_seg is not None:
        payload["scheduler_seg_state_dict"] = scheduler_seg.state_dict()
    tmp_path = f"{save_path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, save_path)


def is_class_completed(args, sub_class, class_type):
    model_dir = f'{args["output_path"]}/model/diff-params-ARGS={args["arg_num"]}/{sub_class}'
    last_ckpt = os.path.join(model_dir, "params-last.pt")
    best_ckpt = os.path.join(model_dir, "params-best.pt")
    done_flag = os.path.join(model_dir, ".completed")
    need_last = get_arg_bool(args, "save_last_checkpoint", True)
    out_csv = (
        f'{args["output_path"]}/metrics/ARGS={args["arg_num"]}/'
        f'{args["eval_normal_t"]}_{args["eval_noisier_t"]}t_{args["condition_w"]}_'
        f'{class_type}_image_pixel_auroc_train_mamba.csv'
    )
    has_ckpt = os.path.exists(done_flag) or (
        os.path.exists(best_ckpt) and ((not need_last) or os.path.exists(last_ckpt))
    )
    if not (has_ckpt and os.path.exists(out_csv)):
        return False
    try:
        df = pd.read_csv(out_csv)
        return sub_class in set(df["classname"].astype(str).tolist())
    except Exception:
        return False


@contextlib.contextmanager
def _preserve_all_rng_states():
    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def calibrate_cf_ngd_table(unet_model, ddpm_sample, train_dataset, args, epoch: int, device: torch.device):
    """
    Periodically fits the closed-form radial spectral gain table h_b*(t) across anchor timesteps
    using paired same-(t, eps) reconstructions (N, A) on normal training images without touching test data
    or perturbing global training RNG states.
    """
    raw_model = unet_model.module if hasattr(unet_model, "module") else unet_model
    if not getattr(raw_model, "cf_ngd_enable", False):
        return

    lam = get_arg_float(args, "cf_ngd_lambda", 15.0)
    max_fit = max(16, get_arg_int(args, "cf_ngd_fit_samples", 96))
    batch_sz = max(4, min(16, get_arg_int(args, "Batch_Size", 8) * 2))
    ema_alpha = get_arg_float(args, "cf_ngd_table_ema", 0.5)

    all_paths = sorted(list(train_dataset.image_paths))
    h, w = train_dataset.resize_shape[0], train_dataset.resize_shape[1]
    n_dtd = len(train_dataset.anomaly_source_paths)

    with _preserve_all_rng_states(), torch.no_grad():
        cal_seed = get_arg_int(args, "seed", 42) + 1009 * (epoch + 1)
        random.seed(cal_seed)
        np.random.seed(cal_seed % (2**31 - 1))
        torch.manual_seed(cal_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cal_seed)

        if len(all_paths) > max_fit:
            chosen_paths = random.sample(all_paths, max_fit)
        else:
            chosen_paths = all_paths

        pairs_n, pairs_a = [], []
        for img_path in chosen_paths:
            bgr = cv2.imread(img_path)
            if bgr is None:
                continue
            rgb_u8 = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dsize=(w, h))
            if hasattr(train_dataset, "get_foreground_mvtec"):
                thr_path = train_dataset.get_foreground_mvtec(img_path)
            else:
                thr_path = train_dataset.get_foreground(img_path)
            thr = cv2.imread(thr_path, 0)
            thr_f = (
                np.ones((h, w), dtype=np.float32)
                if thr is None
                else cv2.resize(thr, dsize=(w, h)).astype(np.float32) / 255.0
            )
            img_f = rgb_u8.astype(np.float32) / 255.0

            got_anom = False
            for _ in range(12):
                anom_p = train_dataset.anomaly_source_paths[random.randrange(n_dtd)]
                aug_f, msk_f, has_a = train_dataset.perlin_synthetic(img_f, thr_f, anom_p, rgb_u8, thr_path)
                if float(has_a[0]) > 0.5 and float(msk_f.sum()) >= 16.0:
                    pairs_n.append(np.transpose(img_f, (2, 0, 1)).astype(np.float32))
                    pairs_a.append(np.transpose(np.clip(aug_f, 0.0, 1.0), (2, 0, 1)).astype(np.float32))
                    got_anom = True
                    break
            if not got_anom:
                # Fallback local contrast patch inside foreground so every pair is non-trivial
                aug_fb = np.clip(cv2.GaussianBlur(img_f, (9, 9), 2.0) + 0.18, 0.0, 1.0).astype(np.float32)
                cy, cx = h // 2, w // 2
                m_fb = np.zeros((h, w, 1), dtype=np.float32)
                m_fb[max(0, cy - 16) : min(h, cy + 16), max(0, cx - 16) : min(w, cx + 16)] = 1.0
                aug_fb = img_f * (1.0 - m_fb) + aug_fb * m_fb
                pairs_n.append(np.transpose(img_f, (2, 0, 1)).astype(np.float32))
                pairs_a.append(np.transpose(aug_fb, (2, 0, 1)).astype(np.float32))

        if len(pairs_n) == 0:
            return

        was_training = unet_model.training
        unet_model.eval()

        anchor_ts = raw_model.cf_anchor_ts
        n_anc, n_bnd = raw_model.cf_gain_table.shape
        n_rad = n_bnd - 1
        fw = w // 2 + 1

        fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32).view(h, 1).expand(h, fw)
        fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32).view(1, fw).expand(h, fw)
        r = torch.sqrt(fx * fx + fy * fy)
        r_max = (0.5 ** 0.5) + 1e-8
        rad_idx = torch.clamp((r / r_max * n_rad).long() + 1, min=1, max=n_rad)
        rad_idx[0, 0] = 0
        b_idx = rad_idx.reshape(-1)

        parseval_w = torch.full((h, fw), 2.0, device=device, dtype=torch.float64)
        parseval_w[:, 0] = 1.0
        if w % 2 == 0:
            parseval_w[:, -1] = 1.0

        new_table = torch.ones((n_anc, n_bnd), device=device, dtype=torch.float32)
        for a_i in range(n_anc):
            t_val = int(round(float(anchor_ts[a_i].item())))
            s_un = torch.zeros((h, fw), device=device, dtype=torch.float64)
            s_uu = torch.zeros((h, fw), device=device, dtype=torch.float64)
            s_dd = torch.zeros((h, fw), device=device, dtype=torch.float64)

            for st in range(0, len(pairs_n), batch_sz):
                n_b = torch.from_numpy(np.stack(pairs_n[st : st + batch_sz], axis=0)).to(device)
                a_b = torch.from_numpy(np.stack(pairs_a[st : st + batch_sz], axis=0)).to(device)
                bsz = n_b.shape[0]
                t_vec = torch.full((bsz,), t_val, device=device, dtype=torch.long)

                eps = torch.randn_like(n_b)
                xt_n = ddpm_sample.sample_q(n_b, t_vec, eps)
                xt_a = ddpm_sample.sample_q(a_b, t_vec, eps)
                eps_cat = unet_model(torch.cat([xt_n, xt_a], dim=0), torch.cat([t_vec, t_vec], dim=0))
                eps_n, eps_a = eps_cat[:bsz], eps_cat[bsz:]

                u_n = ddpm_sample.predict_x_0_from_eps(xt_n, t_vec, eps_n).clamp(-1.0, 1.0)
                u_a = ddpm_sample.predict_x_0_from_eps(xt_a, t_vec, eps_a).clamp(-1.0, 1.0)

                U_n = torch.fft.rfft2(u_n.float(), dim=(-2, -1))
                U_a = torch.fft.rfft2(u_a.float(), dim=(-2, -1))
                N_f = torch.fft.rfft2(n_b.float(), dim=(-2, -1))
                D_f = U_a - U_n

                s_un += (U_n.real * N_f.real + U_n.imag * N_f.imag).to(torch.float64).sum(dim=(0, 1))
                s_uu += (U_n.real.square() + U_n.imag.square()).to(torch.float64).sum(dim=(0, 1))
                s_dd += (D_f.real.square() + D_f.imag.square()).to(torch.float64).sum(dim=(0, 1))

            num_b = torch.zeros(n_bnd, device=device, dtype=torch.float64)
            den_b = torch.zeros(n_bnd, device=device, dtype=torch.float64)
            num_b.scatter_add_(0, b_idx, (parseval_w * s_un).reshape(-1))
            den_b.scatter_add_(0, b_idx, (parseval_w * (s_uu + float(lam) * s_dd)).reshape(-1))
            h_b = (num_b / torch.clamp(den_b, min=1e-12)).clamp(0.0, 1.0)
            h_b[0] = 1.0
            new_table[a_i] = h_b.to(dtype=torch.float32)

        if int(raw_model.cf_table_ready.item()) == 0:
            raw_model.cf_gain_table.copy_(new_table)
            raw_model.cf_table_ready.fill_(1)
        else:
            raw_model.cf_gain_table.lerp_(new_table, float(ema_alpha))

        if was_training:
            unet_model.train()


def train_one_class(training_loader, testing_loader, args, sub_class, class_type, device, allow_resume=True):
    if allow_resume and is_class_completed(args, sub_class, class_type):
        print(
            f"[{sub_class}] Already completed (params-best.pt, params-last.pt, and summary CSV row exist). Skipping."
        )
        return

    in_channels = args["channels"]
    proxy_mode = str(args.get("single_path_proxy_mode", "self")).strip().lower()
    cf_ngd_enable = get_arg_bool(args, "diffusion_single_path", False) and (
        proxy_mode in {"cf_ngd", "cf-ngd", "closed_form_spectral"}
    )
    cf_warmup_epochs = max(0, get_arg_int(args, "cf_ngd_warmup_epochs", 30))
    cf_update_interval = max(1, get_arg_int(args, "cf_ngd_update_interval", 20))
    dual_head_enable = get_arg_bool(args, "single_path_dual_head_enable", False) or (
        get_arg_bool(args, "diffusion_single_path", False)
        and proxy_mode in {"dual_head", "dual-head", "dualhead"}
    )
    ldb_enable = get_arg_bool(args, "ldb_enable", False)
    dpr_enable = get_arg_bool(args, "dpr_enable", False)
    dpr_jump_enable = get_arg_bool(args, "dpr_jump_enable", True)
    dpr_perc_w = get_arg_float(args, "dpr_perceptual_loss_weight", 0.0)
    dpr_norm_diff_enable = get_arg_bool(args, "dpr_norm_diff_enable", False)
    dpr_calib_enable = get_arg_bool(args, "dpr_calib_enable", False)
    seg_detach_recon = get_arg_bool(args, "seg_detach_recon", False)
    cgsc_enable = get_arg_bool(args, "cgsc_enable", False)
    fast_256_enable = get_arg_bool(args, "unet_fast_256_enable", False)
    seg_decoupled_head_enable = get_arg_bool(args, "seg_decoupled_head_enable", False)
    seg_multiscale_out_enable = get_arg_bool(
        args, "seg_multiscale_out_enable", seg_decoupled_head_enable
    )
    seg_multiscale_use_router = get_arg_bool(args, "seg_multiscale_use_router", True)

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
        mamba_d_state=args["mamba_d_state"],
        mamba_d_conv=args["mamba_d_conv"],
        mamba_expand=args["mamba_expand"],
        mamba_dropout=args["mamba_dropout"],
        mamba_bidirectional=bool(args["mamba_bidirectional"]),
        mamba_medium_min_ds=args["mamba_medium_min_ds"],
        mamba_medium_extra_middle=get_arg_bool(args, "mamba_medium_extra_middle", True),
        mamba_medium_broad_coverage=get_arg_bool(args, "mamba_medium_broad_coverage", True),
        mamba_hybrid_gate_init=get_arg_float(args, "mamba_hybrid_gate_init", 0.5),
        mamba_hybrid_gate_learnable=get_arg_bool(args, "mamba_hybrid_gate_learnable", True),
        mamba_hybrid_gate_mode=str(args.get("mamba_hybrid_gate_mode", "scalar")).strip().lower(),
        mamba_hybrid_gate_hidden_ratio=get_arg_float(args, "mamba_hybrid_gate_hidden_ratio", 0.5),
        return_multiscale_features=(
            get_arg_bool(args, "single_path_feature_distill_enable", False)
            and get_arg_bool(args, "diffusion_single_path", False)
        ),
        dual_head_enable=dual_head_enable,
        dual_head_hidden_channels=get_arg_int(args, "single_path_dual_head_hidden_channels", 96),
        dual_head_backbone_grad_scale=get_arg_float(args, "single_path_dual_head_backbone_grad_scale", 0.0),
        cache_bridge_features=ldb_enable,
        cgsc_enable=cgsc_enable,
        cgsc_gate_hidden=get_arg_int(args, "cgsc_gate_hidden", 48),
        cgsc_max_suppress=get_arg_float(args, "cgsc_max_suppress", 0.85),
        fast_256_enable=fast_256_enable,
        fast_256_kernel=get_arg_int(args, "unet_fast_256_kernel", 5),
        cf_ngd_enable=cf_ngd_enable,
        cf_num_anchors=get_arg_int(args, "cf_ngd_num_anchors", 4),
        cf_num_bands=get_arg_int(args, "cf_ngd_num_bands", 65),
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

    seg_model = SegmentationSubNetwork(
        in_channels=get_seg_in_channels(args),
        out_channels=1,
        base_channels=get_arg_int(args, "seg_base_channels", 64),
        arch_mode=str(args.get("seg_arch_mode", "legacy")).strip().lower(),
        decoder_mode=str(args.get("seg_decoder_mode", "legacy")).strip().lower(),
        unet3p_stage_channels=get_arg_int(args, "seg_unet3p_stage_channels", 0),
        boundary_head_enable=get_arg_bool(args, "seg_boundary_head_enable", False),
        boundary_gate_alpha=get_arg_float(args, "seg_boundary_gate_alpha", 0.5),
        norm_mode=str(args.get("seg_norm_mode", "batch")).strip().lower(),
        act_mode=str(args.get("seg_act_mode", "relu")).strip().lower(),
        groupnorm_groups=get_arg_int(args, "seg_groupnorm_groups", 8),
        lite_stem_channels=get_arg_int(args, "seg_lite_stem_channels", 16),
        lite_fuse_channels=get_arg_int(args, "seg_lite_fuse_channels", 0),
        lite_use_context=get_arg_bool(args, "seg_lite_use_context", True),
        lite_context_dilations=str(args.get("seg_lite_context_dilations", "1,2")),
        bottleneck_context_enable=get_arg_bool(args, "seg_bottleneck_context_enable", False),
        bottleneck_context_dilations=str(args.get("seg_bottleneck_context_dilations", "1,2,3")),
        bottleneck_context_use_global=get_arg_bool(args, "seg_bottleneck_context_use_global", True),
        ldb_enable=ldb_enable,
        ldb_enc_channels=unet_model.bridge_enc_channels,
        ldb_dec_channels=unet_model.bridge_dec_channels,
        ldb_proj_channels=get_arg_int(args, "ldb_proj_channels", 128),
        multiscale_out_enable=seg_multiscale_out_enable,
        multiscale_use_router=seg_multiscale_use_router,
        multiscale_router_mode=str(args.get("seg_multiscale_router_mode", "global")),
        decoupled_img_head_enable=seg_decoupled_head_enable,
        dpr_enable=dpr_enable,
        dpr_jump_enable=dpr_jump_enable,
        dpr_mid_channels=get_arg_int(args, "dpr_mid_channels", 96),
        dpr_weights_path=str(args.get("dpr_weights_path", "")),
        dpr_perceptual_loss_enable=(dpr_enable and dpr_perc_w > 0.0),
        dpr_mag_loss_weight=get_arg_float(args, "dpr_mag_loss_weight", 0.0),
        dpr_norm_diff_enable=dpr_norm_diff_enable,
        dpr_calib_enable=dpr_calib_enable,
        dpr_calib_mode=str(args.get("dpr_calib_mode", "zscore")),
    ).to(device)

    optimizer_ddpm = optim.Adam(
        unet_model.parameters(), lr=args["diffusion_lr"], weight_decay=args["weight_decay"]
    )
    trainable_seg_params = [p for p in seg_model.parameters() if p.requires_grad]
    if ldb_enable or seg_decoupled_head_enable or dpr_enable:
        aux_lr = get_arg_float(args, "seg_aux_lr", args["diffusion_lr"])
        base_params, aux_params = [], []
        for pname, p in seg_model.named_parameters():
            if not p.requires_grad:
                continue
            if (
                pname.startswith("ldb_adapters.")
                or pname.startswith("image_anomaly_head.")
                or pname.startswith("dpr_adapters.")
            ):
                aux_params.append(p)
            else:
                base_params.append(p)
        param_groups = [{"params": base_params, "lr": args["seg_lr"]}]
        if len(aux_params) > 0:
            param_groups.append({"params": aux_params, "lr": aux_lr})
        optimizer_seg = optim.Adam(param_groups, weight_decay=args["weight_decay"])
    else:
        optimizer_seg = optim.Adam(
            trainable_seg_params, lr=args["seg_lr"], weight_decay=args["weight_decay"]
        )
    seg_lr_schedule_mode = str(args.get("seg_lr_schedule_mode", "batch")).strip().lower()
    if seg_lr_schedule_mode == "epoch":
        seg_t_max = max(1, get_arg_int(args, "seg_lr_t_max", args["EPOCHS"]))
        seg_eta_min = get_arg_float(args, "seg_lr_eta_min", 1e-6)
    else:
        seg_t_max = max(1, get_arg_int(args, "seg_lr_t_max", 10))
        seg_eta_min = get_arg_float(args, "seg_lr_eta_min", 0.0)
    scheduler_seg = optim.lr_scheduler.CosineAnnealingLR(
        optimizer_seg, T_max=seg_t_max, eta_min=seg_eta_min, last_epoch=-1
    )

    eval_interval = max(1, get_arg_int(args, "eval_interval", 5))
    early_stop_patience = max(0, get_arg_int(args, "early_stop_patience", 0))
    early_stop_min_delta = max(0.0, get_arg_float(args, "early_stop_min_delta", 0.0))
    early_stop_warmup_evals = max(0, get_arg_int(args, "early_stop_warmup_evals", 0))

    loss_focal = BinaryFocalLoss().to(device)
    loss_smL1 = nn.SmoothL1Loss().to(device)
    train_loss_w_noise = get_arg_float(args, "train_loss_w_noise", 1.0)
    train_loss_w_focal = get_arg_float(args, "train_loss_w_focal", 5.0)
    train_loss_w_smooth_l1 = get_arg_float(args, "train_loss_w_smooth_l1", 1.0)

    best_image_auroc = 0.0
    best_pixel_auroc = 0.0
    best_epoch = 0
    best_score = float("-inf")
    no_improve_evals = 0
    eval_count = 0
    early_stopped = False
    last_epoch_ran = 0
    best_eval_metrics = {
        "image_ap": float("nan"),
        "pixel_ap": float("nan"),
        "image_f1": float("nan"),
        "pixel_f1": float("nan"),
        "image_f1_threshold": float("nan"),
        "pixel_f1_threshold": float("nan"),
        "fps": float("nan"),
        "ms_per_img": float("nan"),
    }

    eval_history_csv = (
        f'{args["output_path"]}/metrics/ARGS={args["arg_num"]}/'
        f'{sub_class}_eval_history_mamba.csv'
    )
    model_dir = f'{args["output_path"]}/model/diff-params-ARGS={args["arg_num"]}/{sub_class}'
    resume_ckpt_path = os.path.join(model_dir, "params-resume.pt")
    best_ckpt_path = os.path.join(model_dir, "params-best.pt")

    start_epoch = 0
    if allow_resume:
        ckpt_to_load = None
        if os.path.exists(resume_ckpt_path):
            ckpt_to_load = resume_ckpt_path
        elif os.path.exists(best_ckpt_path):
            ckpt_to_load = best_ckpt_path

        if ckpt_to_load is not None:
            try:
                ckpt = torch.load(ckpt_to_load, map_location=device, weights_only=False)
                unet_model.load_state_dict(ckpt["unet_model_state_dict"])
                seg_model.load_state_dict(ckpt["seg_model_state_dict"])
                if "optimizer_ddpm_state_dict" in ckpt:
                    optimizer_ddpm.load_state_dict(ckpt["optimizer_ddpm_state_dict"])
                if "optimizer_seg_state_dict" in ckpt:
                    optimizer_seg.load_state_dict(ckpt["optimizer_seg_state_dict"])
                if "scheduler_seg_state_dict" in ckpt:
                    scheduler_seg.load_state_dict(ckpt["scheduler_seg_state_dict"])
                start_epoch = int(ckpt.get("n_epoch", 0))
                last_epoch_ran = start_epoch

                if os.path.exists(eval_history_csv) and start_epoch > 0:
                    hist_df = pd.read_csv(eval_history_csv)
                    hist_df = hist_df[hist_df["epoch"] <= start_epoch].drop_duplicates(
                        subset=["epoch"], keep="last"
                    )
                    hist_df.to_csv(eval_history_csv, index=False)
                    for _, row in hist_df.iterrows():
                        eval_count += 1
                        row_metrics = {
                            "image_auroc": float(row["Image-AUROC"]),
                            "pixel_auroc": float(row["Pixel-AUROC"]),
                            "image_ap": float(row["Image-AP"]),
                            "pixel_ap": float(row["Pixel-AP"]),
                            "image_f1": float(row["Image-F1"]),
                            "pixel_f1": float(row["Pixel-F1"]),
                        }
                        row_score = build_monitor_score(row_metrics, args)
                        if np.isfinite(row_score) and (row_score > best_score + early_stop_min_delta):
                            best_score = row_score
                            best_epoch = int(row["epoch"])
                            best_image_auroc = float(row["Image-AUROC"])
                            best_pixel_auroc = float(row["Pixel-AUROC"])
                            no_improve_evals = 0
                            best_eval_metrics = {
                                "image_ap": float(row["Image-AP"]),
                                "pixel_ap": float(row["Pixel-AP"]),
                                "image_f1": float(row["Image-F1"]),
                                "pixel_f1": float(row["Pixel-F1"]),
                                "image_f1_threshold": float(row["Image-BestThreshold"]),
                                "pixel_f1_threshold": float(row["Pixel-BestThreshold"]),
                                "fps": float(row["Eval-FPS"]),
                                "ms_per_img": float(row["Eval-ms-per-img"]),
                            }
                        else:
                            no_improve_evals += 1

                print(
                    f"[{sub_class}] Resumed from {os.path.basename(ckpt_to_load)} at epoch {start_epoch}/{args['EPOCHS']} "
                    f"(best_epoch={best_epoch}, best_score={best_score:.2f}, no_improve_evals={no_improve_evals})."
                )
            except Exception as e:
                print(f"[{sub_class}] Warning: failed to resume from {ckpt_to_load}: {e}. Starting from epoch 0.")
                start_epoch = 0

    if early_stop_patience > 0:
        print(
            f"[{sub_class}] Early stopping enabled: "
            f"patience={early_stop_patience} evals, min_delta={early_stop_min_delta}, "
            f"warmup_evals={early_stop_warmup_evals}, eval_interval={eval_interval}"
        )
        print(
            f"[{sub_class}] Monitor weights: "
            f"img_auc={get_arg_float(args, 'early_stop_w_image_auroc', 1.0)}, "
            f"px_auc={get_arg_float(args, 'early_stop_w_pixel_auroc', 1.0)}, "
            f"img_ap={get_arg_float(args, 'early_stop_w_image_ap', 1.0)}, "
            f"px_ap={get_arg_float(args, 'early_stop_w_pixel_ap', 1.0)}, "
            f"img_f1={get_arg_float(args, 'early_stop_w_image_f1', 1.0)}, "
            f"px_f1={get_arg_float(args, 'early_stop_w_pixel_f1', 1.0)}"
        )
    else:
        print(
            f"[{sub_class}] Early stopping disabled (early_stop_patience=0), "
            f"eval_interval={eval_interval}"
        )

    print(
        f"[{sub_class}] Train loss weights: "
        f"noise={train_loss_w_noise}, focal={train_loss_w_focal}, smooth_l1={train_loss_w_smooth_l1}"
    )

    for epoch in range(start_epoch, args["EPOCHS"]):
        last_epoch_ran = epoch + 1
        if (
            cf_ngd_enable
            and epoch >= cf_warmup_epochs
            and ((epoch - cf_warmup_epochs) % cf_update_interval == 0)
        ):
            t_cal0 = time.perf_counter()
            calibrate_cf_ngd_table(
                unet_model, ddpm_sample, training_loader.dataset, args, epoch=epoch, device=device
            )
            print(
                f"[{sub_class}] Epoch {epoch}: updated CF-NGD radial gain table in {time.perf_counter() - t_cal0:.2f}s"
            )

        unet_model.train()
        seg_model.train()
        train_loss = 0.0

        tbar = tqdm(training_loader, desc=f"{sub_class} Epoch {epoch}", leave=False)
        for sample in tbar:
            clean_image = sample["image"].to(device)
            aug_image = sample["augmented_image"].to(device)
            anomaly_mask = sample["anomaly_mask"].to(device)
            anomaly_label = sample["has_anomaly"].to(device).squeeze()

            has_normal_in_batch = bool((anomaly_label.view(-1) == 0).any())
            unet_grad_ctx = (
                torch.no_grad()
                if (seg_detach_recon and not has_normal_in_batch)
                else contextlib.nullcontext()
            )
            with unet_grad_ctx:
                noise_loss, pred_x0, _normal_t, _x_normal_t, _x_noiser_t = ddpm_sample.norm_guided_one_step_denoising(
                    unet_model,
                    aug_image,
                    anomaly_label,
                    args,
                    clean_x_0=clean_image,
                    anomaly_mask=anomaly_mask,
                )
            bridge_feats = unet_model.get_bridge_features() if hasattr(unet_model, "get_bridge_features") else None
            seg_recon_in = pred_x0.detach() if seg_detach_recon else pred_x0
            pred_mask = seg_model(
                build_seg_input(aug_image, seg_recon_in, args),
                bridge_features=bridge_feats,
                clean_image=clean_image,
                anomaly_label=anomaly_label,
                recon_for_perc=(pred_x0 if seg_detach_recon else None),
            )

            focal_loss = loss_focal(pred_mask, anomaly_mask)
            smL1_loss = loss_smL1(pred_mask, anomaly_mask)
            loss = (
                train_loss_w_noise * noise_loss
                + train_loss_w_focal * focal_loss
                + train_loss_w_smooth_l1 * smL1_loss
            )

            if dpr_enable and dpr_perc_w > 0.0:
                maybe_dpr_perc = seg_model.get_last_dpr_perceptual_loss()
                if maybe_dpr_perc is not None:
                    loss = loss + dpr_perc_w * maybe_dpr_perc

            if ldb_enable:
                ldb_align_w = get_arg_float(args, "ldb_align_loss_weight", 0.25)
                if ldb_align_w > 0.0:
                    maybe_ldb_loss = calc_ldb_align_loss(seg_model, anomaly_mask)
                    if maybe_ldb_loss is not None:
                        loss = loss + ldb_align_w * maybe_ldb_loss

            if seg_decoupled_head_enable:
                img_head_w = get_arg_float(args, "seg_img_head_loss_weight", 0.5)
                img_logit = seg_model.get_last_image_logit()
                if img_head_w > 0.0 and img_logit is not None:
                    img_bce = F.binary_cross_entropy_with_logits(
                        img_logit.view(-1), anomaly_label.float().view(-1)
                    )
                    loss = loss + img_head_w * img_bce

            optimizer_ddpm.zero_grad()
            optimizer_seg.zero_grad()
            loss.backward()
            optimizer_ddpm.step()
            optimizer_seg.step()
            if seg_lr_schedule_mode != "epoch":
                scheduler_seg.step()

            train_loss += float(loss.item())
            del (
                noise_loss,
                pred_x0,
                _normal_t,
                _x_normal_t,
                _x_noiser_t,
                bridge_feats,
                seg_recon_in,
                pred_mask,
                focal_loss,
                smL1_loss,
                loss,
            )
            tbar.set_postfix(loss=f"{train_loss:.3f}")

        if seg_lr_schedule_mode == "epoch":
            scheduler_seg.step()

        if (epoch + 1) % eval_interval == 0:
            eval_metrics = evaluate(
                testing_loader,
                args,
                unet_model,
                seg_model,
                sub_class,
                device,
            )
            eval_count += 1
            temp_image_auroc = eval_metrics["image_auroc"]
            temp_pixel_auroc = eval_metrics["pixel_auroc"]
            monitor_score = build_monitor_score(eval_metrics, args)
            monitor_score_text = f"{monitor_score:.2f}" if np.isfinite(monitor_score) else "nan"

            print(
                f"[{sub_class}] Epoch {epoch + 1}/{args['EPOCHS']} | "
                f"Image-AUROC: {temp_image_auroc:.2f} | Pixel-AUROC: {temp_pixel_auroc:.2f} | "
                f"Image-AP: {eval_metrics['image_ap']:.2f} | Pixel-AP: {eval_metrics['pixel_ap']:.2f} | "
                f"Image-BestF1: {eval_metrics['image_f1']:.2f} | Pixel-BestF1: {eval_metrics['pixel_f1']:.2f} | "
                f"Monitor-Score: {monitor_score_text} | "
                f"FPS: {eval_metrics['fps']:.2f} | ms/img: {eval_metrics['ms_per_img']:.2f}"
            )

            eval_row = {
                "classname": sub_class,
                "class_type": class_type,
                "epoch": epoch + 1,
                "Image-AUROC": temp_image_auroc,
                "Pixel-AUROC": temp_pixel_auroc,
                "Image-AP": eval_metrics["image_ap"],
                "Pixel-AP": eval_metrics["pixel_ap"],
                "Image-F1": eval_metrics["image_f1"],
                "Pixel-F1": eval_metrics["pixel_f1"],
                "Image-BestThreshold": eval_metrics["image_f1_threshold"],
                "Pixel-BestThreshold": eval_metrics["pixel_f1_threshold"],
                "Eval-FPS": eval_metrics["fps"],
                "Eval-ms-per-img": eval_metrics["ms_per_img"],
                "recon_mamba_mode": args["recon_mamba_mode"],
            }
            eval_history_df = pd.DataFrame([eval_row])
            eval_history_df.to_csv(
                eval_history_csv,
                mode="a",
                header=not os.path.exists(eval_history_csv),
                index=False,
            )

            current_score = monitor_score
            is_improved = np.isfinite(current_score) and (current_score > best_score + early_stop_min_delta)

            if is_improved:
                save_models(
                    unet_model,
                    seg_model,
                    args=args,
                    final="best",
                    epoch=epoch + 1,
                    sub_class=sub_class,
                )
                best_image_auroc = temp_image_auroc
                best_pixel_auroc = temp_pixel_auroc
                best_epoch = epoch + 1
                best_score = current_score
                no_improve_evals = 0
                best_eval_metrics = {
                    "image_ap": eval_metrics["image_ap"],
                    "pixel_ap": eval_metrics["pixel_ap"],
                    "image_f1": eval_metrics["image_f1"],
                    "pixel_f1": eval_metrics["pixel_f1"],
                    "image_f1_threshold": eval_metrics["image_f1_threshold"],
                    "pixel_f1_threshold": eval_metrics["pixel_f1_threshold"],
                    "fps": eval_metrics["fps"],
                    "ms_per_img": eval_metrics["ms_per_img"],
                }
            else:
                no_improve_evals += 1

            save_models(
                unet_model,
                seg_model,
                args=args,
                final="resume",
                epoch=epoch + 1,
                sub_class=sub_class,
                optimizer_ddpm=optimizer_ddpm,
                optimizer_seg=optimizer_seg,
                scheduler_seg=scheduler_seg,
            )

            if (
                early_stop_patience > 0
                and eval_count > early_stop_warmup_evals
                and no_improve_evals >= early_stop_patience
            ):
                print(
                    f"[{sub_class}] Early stopping triggered at epoch {epoch + 1}: "
                    f"no improvement for {no_improve_evals} evals "
                    f"(patience={early_stop_patience}, min_delta={early_stop_min_delta})."
                )
                early_stopped = True
                break

    if get_arg_bool(args, "save_last_checkpoint", True):
        save_models(unet_model, seg_model, args=args, final="last", epoch=last_epoch_ran, sub_class=sub_class)
    if os.path.exists(resume_ckpt_path):
        try:
            os.remove(resume_ckpt_path)
        except OSError:
            pass

    if early_stopped:
        print(f"[{sub_class}] Training stopped early at epoch {last_epoch_ran}/{args['EPOCHS']}.")

    temp = {
        "classname": [sub_class],
        "Image-AUROC": [best_image_auroc],
        "Pixel-AUROC": [best_pixel_auroc],
        "Image-AP": [best_eval_metrics["image_ap"]],
        "Pixel-AP": [best_eval_metrics["pixel_ap"]],
        "Image-F1": [best_eval_metrics["image_f1"]],
        "Pixel-F1": [best_eval_metrics["pixel_f1"]],
        "Image-BestThreshold": [best_eval_metrics["image_f1_threshold"]],
        "Pixel-BestThreshold": [best_eval_metrics["pixel_f1_threshold"]],
        "Eval-FPS": [best_eval_metrics["fps"]],
        "Eval-ms-per-img": [best_eval_metrics["ms_per_img"]],
        "epoch": [best_epoch],
        "recon_mamba_mode": [args["recon_mamba_mode"]],
    }
    df_class = pd.DataFrame(temp)
    out_csv = (
        f'{args["output_path"]}/metrics/ARGS={args["arg_num"]}/'
        f'{args["eval_normal_t"]}_{args["eval_noisier_t"]}t_{args["condition_w"]}_'
        f'{class_type}_image_pixel_auroc_train_mamba.csv'
    )
    normalize_summary_csv(out_csv)
    df_class.to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)


def build_datasets(args, sub_class):
    mvtec_classes = [
        "carpet",
        "grid",
        "leather",
        "tile",
        "wood",
        "bottle",
        "cable",
        "capsule",
        "hazelnut",
        "metal_nut",
        "pill",
        "screw",
        "toothbrush",
        "transistor",
        "zipper",
    ]
    visa_classes = [
        "candle",
        "capsules",
        "cashew",
        "chewinggum",
        "fryum",
        "macaroni1",
        "macaroni2",
        "pcb1",
        "pcb2",
        "pcb3",
        "pcb4",
        "pipe_fryum",
    ]
    mpdd_classes = [
        "bracket_black",
        "bracket_brown",
        "bracket_white",
        "connector",
        "metal_plate",
        "tubes",
    ]
    dagm_classes = [f"Class{i}" for i in range(1, 11)]

    if sub_class in visa_classes:
        subclass_path = os.path.join(args["visa_root_path"], sub_class)
        training_dataset = VisATrainDataset(subclass_path, sub_class, img_size=args["img_size"], args=args)
        testing_dataset = VisATestDataset(subclass_path, sub_class, img_size=args["img_size"])
        class_type = "VisA"
    elif sub_class in mpdd_classes:
        subclass_path = os.path.join(args["mpdd_root_path"], sub_class)
        training_dataset = MPDDTrainDataset(subclass_path, sub_class, img_size=args["img_size"], args=args)
        testing_dataset = MPDDTestDataset(subclass_path, sub_class, img_size=args["img_size"])
        class_type = "MPDD"
    elif sub_class in mvtec_classes:
        subclass_path = os.path.join(args["mvtec_root_path"], sub_class)
        training_dataset = MVTecTrainDataset(subclass_path, sub_class, img_size=args["img_size"], args=args)
        testing_dataset = MVTecTestDataset(subclass_path, sub_class, img_size=args["img_size"])
        class_type = "MVTec"
    elif sub_class in dagm_classes:
        subclass_path = os.path.join(args["dagm_root_path"], sub_class)
        training_dataset = DAGMTrainDataset(subclass_path, sub_class, img_size=args["img_size"], args=args)
        testing_dataset = DAGMTestDataset(subclass_path, sub_class, img_size=args["img_size"])
        class_type = "DAGM"
    else:
        raise ValueError(f"Unknown class name: {sub_class}")

    return training_dataset, testing_dataset, class_type


def main():
    parser = argparse.ArgumentParser(description="Independent training script for Mamba-in-Recon experiments")
    parser.add_argument("--config", default="args/args_mamba_low.json", help="Path to independent args json")
    parser.add_argument("--class-set", default="", help="Comma separated class list. Overrides json key selected_classes")
    parser.add_argument("--no-resume", action="store_true", help="Disable automatic breakpoint resume and retrain all selected classes from scratch")
    cli_args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config_path = resolve_config_path(cli_args.config)
    with open(config_path, "r") as f:
        args = json.load(f)

    args["arg_num"] = args.get("arg_num", os.path.splitext(os.path.basename(config_path))[0])
    args = defaultdict_from_json(args)
    configure_runtime_environment(args)

    run_seed = get_arg_int(args, "seed", 42)
    deterministic = bool(get_arg_int(args, "deterministic", 1))
    set_global_seed(run_seed, deterministic=deterministic)

    if args["recon_mamba_mode"] != "none":
        if not MAMBA_AVAILABLE:
            raise RuntimeError(
                "Mamba mode is enabled but mamba_ssm is not available. Install mamba-ssm and causal-conv1d first."
            )
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Mamba mode requires CUDA in this environment, but CUDA is not available."
            )

    if cli_args.class_set.strip():
        current_classes = [x.strip() for x in cli_args.class_set.split(",") if x.strip()]
    else:
        selected_classes = args.get("selected_classes", [])
        if not isinstance(selected_classes, list) or len(selected_classes) == 0:
            raise ValueError(
                "selected_classes must be a non-empty list in the config when --class-set is not provided."
            )
        current_classes = list(selected_classes)

    print("Using config:", config_path)
    print("Selected classes:", current_classes)
    print("Mamba mode:", args["recon_mamba_mode"])
    print("Seed:", run_seed)
    print("Deterministic:", deterministic)
    print(
        "Anomaly synthesis:",
        {
            "mode": str(args.get("anomaly_synth_mode", "legacy")).strip().lower(),
            "no_anomaly_prob": get_arg_float(args, "anomaly_no_anomaly_prob", 0.5),
            "perlin_min_scale": get_arg_int(args, "anomaly_perlin_min_scale", 0),
            "perlin_max_scale": get_arg_int(args, "anomaly_perlin_max_scale", 6),
            "perlin_threshold": get_arg_float(args, "anomaly_perlin_threshold", 0.5),
            "multi_scale_count": get_arg_int(args, "anomaly_multi_scale_count", 2),
            "target_area": [
                get_arg_float(args, "anomaly_target_area_min", 0.01),
                get_arg_float(args, "anomaly_target_area_max", 0.12),
            ],
            "texture_mix_prob": get_arg_float(args, "anomaly_texture_mix_prob", 0.5),
            "alpha": [
                get_arg_float(args, "anomaly_alpha_min", 0.35),
                get_arg_float(args, "anomaly_alpha_max", 0.8),
            ],
            "line_defect_prob": get_arg_float(args, "anomaly_line_defect_prob", 0.45),
        },
    )
    print(
        "Segmentation arch:",
        {
            "mode": str(args.get("seg_arch_mode", "legacy")).strip().lower(),
            "decoder_mode": str(args.get("seg_decoder_mode", "legacy")).strip().lower(),
            "base_channels": get_arg_int(args, "seg_base_channels", 64),
            "unet3p_stage_channels": get_arg_int(args, "seg_unet3p_stage_channels", 0),
            "boundary_head_enable": get_arg_bool(args, "seg_boundary_head_enable", False),
            "boundary_gate_alpha": get_arg_float(args, "seg_boundary_gate_alpha", 0.5),
            "norm_mode": str(args.get("seg_norm_mode", "batch")).strip().lower(),
            "act_mode": str(args.get("seg_act_mode", "relu")).strip().lower(),
            "groupnorm_groups": get_arg_int(args, "seg_groupnorm_groups", 8),
            "lite_stem_channels": get_arg_int(args, "seg_lite_stem_channels", 16),
            "lite_fuse_channels": get_arg_int(args, "seg_lite_fuse_channels", 0),
            "lite_use_context": get_arg_bool(args, "seg_lite_use_context", True),
            "lite_context_dilations": str(args.get("seg_lite_context_dilations", "1,2")),
            "bottleneck_context_enable": get_arg_bool(args, "seg_bottleneck_context_enable", False),
            "bottleneck_context_dilations": str(args.get("seg_bottleneck_context_dilations", "1,2,3")),
            "bottleneck_context_use_global": get_arg_bool(args, "seg_bottleneck_context_use_global", True),
        },
    )
    if get_arg_bool(args, "diffusion_single_path", False):
        print("Single-path proxy mode:", args.get("single_path_proxy_mode", "self"))
        print(
            "Single-path scales:",
            {
                "loss": get_arg_float(args, "single_path_loss_scale", 2.0),
                "condition": get_arg_float(args, "single_path_condition_w_scale", 1.0),
                "residual": get_arg_float(args, "single_path_residual_scale", 1.0),
            },
        )
        if get_arg_bool(args, "guidance_timestep_schedule_enable", False):
            print(
                "Guidance timestep schedule:",
                {
                    "t1": get_arg_int(args, "guidance_timestep_schedule_t1", 100),
                    "t2": get_arg_int(args, "guidance_timestep_schedule_t2", 220),
                    "w_early": get_arg_float(args, "guidance_timestep_schedule_w_early", 0.9),
                    "w_mid": get_arg_float(args, "guidance_timestep_schedule_w_mid", 1.1),
                    "w_late": get_arg_float(args, "guidance_timestep_schedule_w_late", 0.9),
                    "detach_weight": get_arg_bool(args, "guidance_timestep_schedule_detach_weight", True),
                },
            )
        if get_arg_bool(args, "single_path_consistency_enable", False):
            print(
                "Single-path consistency guidance:",
                {
                    "proxy_mode": str(args.get("single_path_consistency_proxy_mode", "pseudo_noisier")),
                    "delta_t": get_arg_int(args, "single_path_consistency_delta_t", 160),
                    "proxy_mix": get_arg_float(args, "single_path_consistency_proxy_mix", 1.0),
                    "detach_high": get_arg_bool(args, "single_path_consistency_detach_high", True),
                    "residual_scale": get_arg_float(args, "single_path_consistency_residual_scale", 1.0),
                    "normalize": get_arg_bool(args, "single_path_consistency_normalize", True),
                    "tau": get_arg_float(args, "single_path_consistency_tau", 0.5),
                    "beta": get_arg_float(args, "single_path_consistency_beta", 8.0),
                    "weight_range": [
                        get_arg_float(args, "single_path_consistency_min_weight", 0.5),
                        get_arg_float(args, "single_path_consistency_max_weight", 1.5),
                    ],
                    "detach_weight": get_arg_bool(args, "single_path_consistency_detach_weight", True),
                },
            )
        if get_arg_bool(args, "single_path_irf_weight_enable", False):
            print(
                "Single-path IRF guidance:",
                {
                    "score_mode": str(args.get("single_path_irf_score_mode", "l2")),
                    "adaptive_tau": get_arg_bool(args, "single_path_irf_adaptive_tau", False),
                    "tau": get_arg_float(args, "single_path_irf_tau", 1.0),
                    "tau_std_scale": get_arg_float(args, "single_path_irf_tau_std_scale", 1.0),
                    "sigmoid_beta": get_arg_float(args, "single_path_irf_sigmoid_beta", 4.0),
                    "weight_range": [
                        get_arg_float(args, "single_path_irf_min_weight", 0.5),
                        get_arg_float(args, "single_path_irf_max_weight", 1.5),
                    ],
                    "clip": get_arg_float(args, "single_path_irf_clip", 0.0),
                },
            )
        if get_arg_bool(args, "single_path_residual_distill", False):
            print(
                "Single-path residual distill:",
                {
                    "weight": get_arg_float(args, "single_path_distill_weight", 0.0),
                    "prob": get_arg_float(args, "single_path_distill_prob", 1.0),
                    "use_delta_t": get_arg_bool(args, "single_path_distill_use_delta_t", False),
                    "delta_t": get_arg_int(args, "single_path_distill_delta_t", 200),
                    "min_t": get_arg_int(args, "single_path_distill_min_t", get_arg_int(args, "less_t_range", 300)),
                    "normalize": get_arg_bool(args, "single_path_distill_normalize", True),
                },
            )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(run_seed)

    for sub_class in current_classes:
        print("Training class:", sub_class)
        training_dataset, testing_dataset, class_type = build_datasets(args, sub_class)

        train_loader = DataLoader(
            training_dataset,
            batch_size=args["Batch_Size"],
            shuffle=True,
            num_workers=args["num_workers_train"],
            pin_memory=True,
            drop_last=True,
            persistent_workers=args["num_workers_train"] > 0,
            worker_init_fn=seed_worker,
            generator=loader_generator,
        )
        test_loader = DataLoader(
            testing_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=args["num_workers_test"],
            persistent_workers=args["num_workers_test"] > 0,
            worker_init_fn=seed_worker,
            generator=loader_generator,
        )

        for folder in [
            f'{args["output_path"]}/model/diff-params-ARGS={args["arg_num"]}/{sub_class}',
            f'{args["output_path"]}/diffusion-training-images/ARGS={args["arg_num"]}/{sub_class}',
            f'{args["output_path"]}/metrics/ARGS={args["arg_num"]}/{sub_class}',
        ]:
            os.makedirs(folder, exist_ok=True)

        train_one_class(
            train_loader,
            test_loader,
            args,
            sub_class,
            class_type,
            device,
            allow_resume=not cli_args.no_resume,
        )


if __name__ == "__main__":
    main()
