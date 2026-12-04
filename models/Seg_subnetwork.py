
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


def _parse_dilation_list(value, default=(1, 2)):
    if value is None:
        return list(default)

    if isinstance(value, (list, tuple)):
        vals = []
        for x in value:
            try:
                xi = int(x)
            except Exception:
                continue
            if xi > 0:
                vals.append(xi)
        return vals or list(default)

    text = str(value).strip()
    if text == "":
        return list(default)

    vals = []
    for item in text.split(","):
        item = item.strip()
        if item == "":
            continue
        try:
            xi = int(item)
        except Exception:
            continue
        if xi > 0:
            vals.append(xi)
    return vals or list(default)


def _parse_bool(value, default=False):
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return bool(default)


def _build_group_norm(num_channels, max_groups=8):
    channels = int(num_channels)
    groups = max(1, int(max_groups))
    groups = min(groups, channels)
    while groups > 1 and (channels % groups != 0):
        groups -= 1
    return nn.GroupNorm(groups, channels)


def _replace_norm_activation(module, norm_mode="batch", act_mode="relu", groupnorm_groups=8):
    norm_mode = str(norm_mode).strip().lower()
    act_mode = str(act_mode).strip().lower()

    for name, child in module.named_children():
        replaced = False

        if norm_mode in {"group", "groupnorm", "gn"} and isinstance(child, nn.BatchNorm2d):
            new_norm = _build_group_norm(child.num_features, max_groups=groupnorm_groups)
            if child.affine:
                with torch.no_grad():
                    new_norm.weight.copy_(child.weight)
                    new_norm.bias.copy_(child.bias)
            setattr(module, name, new_norm)
            replaced = True
        elif act_mode in {"silu", "swish"} and isinstance(child, nn.ReLU):
            setattr(module, name, nn.SiLU(inplace=child.inplace))
            replaced = True

        if not replaced:
            _replace_norm_activation(child, norm_mode=norm_mode, act_mode=act_mode, groupnorm_groups=groupnorm_groups)


class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class LiteDualContext(nn.Module):
    """
    Lightweight multi-dilation context block for bottleneck enhancement.
    """

    def __init__(self, channels, dilations=(1, 2)):
        super().__init__()
        branch_out = max(16, channels // 4)
        self.branches = nn.ModuleList()
        for d in dilations:
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(channels, channels, kernel_size=3, padding=d, dilation=d, groups=channels, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(channels, branch_out, kernel_size=1, bias=False),
                    nn.BatchNorm2d(branch_out),
                    nn.SiLU(inplace=True),
                )
            )

        merged_channels = channels + len(self.branches) * branch_out
        self.project = nn.Sequential(
            nn.Conv2d(merged_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        feats = [x]
        for branch in self.branches:
            feats.append(branch(x))
        merged = torch.cat(feats, dim=1)
        return x + self.project(merged)


class BottleneckMultiScaleContext(nn.Module):
    """
    Multi-scale context block for bottleneck features.
    """

    def __init__(self, channels, dilations=(1, 2, 3), use_global_pool=True):
        super().__init__()
        branch_out = max(16, channels // 4)
        self.branches = nn.ModuleList()
        for d in dilations:
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(channels, channels, kernel_size=3, padding=d, dilation=d, groups=channels, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(channels, branch_out, kernel_size=1, bias=False),
                    nn.BatchNorm2d(branch_out),
                    nn.SiLU(inplace=True),
                )
            )

        self.global_pool = None
        self.use_global_pool = _parse_bool(use_global_pool, default=True)
        if self.use_global_pool:
            self.global_pool = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, branch_out, kernel_size=1, bias=False),
                nn.SiLU(inplace=True),
            )

        merged_channels = channels + len(self.branches) * branch_out + (branch_out if self.global_pool is not None else 0)
        self.project = nn.Sequential(
            nn.Conv2d(merged_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        feats = [x]
        for branch in self.branches:
            feats.append(branch(x))

        if self.global_pool is not None:
            pooled = self.global_pool(x)
            pooled = nn.functional.interpolate(pooled, size=x.shape[-2:], mode="bilinear", align_corners=False)
            feats.append(pooled)

        merged = torch.cat(feats, dim=1)
        return x + self.project(merged)

def _zero_conv(module):
    for p in module.parameters():
        p.detach().zero_()
    return module


class LatentDiscrepancyAdapter(nn.Module):
    """
    Idea 1: Latent Discrepancy Bridge (LDB) at a single spatial scale (64x64, 32x32, or 16x16).
    Predicts pre-attention UNet encoder features (f_enc, frozen target -> zero collapse risk)
    from post-attention UNet decoder features (f_dec) on normal pixels (one-class cosine distillation),
    and injects the resulting direction-normalized semantic discrepancy into SegmentationSubNetwork.
    """

    def __init__(self, enc_ch: int, dec_ch: int, seg_ch: int, mid_ch: int = 128):
        super().__init__()
        mid_ch = max(32, int(mid_ch))
        gn_mid = 16 if mid_ch % 16 == 0 else 8
        self.proj_dec = nn.Sequential(
            nn.Conv2d(dec_ch, mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_mid, mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, groups=mid_ch, bias=False),
            nn.GroupNorm(gn_mid, mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, enc_ch, kernel_size=1, bias=True),
        )
        self.fuse_to_seg = nn.Sequential(
            nn.Conv2d(enc_ch + 1, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            _zero_conv(nn.Conv2d(mid_ch, seg_ch, kernel_size=1, bias=True)),
        )

    def forward(self, f_enc: torch.Tensor, f_dec: torch.Tensor, target_hw):
        enc_det = f_enc.detach()
        dec_det = f_dec.detach()
        if enc_det.shape[-2:] != target_hw:
            enc_det = F.interpolate(enc_det, size=target_hw, mode="bilinear", align_corners=False)
        if dec_det.shape[-2:] != target_hw:
            dec_det = F.interpolate(dec_det, size=target_hw, mode="bilinear", align_corners=False)

        v_target = F.normalize(enc_det.float(), dim=1, eps=1e-6)
        dec_norm_in = F.normalize(dec_det.float(), dim=1, eps=1e-6).to(dtype=dec_det.dtype)
        pred_raw = self.proj_dec(dec_norm_in)
        u_pred = F.normalize(pred_raw.float(), dim=1, eps=1e-6)

        cos_dist = (1.0 - (u_pred * v_target).sum(dim=1, keepdim=True)).clamp(0.0, 2.0)
        abs_diff = (u_pred - v_target).abs()

        # Detach distillation discrepancy into seg adapter so seg focal_loss never distorts one-class alignment
        disc_in = torch.cat([abs_diff.detach(), cos_dist.detach()], dim=1).to(dtype=dec_det.dtype)
        seg_delta = self.fuse_to_seg(disc_in)
        return seg_delta, cos_dist


class MultiScalePyramidOutHead(nn.Module):
    """
    Idea 3 (Part A): Sample-adaptive multi-receptive-field pixel output head.
    Combines 1x1 (hairline cracks), 3x3 (local edges), DW-5x5 (speckle smoothing),
    and dilated DW-5x5 (RF=9x9 blotchy/structural anomalies) via global context routing.
    """

    def __init__(self, in_channels: int, out_channels: int = 1):
        super().__init__()
        self.b_1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.b_3x3 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.b_dw5 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=5, padding=2, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
        )
        self.b_dil5 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=5, padding=4, dilation=2, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
        )
        hidden = max(16, in_channels // 2)
        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            _zero_conv(nn.Conv2d(hidden, 4, kernel_size=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        l1 = self.b_1x1(x)
        l2 = self.b_3x3(x)
        l3 = self.b_dw5(x)
        l4 = self.b_dil5(x)
        weights = torch.softmax(self.router(x), dim=1)
        logits = (
            weights[:, 0:1] * l1
            + weights[:, 1:2] * l2
            + weights[:, 2:3] * l3
            + weights[:, 3:4] * l4
        )
        return torch.sigmoid(logits)


class DecoupledImageAnomalyHead(nn.Module):
    """
    Idea 3 (Part B): Supervised global-local image anomaly classification head.
    Fuses multi-K pixel score statistics (k=1, 10, 50, 200, 800, mean, std) with deep bottleneck
    semantic descriptors (b5, b6) using detached inputs so image BCE never blurs pixel localization.
    """

    def __init__(self, b5_ch: int, b6_ch: int, hidden_dim: int = 64):
        super().__init__()
        sem_in = int(b5_ch + b6_ch * 2)
        self.sem_proj = nn.Sequential(
            nn.LayerNorm(sem_in),
            nn.Linear(sem_in, hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + 7, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 1),
        )

    @staticmethod
    def _multi_k_stats(mask_prob: torch.Tensor) -> torch.Tensor:
        flat = mask_prob.detach().flatten(start_dim=1)
        n_px = flat.shape[1]
        k_list = [1, min(10, n_px), min(50, n_px), min(200, n_px), min(800, n_px)]
        k_max = max(k_list)
        top_vals = torch.topk(flat, k_max, dim=1, largest=True)[0]
        feats = [top_vals[:, :k].mean(dim=1, keepdim=True) for k in k_list]
        feats.append(flat.mean(dim=1, keepdim=True))
        feats.append(flat.std(dim=1, unbiased=False, keepdim=True))
        return torch.cat(feats, dim=1)

    def forward(self, b5: torch.Tensor, b6: torch.Tensor, out_mask: torch.Tensor) -> torch.Tensor:
        b5_d = b5.detach()
        b6_d = b6.detach()
        sem = torch.cat(
            [
                F.adaptive_avg_pool2d(b6_d, 1).flatten(1),
                F.adaptive_max_pool2d(b6_d, 1).flatten(1),
                F.adaptive_max_pool2d(b5_d, 1).flatten(1),
            ],
            dim=1,
        )
        sem_h = self.sem_proj(sem)
        px_stats = self._multi_k_stats(out_mask)
        return self.classifier(torch.cat([sem_h, px_stats], dim=1)).squeeze(-1)


class FrozenResNet18Extractor(nn.Module):
    """
    Frozen ImageNet-pretrained ResNet18 multi-scale perceptual feature extractor (layers 1-3).
    Kept strictly in eval() mode with persistent=False state_dict exclusion so checkpoint sizes
    remain untouched and BatchNorm running stats never drift during training.
    """

    def __init__(self, weights_path: str = ""):
        super().__init__()
        backbone = tv_models.resnet18(weights=None)
        candidates = []
        if weights_path:
            candidates.append(weights_path)
        candidates.append(
            os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth")
        )
        loaded = False
        for ck_path in candidates:
            if ck_path and os.path.exists(ck_path):
                state = torch.load(ck_path, map_location="cpu", weights_only=True)
                backbone.load_state_dict(state, strict=True)
                loaded = True
                break
        if not loaded:
            backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        self.register_buffer(
            "img_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "img_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        for p in self.parameters():
            p.requires_grad = False
        super().train(False)

    def train(self, mode: bool = True):
        return super().train(False)

    def extract_pair(self, img: torch.Tensor, recon: torch.Tensor, allow_recon_grad: bool = False):
        img_01 = img.clamp(0.0, 1.0)
        recon_01 = recon.clamp(0.0, 1.0)
        b = img_01.shape[0]
        mean = self.img_mean.to(dtype=img.dtype)
        std = self.img_std.to(dtype=img.dtype)

        if allow_recon_grad and recon.requires_grad:
            with torch.no_grad():
                x_in = (img_01 - mean) / std
                h_x = self.maxpool(self.relu(self.bn1(self.conv1(x_in))))
                f1_x = self.layer1(h_x)
                f2_x = self.layer2(f1_x)
                f3_x = self.layer3(f2_x)

            r_in = (recon_01 - mean) / std
            h_r = self.maxpool(self.relu(self.bn1(self.conv1(r_in))))
            f1_r = self.layer1(h_r)
            f2_r = self.layer2(f1_r)
            f3_r = self.layer3(f2_r)
            return (f1_x, f2_x, f3_x), (f1_r, f2_r, f3_r)

        with torch.no_grad():
            pair = torch.cat([img_01, recon_01], dim=0)
            p_in = (pair - mean) / std
            h_p = self.maxpool(self.relu(self.bn1(self.conv1(p_in))))
            f1 = self.layer1(h_p)
            f2 = self.layer2(f1)
            f3 = self.layer3(f2)
            return (f1[:b], f2[:b], f3[:b]), (f1[b:], f2[b:], f3[b:])


class DPRScaleProjector(nn.Module):
    """
    Dual-Domain Perceptual-Reconstruction (DPR) single-scale discrepancy fusion block.
    """

    def __init__(self, feat_ch: int, seg_ch: int, mid_ch: int = 96):
        super().__init__()
        mid_ch = max(32, int(mid_ch))
        gn_groups = 16 if mid_ch % 16 == 0 else 8
        self.adapter = nn.Sequential(
            nn.Conv2d(feat_ch + 1, mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_groups, mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, groups=mid_ch, bias=False),
            nn.GroupNorm(gn_groups, mid_ch),
            nn.SiLU(inplace=True),
            _zero_conv(nn.Conv2d(mid_ch, seg_ch, kernel_size=1, bias=True)),
        )

    def forward(self, f_x: torch.Tensor, f_r: torch.Tensor, target_hw):
        nx = F.normalize(f_x.detach().float(), dim=1, eps=1e-6)
        nr = F.normalize(f_r.detach().float(), dim=1, eps=1e-6)
        cos_dist = (1.0 - (nx * nr).sum(dim=1, keepdim=True)).clamp(0.0, 2.0)
        abs_diff = (nx - nr).abs()
        disc = torch.cat([abs_diff, cos_dist], dim=1).to(dtype=f_x.dtype)
        if disc.shape[-2:] != target_hw:
            disc = F.interpolate(disc, size=target_hw, mode="bilinear", align_corners=False)
        return self.adapter(disc), cos_dist


class SegmentationSubNetwork(nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        use_fp16=False,
        base_channels=64,
        out_features=False,
        arch_mode="legacy",
        decoder_mode="legacy",
        unet3p_stage_channels=0,
        boundary_head_enable=False,
        boundary_gate_alpha=0.5,
        norm_mode="batch",
        act_mode="relu",
        groupnorm_groups=8,
        lite_stem_channels=16,
        lite_fuse_channels=0,
        lite_use_context=True,
        lite_context_dilations="1,2",
        bottleneck_context_enable=False,
        bottleneck_context_dilations="1,2,3",
        bottleneck_context_use_global=True,
        ldb_enable=False,
        ldb_enc_channels=None,
        ldb_dec_channels=None,
        ldb_proj_channels=128,
        multiscale_out_enable=False,
        decoupled_img_head_enable=False,
        dpr_enable=False,
        dpr_mid_channels=96,
        dpr_weights_path="",
        dpr_perceptual_loss_enable=False,
    ):
        super(SegmentationSubNetwork, self).__init__()
        self.in_channels = int(in_channels)
        self.arch_mode = str(arch_mode).strip().lower()
        if self.arch_mode not in {"legacy", "lite_dual"}:
            raise ValueError(f"Unsupported seg arch_mode: {arch_mode}")

        self.decoder_mode = str(decoder_mode).strip().lower()
        if self.decoder_mode not in {"legacy", "unet3p"}:
            raise ValueError(f"Unsupported seg decoder_mode: {decoder_mode}")

        self.norm_mode = str(norm_mode).strip().lower()
        self.act_mode = str(act_mode).strip().lower()
        self.groupnorm_groups = max(1, int(groupnorm_groups))

        base_width = base_channels
        self.encoder_segment = EncoderSegmentation(self.in_channels, base_width)

        stage_channels = 0
        try:
            stage_channels = int(unet3p_stage_channels)
        except Exception:
            stage_channels = 0
        if stage_channels <= 0:
            stage_channels = base_width

        self.decoder_feature_channels = stage_channels if self.decoder_mode == "unet3p" else base_width

        if self.decoder_mode == "unet3p":
            self.decoder_segment = DecoderSegmentationUNet3Plus(
                base_width,
                out_channels=out_channels,
                stage_channels=stage_channels,
            )
        else:
            self.decoder_segment = DecoderSegmentation(
                base_width,
                out_channels=out_channels,
                multiscale_out_enable=_parse_bool(multiscale_out_enable, default=False),
            )
        self.out_features = out_features

        # Idea 1: Latent Discrepancy Bridge adapters at b3 (ds=4, 64x64), b4 (ds=8, 32x32), b5 (ds=16, 16x16)
        self.ldb_enable = _parse_bool(ldb_enable, default=False)
        self._last_ldb_cos_dists = []
        if self.ldb_enable:
            enc_map = ldb_enc_channels or {4: 256, 8: 256, 16: 512}
            dec_map = ldb_dec_channels or {4: 256, 8: 512, 16: 512}
            mid_ch = max(32, int(ldb_proj_channels))
            self.ldb_adapters = nn.ModuleDict(
                {
                    "4": LatentDiscrepancyAdapter(enc_map[4], dec_map[4], base_width * 4, mid_ch=mid_ch),
                    "8": LatentDiscrepancyAdapter(enc_map[8], dec_map[8], base_width * 8, mid_ch=mid_ch),
                    "16": LatentDiscrepancyAdapter(enc_map[16], dec_map[16], base_width * 8, mid_ch=mid_ch),
                }
            )
        else:
            self.ldb_adapters = None

        # Idea 3: Decoupled global-local image anomaly head
        self.decoupled_img_head_enable = _parse_bool(decoupled_img_head_enable, default=False)
        self._last_image_logit = None
        if self.decoupled_img_head_enable:
            self.image_anomaly_head = DecoupledImageAnomalyHead(
                b5_ch=base_width * 8,
                b6_ch=base_width * 8,
            )
        else:
            self.image_anomaly_head = None

        # DPR-Pyramid: Frozen ResNet18 dual-domain perceptual-reconstruction discrepancy pyramid
        self.dpr_enable = _parse_bool(dpr_enable, default=False)
        self.dpr_perceptual_loss_enable = _parse_bool(dpr_perceptual_loss_enable, default=False)
        self._last_dpr_perceptual_loss = None
        if self.dpr_enable:
            self._dpr_extractor_holder = [FrozenResNet18Extractor(weights_path=str(dpr_weights_path or ""))]
            dpr_mid = max(32, int(dpr_mid_channels))
            self.dpr_adapters = nn.ModuleDict(
                {
                    "b3": DPRScaleProjector(64, base_width * 4, mid_ch=dpr_mid),
                    "b4": DPRScaleProjector(128, base_width * 8, mid_ch=dpr_mid),
                    "b5": DPRScaleProjector(256, base_width * 8, mid_ch=dpr_mid),
                }
            )
        else:
            self._dpr_extractor_holder = None
            self.dpr_adapters = None

        # Optional lightweight dual-input fusion before the shared encoder.
        self.lite_pair_channels = None
        self.lite_img_stem = None
        self.lite_recon_stem = None
        self.lite_diff_stem = None
        self.lite_fuse = None
        self.lite_context = None
        self.bottleneck_context = None
        self.boundary_head = None
        try:
            self.boundary_gate_alpha = max(0.0, float(boundary_gate_alpha))
        except Exception:
            self.boundary_gate_alpha = 0.5

        if self.arch_mode == "lite_dual":
            if self.in_channels % 2 != 0:
                raise ValueError(
                    "lite_dual requires even in_channels so image/recon can be split equally. "
                    f"Got in_channels={self.in_channels}."
                )

            self.lite_pair_channels = self.in_channels // 2
            stem_channels = max(4, int(lite_stem_channels))
            diff_channels = max(4, stem_channels // 2)

            try:
                fuse_channels = int(lite_fuse_channels)
            except Exception:
                fuse_channels = 0
            if fuse_channels <= 0:
                fuse_channels = max(self.in_channels * 2, stem_channels * 2)

            self.lite_img_stem = ConvBNAct(self.lite_pair_channels, stem_channels, kernel_size=3, padding=1)
            self.lite_recon_stem = ConvBNAct(self.lite_pair_channels, stem_channels, kernel_size=3, padding=1)
            self.lite_diff_stem = ConvBNAct(self.lite_pair_channels, diff_channels, kernel_size=3, padding=1)

            fused_in = stem_channels + stem_channels + diff_channels
            self.lite_fuse = nn.Sequential(
                ConvBNAct(fused_in, fuse_channels, kernel_size=1, padding=0),
                nn.Conv2d(fuse_channels, self.in_channels, kernel_size=1, padding=0),
            )

            if _parse_bool(lite_use_context, default=True):
                dilations = _parse_dilation_list(lite_context_dilations, default=(1, 2))
                self.lite_context = LiteDualContext(base_width * 8, dilations=dilations)

        if _parse_bool(bottleneck_context_enable, default=False):
            dilations = _parse_dilation_list(bottleneck_context_dilations, default=(1, 2, 3))
            self.bottleneck_context = BottleneckMultiScaleContext(
                base_width * 8,
                dilations=dilations,
                use_global_pool=bottleneck_context_use_global,
            )

        if _parse_bool(boundary_head_enable, default=False):
            c = int(self.decoder_feature_channels)
            self.boundary_head = nn.Sequential(
                nn.Conv2d(c, c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
                nn.Conv2d(c, out_channels, kernel_size=1, padding=0),
            )

        if self.norm_mode in {"group", "groupnorm", "gn"} or self.act_mode in {"silu", "swish"}:
            _replace_norm_activation(
                self,
                norm_mode=self.norm_mode,
                act_mode=self.act_mode,
                groupnorm_groups=self.groupnorm_groups,
            )

    def _forward_lite_dual_input(self, x):
        if self.lite_pair_channels is None:
            return x

        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"lite_dual expects input channels={self.in_channels}, got {x.shape[1]}."
            )

        image = x[:, : self.lite_pair_channels]
        recon = x[:, self.lite_pair_channels : self.lite_pair_channels * 2]
        diff = (image - recon).abs()

        fused = torch.cat(
            [
                self.lite_img_stem(image),
                self.lite_recon_stem(recon),
                self.lite_diff_stem(diff),
            ],
            dim=1,
        )
        return self.lite_fuse(fused)

    def _apply(self, fn):
        super()._apply(fn)
        if self._dpr_extractor_holder is not None:
            self._dpr_extractor_holder[0]._apply(fn)
        return self

    def get_dpr_extractor(self):
        return self._dpr_extractor_holder[0] if self._dpr_extractor_holder is not None else None

    def get_last_ldb_cos_dists(self):
        return self._last_ldb_cos_dists

    def get_last_image_logit(self):
        return self._last_image_logit

    def get_last_dpr_perceptual_loss(self):
        return self._last_dpr_perceptual_loss

    def forward(self, x, bridge_features=None, clean_image=None, anomaly_label=None):
        raw_input = x
        if self.arch_mode == "lite_dual":
            x = self._forward_lite_dual_input(x)

        b1, b2, b3, b4, b5, b6 = self.encoder_segment(x)

        self._last_dpr_perceptual_loss = None
        dpr_ext = self.get_dpr_extractor()
        if dpr_ext is not None and self.dpr_adapters is not None and raw_input.shape[1] >= 6:
            if next(dpr_ext.parameters()).device != raw_input.device:
                dpr_ext.to(raw_input.device)
            img_rgb = raw_input[:, :3]
            recon_rgb = raw_input[:, 3:6]
            want_perc_grad = (
                self.training
                and self.dpr_perceptual_loss_enable
                and (clean_image is not None or anomaly_label is not None)
                and recon_rgb.requires_grad
            )
            (f1_x, f2_x, f3_x), (f1_r, f2_r, f3_r) = dpr_ext.extract_pair(
                img_rgb, recon_rgb, allow_recon_grad=want_perc_grad
            )
            p3, _ = self.dpr_adapters["b3"](f1_x, f1_r, b3.shape[-2:])
            p4, _ = self.dpr_adapters["b4"](f2_x, f2_r, b4.shape[-2:])
            p5, _ = self.dpr_adapters["b5"](f3_x, f3_r, b5.shape[-2:])
            b3 = b3 + p3
            b4 = b4 + p4
            b5 = b5 + p5

            if want_perc_grad and anomaly_label is not None:
                normal_mask = (anomaly_label.view(-1) == 0)
                if normal_mask.any():
                    perc_terms = []
                    for fx_s, fr_s in ((f1_x, f1_r), (f2_x, f2_r), (f3_x, f3_r)):
                        nx_n = F.normalize(fx_s[normal_mask].detach().float(), dim=1, eps=1e-6)
                        nr_n = F.normalize(fr_s[normal_mask].float(), dim=1, eps=1e-6)
                        perc_terms.append((1.0 - (nx_n * nr_n).sum(dim=1)).mean())
                    self._last_dpr_perceptual_loss = torch.stack(perc_terms, dim=0).mean()

        self._last_ldb_cos_dists = []
        if self.ldb_adapters is not None and bridge_features is not None:
            cos_list = []
            if 4 in bridge_features:
                d3, c3 = self.ldb_adapters["4"](bridge_features[4][0], bridge_features[4][1], b3.shape[-2:])
                b3 = b3 + d3
                cos_list.append(c3)
            if 8 in bridge_features:
                d4, c4 = self.ldb_adapters["8"](bridge_features[8][0], bridge_features[8][1], b4.shape[-2:])
                b4 = b4 + d4
                cos_list.append(c4)
            if 16 in bridge_features:
                d5, c5 = self.ldb_adapters["16"](bridge_features[16][0], bridge_features[16][1], b5.shape[-2:])
                b5 = b5 + d5
                cos_list.append(c5)
            self._last_ldb_cos_dists = cos_list

        if self.lite_context is not None:
            b6 = self.lite_context(b6)

        if self.bottleneck_context is not None:
            b6 = self.bottleneck_context(b6)

        if self.boundary_head is not None:
            output_segment, decoder_feat = self.decoder_segment(b1, b2, b3, b4, b5, b6, return_feature=True)
            boundary_map = torch.sigmoid(self.boundary_head(decoder_feat))
            output_segment = torch.clamp(
                output_segment * (1.0 + self.boundary_gate_alpha * boundary_map),
                min=0.0,
                max=1.0,
            )
        else:
            output_segment = self.decoder_segment(b1, b2, b3, b4, b5, b6)

        if self.image_anomaly_head is not None:
            self._last_image_logit = self.image_anomaly_head(b5, b6, output_segment)
        else:
            self._last_image_logit = None

        if self.out_features:
            return output_segment, b2, b3, b4, b5, b6
        else:
            return output_segment

class EncoderSegmentation(nn.Module):
    def __init__(self, in_channels, base_width):
        super(EncoderSegmentation, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels,base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True))
        self.mp1 = nn.Sequential(nn.MaxPool2d(2))
        self.block2 = nn.Sequential(
            nn.Conv2d(base_width,base_width*2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width*2, base_width*2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width*2),
            nn.ReLU(inplace=True))
        self.mp2 = nn.Sequential(nn.MaxPool2d(2))
        self.block3 = nn.Sequential(
            nn.Conv2d(base_width*2,base_width*4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width*4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width*4, base_width*4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width*4),
            nn.ReLU(inplace=True))
        self.mp3 = nn.Sequential(nn.MaxPool2d(2))
        self.block4 = nn.Sequential(
            nn.Conv2d(base_width*4,base_width*8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width*8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width*8, base_width*8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width*8),
            nn.ReLU(inplace=True))
        self.mp4 = nn.Sequential(nn.MaxPool2d(2))
        self.block5 = nn.Sequential(
            nn.Conv2d(base_width*8,base_width*8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width*8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width*8, base_width*8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width*8),
            nn.ReLU(inplace=True))

        self.mp5 = nn.Sequential(nn.MaxPool2d(2))
        self.block6 = nn.Sequential(
            nn.Conv2d(base_width*8,base_width*8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width*8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width*8, base_width*8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width*8),
            nn.ReLU(inplace=True))


    def forward(self, x):
        b1 = self.block1(x)
        mp1 = self.mp1(b1)
        b2 = self.block2(mp1)
        mp2 = self.mp2(b2)
        b3 = self.block3(mp2)
        mp3 = self.mp3(b3)
        b4 = self.block4(mp3)
        mp4 = self.mp4(b4)
        b5 = self.block5(mp4)
        mp5 = self.mp5(b5)
        b6 = self.block6(mp5)
        return b1,b2,b3,b4,b5,b6


class FullScaleFusionBlock(nn.Module):
    def __init__(self, source_channels, stage_channels, include_prev=False, prev_channels=None):
        super().__init__()
        self.include_prev = bool(include_prev)
        self.source_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(ch, stage_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(stage_channels),
                    nn.ReLU(inplace=True),
                )
                for ch in source_channels
            ]
        )

        self.prev_proj = None
        total_inputs = len(source_channels)
        if self.include_prev:
            prev_channels = stage_channels if prev_channels is None else int(prev_channels)
            self.prev_proj = nn.Sequential(
                nn.Conv2d(prev_channels, stage_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(stage_channels),
                nn.ReLU(inplace=True),
            )
            total_inputs += 1

        fuse_in = total_inputs * stage_channels
        self.fuse = nn.Sequential(
            nn.Conv2d(fuse_in, stage_channels * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stage_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(stage_channels * 2, stage_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stage_channels),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _resize_to(feat, target_size):
        if feat.shape[-2:] == target_size:
            return feat
        return F.interpolate(feat, size=target_size, mode="bilinear", align_corners=True)

    def forward(self, sources, target_size, prev=None):
        feats = []
        for src, proj in zip(sources, self.source_projs):
            feats.append(proj(self._resize_to(src, target_size)))

        if self.include_prev:
            if prev is None:
                raise ValueError("FullScaleFusionBlock requires prev feature when include_prev=True.")
            feats.append(self.prev_proj(self._resize_to(prev, target_size)))

        return self.fuse(torch.cat(feats, dim=1))


class DecoderSegmentationUNet3Plus(nn.Module):
    """
    UNet3+-style full-scale fusion decoder.
    """

    def __init__(self, base_width, out_channels=1, stage_channels=64):
        super(DecoderSegmentationUNet3Plus, self).__init__()
        stage_channels = max(8, int(stage_channels))
        source_channels = [
            base_width,
            base_width * 2,
            base_width * 4,
            base_width * 8,
            base_width * 8,
            base_width * 8,
        ]

        self.fuse5 = FullScaleFusionBlock(source_channels, stage_channels, include_prev=False)
        self.fuse4 = FullScaleFusionBlock(source_channels, stage_channels, include_prev=True, prev_channels=stage_channels)
        self.fuse3 = FullScaleFusionBlock(source_channels, stage_channels, include_prev=True, prev_channels=stage_channels)
        self.fuse2 = FullScaleFusionBlock(source_channels, stage_channels, include_prev=True, prev_channels=stage_channels)
        self.fuse1 = FullScaleFusionBlock(source_channels, stage_channels, include_prev=True, prev_channels=stage_channels)

        self.fin_out = nn.Sequential(
            nn.Conv2d(stage_channels, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, b1, b2, b3, b4, b5, b6, return_feature=False):
        enc_feats = [b1, b2, b3, b4, b5, b6]

        d5 = self.fuse5(enc_feats, target_size=b5.shape[-2:])
        d4 = self.fuse4(enc_feats, target_size=b4.shape[-2:], prev=d5)
        d3 = self.fuse3(enc_feats, target_size=b3.shape[-2:], prev=d4)
        d2 = self.fuse2(enc_feats, target_size=b2.shape[-2:], prev=d3)
        d1 = self.fuse1(enc_feats, target_size=b1.shape[-2:], prev=d2)

        out = self.fin_out(d1)
        if return_feature:
            return out, d1
        return out

class DecoderSegmentation(nn.Module):
    def __init__(self, base_width, out_channels=1, multiscale_out_enable=False):
        super(DecoderSegmentation, self).__init__()

        self.up_b = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                                 nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1), 
                                 nn.BatchNorm2d(base_width * 8),
                                 nn.ReLU(inplace=True))
        
        #cat 96
        self.db_b = nn.Sequential(
            nn.Conv2d(base_width*(8+8), base_width*8, kernel_size=3, padding=1), 
            nn.BatchNorm2d(base_width*8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.ReLU(inplace=True)
        )


        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                                 nn.Conv2d(base_width * 8, base_width * 4, kernel_size=3, padding=1),
                                 nn.BatchNorm2d(base_width * 4),
                                 nn.ReLU(inplace=True))
        self.db1 = nn.Sequential(
            nn.Conv2d(base_width*(4+8), base_width*4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width*4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 4, base_width * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 4),
            nn.ReLU(inplace=True)
        )

        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                                 nn.Conv2d(base_width * 4, base_width * 2, kernel_size=3, padding=1),
                                 nn.BatchNorm2d(base_width * 2),
                                 nn.ReLU(inplace=True))
        self.db2 = nn.Sequential(
            nn.Conv2d(base_width*(2+4), base_width*2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 2, base_width * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 2),
            nn.ReLU(inplace=True)
        )

        self.up3 = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                                 nn.Conv2d(base_width * 2, base_width, kernel_size=3, padding=1),
                                 nn.BatchNorm2d(base_width),
                                 nn.ReLU(inplace=True))
        self.db3 = nn.Sequential(
            nn.Conv2d(base_width*(2+1), base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True)
        )

        self.up4 = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                                 nn.Conv2d(base_width, base_width, kernel_size=3, padding=1),
                                 nn.BatchNorm2d(base_width),
                                 nn.ReLU(inplace=True))
        self.db4 = nn.Sequential(
            nn.Conv2d(base_width*2, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True)
        )



        if multiscale_out_enable:
            self.fin_out = MultiScalePyramidOutHead(base_width, out_channels=out_channels)
        else:
            self.fin_out = nn.Sequential(
                nn.Conv2d(base_width, out_channels, kernel_size=3, padding=1),
                nn.Sigmoid(),
            )

    def forward(self, b1,b2,b3,b4,b5,b6, return_feature=False):
        up_b = self.up_b(b6)
        cat_b = torch.cat((up_b,b5),dim=1)
        db_b = self.db_b(cat_b)

        up1 = self.up1(db_b)
        cat1 = torch.cat((up1,b4),dim=1)
        db1 = self.db1(cat1)

        up2 = self.up2(db1)
        cat2 = torch.cat((up2,b3),dim=1)
        db2 = self.db2(cat2)

        up3 = self.up3(db2)
        cat3 = torch.cat((up3,b2),dim=1)
        db3 = self.db3(cat3)

        up4 = self.up4(db3)
        cat4 = torch.cat((up4,b1),dim=1)
        db4 = self.db4(cat4)

        out = self.fin_out(db4)
        if return_feature:
            return out, db4
        return out

