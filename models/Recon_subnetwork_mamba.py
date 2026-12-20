import math
from typing import List

import torch
from torch import nn

from models.Recon_subnetwork import (
    AttentionBlock,
    CoherenceSkipGate,
    DualStructureHead,
    FastFullResDWBlock,
    GroupNorm32,
    PositionalEmbedding,
    ResBlock,
    TimestepEmbedSequential,
    zero_module,
)

try:
    from mamba_ssm import Mamba as MambaSSM
except Exception:
    MambaSSM = None


MAMBA_AVAILABLE = MambaSSM is not None


def _parse_resolution_to_ds(img_size: int, res_text: str) -> List[int]:
    ds_values = []
    for item in str(res_text).split(","):
        item = item.strip()
        if not item:
            continue
        ds_values.append(img_size // int(item))
    return ds_values


class SpatialMambaBlock(nn.Module):
    """
    Spatial token mixer using Mamba on flattened HxW tokens.
    This block is drop-in compatible with AttentionBlock in UNet stages.
    """

    def __init__(
        self,
        in_channels: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.0,
        bidirectional: bool = True,
    ):
        super().__init__()
        if not MAMBA_AVAILABLE:
            raise ImportError(
                "mamba_ssm is not installed. Install with: pip install mamba-ssm causal-conv1d"
            )

        self.in_channels = in_channels
        self.norm = GroupNorm32(32, in_channels)
        self.bidirectional = bidirectional

        self.mamba_fwd = MambaSSM(
            d_model=in_channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        if self.bidirectional:
            self.mamba_bwd = MambaSSM(
                d_model=in_channels,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )

        self.out_proj = nn.Linear(in_channels, in_channels)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, time=None):
        if not x.is_cuda:
            raise RuntimeError(
                "SpatialMambaBlock requires CUDA tensors because mamba_ssm/causal_conv1d kernels are CUDA-only in this environment."
            )

        residual = x
        b, c, h, w = x.shape

        x = self.norm(x)
        x = x.permute(0, 2, 3, 1).contiguous().view(b, h * w, c)

        out = self.mamba_fwd(x)
        if self.bidirectional:
            rev_in = torch.flip(x, dims=[1])
            rev_out = self.mamba_bwd(rev_in)
            rev_out = torch.flip(rev_out, dims=[1])
            out = 0.5 * (out + rev_out)

        out = self.out_proj(out)
        out = self.dropout(out)
        out = out.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()

        return residual + out


class HybridAttentionMambaBlock(nn.Module):
    """
    Parallel Attention + Mamba context mixer with configurable gate expressiveness.
    """

    def __init__(
        self,
        in_channels: int,
        n_heads: int,
        n_head_channels: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.0,
        bidirectional: bool = True,
        gate_init: float = 0.5,
        gate_learnable: bool = True,
        gate_mode: str = "scalar",
        gate_hidden_ratio: float = 0.5,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.attn = AttentionBlock(
            in_channels,
            n_heads=n_heads,
            n_head_channels=n_head_channels,
        )
        self.mamba = SpatialMambaBlock(
            in_channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dropout=dropout,
            bidirectional=bidirectional,
        )

        gate_mode = str(gate_mode).strip().lower()
        if gate_mode not in {"scalar", "channel", "spatial", "channel_spatial"}:
            raise ValueError(f"unsupported hybrid gate_mode: {gate_mode}")
        self.gate_mode = gate_mode

        gate_init = float(max(1e-4, min(1.0 - 1e-4, gate_init)))
        gate_logit = math.log(gate_init / (1.0 - gate_init))

        if self.gate_mode == "scalar":
            if gate_learnable:
                self.gate_logit = nn.Parameter(torch.tensor(gate_logit, dtype=torch.float32))
            else:
                self.register_buffer("gate_logit", torch.tensor(gate_logit, dtype=torch.float32))
            self.channel_gate = None
            self.spatial_gate = None
        else:
            hidden = max(4, int(in_channels * float(gate_hidden_ratio)))
            if self.gate_mode in {"channel", "channel_spatial"}:
                self.channel_gate = nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Conv2d(in_channels * 2, hidden, kernel_size=1),
                    nn.SiLU(),
                    nn.Conv2d(hidden, in_channels, kernel_size=1),
                )
            else:
                self.channel_gate = None

            if self.gate_mode in {"spatial", "channel_spatial"}:
                self.spatial_gate = nn.Sequential(
                    nn.Conv2d(in_channels * 2, hidden, kernel_size=1),
                    nn.SiLU(),
                    nn.Conv2d(hidden, 1, kernel_size=3, padding=1),
                )
            else:
                self.spatial_gate = None

            # Start dynamic gates near gate_init (same prior as scalar gate).
            bias_init = torch.full((in_channels,), gate_logit, dtype=torch.float32)
            if self.channel_gate is not None:
                nn.init.zeros_(self.channel_gate[-1].weight)
                self.channel_gate[-1].bias.data.copy_(bias_init)
            if self.spatial_gate is not None:
                nn.init.zeros_(self.spatial_gate[-1].weight)
                self.spatial_gate[-1].bias.data.fill_(gate_logit)

            if not gate_learnable:
                for p in self.parameters():
                    p.requires_grad = False

    def _build_gate(self, x, attn_delta, mamba_delta):
        if self.gate_mode == "scalar":
            return torch.sigmoid(self.gate_logit).to(dtype=x.dtype, device=x.device)

        fused = torch.cat([attn_delta, mamba_delta], dim=1)
        gate = None

        if self.channel_gate is not None:
            channel_gate = torch.sigmoid(self.channel_gate(fused)).to(dtype=x.dtype)
            gate = channel_gate

        if self.spatial_gate is not None:
            spatial_gate = torch.sigmoid(self.spatial_gate(fused)).to(dtype=x.dtype)
            gate = spatial_gate if gate is None else gate * spatial_gate

        if gate is None:
            raise RuntimeError("hybrid dynamic gate is not properly configured")
        return gate

    def forward(self, x, time=None):
        attn_out = self.attn(x, time)
        mamba_out = self.mamba(x, time)

        attn_delta = attn_out - x
        mamba_delta = mamba_out - x
        gate = self._build_gate(x, attn_delta, mamba_delta)
        return x + (1.0 - gate) * attn_delta + gate * mamba_delta


class UNetModelMamba(nn.Module):
    """
    UNet reconstruction model with optional Mamba injection.

    mamba_mode:
        - "none": keep original attention-only UNet behavior.
        - "low": replace attention blocks at selected resolutions with Mamba.
        - "medium": low-risk replacement + additional deep-stage Mamba blocks.
        - "hybrid": use parallel Attention+Mamba with learnable gated fusion.

    medium-specific knobs:
        - mamba_medium_extra_middle: whether to append an extra middle Mamba block.
        - mamba_medium_broad_coverage: whether medium uses broad stage coverage via min-ds gate.
    """

    def __init__(
        self,
        img_size,
        base_channels,
        conv_resample=True,
        n_heads=1,
        n_head_channels=-1,
        channel_mults="",
        num_res_blocks=2,
        dropout=0,
        attention_resolutions="32,16,8",
        biggan_updown=True,
        in_channels=1,
        mamba_mode="low",
        mamba_resolutions="32,16,8",
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_dropout=0.0,
        mamba_bidirectional=True,
        mamba_medium_min_ds=8,
        mamba_medium_extra_middle=True,
        mamba_medium_broad_coverage=True,
        mamba_hybrid_gate_init=0.5,
        mamba_hybrid_gate_learnable=True,
        mamba_hybrid_gate_mode="scalar",
        mamba_hybrid_gate_hidden_ratio=0.5,
        return_multiscale_features=False,
        dual_head_enable=False,
        dual_head_hidden_channels=96,
        dual_head_backbone_grad_scale=0.2,
        cache_bridge_features=False,
        cgsc_enable=False,
        cgsc_gate_hidden=32,
        cgsc_max_suppress=0.85,
        fast_256_enable=False,
        fast_256_kernel=5,
        cf_ngd_enable=False,
        cf_num_anchors=4,
        cf_num_bands=65,
    ):
        super().__init__()
        self.dtype = torch.float32

        if channel_mults == "":
            if img_size == 512:
                channel_mults = (0.5, 1, 1, 2, 2, 4, 4)
            elif img_size == 256:
                channel_mults = (1, 1, 2, 2, 4, 4)
            elif img_size == 128:
                channel_mults = (1, 1, 2, 3, 4)
            elif img_size in (64, 32):
                channel_mults = (1, 2, 3, 4)
            else:
                raise ValueError(f"unsupported image size: {img_size}")

        if mamba_mode not in {"none", "low", "medium", "hybrid"}:
            raise ValueError(f"unsupported mamba_mode: {mamba_mode}")
        if mamba_mode != "none" and not MAMBA_AVAILABLE:
            raise ImportError(
                "mamba_mode is enabled but mamba_ssm is missing. "
                "Install with: pip install mamba-ssm causal-conv1d"
            )

        self.image_size = img_size
        self.in_channels = in_channels
        self.model_channels = base_channels
        self.out_channels = in_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mults
        self.conv_resample = conv_resample
        self.num_heads = n_heads
        self.num_head_channels = n_head_channels

        self.mamba_mode = mamba_mode
        self.mamba_ds = set(_parse_resolution_to_ds(img_size, mamba_resolutions))
        self.attention_ds = set(_parse_resolution_to_ds(img_size, attention_resolutions))
        self.mamba_d_state = mamba_d_state
        self.mamba_d_conv = mamba_d_conv
        self.mamba_expand = mamba_expand
        self.mamba_dropout = mamba_dropout
        self.mamba_bidirectional = mamba_bidirectional
        self.mamba_medium_min_ds = mamba_medium_min_ds
        self.mamba_medium_extra_middle = bool(mamba_medium_extra_middle)
        self.mamba_medium_broad_coverage = bool(mamba_medium_broad_coverage)
        self.mamba_hybrid_gate_init = float(mamba_hybrid_gate_init)
        self.mamba_hybrid_gate_learnable = bool(mamba_hybrid_gate_learnable)
        self.mamba_hybrid_gate_mode = str(mamba_hybrid_gate_mode).strip().lower()
        self.mamba_hybrid_gate_hidden_ratio = float(mamba_hybrid_gate_hidden_ratio)
        self.return_multiscale_features = bool(return_multiscale_features)
        self.cache_bridge_features = bool(cache_bridge_features)
        self.cgsc_enable = bool(cgsc_enable)
        self.fast_256_enable = bool(fast_256_enable)
        self.fast_256_kernel = int(fast_256_kernel)
        self.bridge_target_ds = (4, 8, 16)
        self.bridge_down_indices = {}
        self.bridge_up_indices = {}
        self.bridge_enc_channels = {}
        self.bridge_dec_channels = {}

        time_embed_dim = base_channels * 4
        self.time_embedding = nn.Sequential(
            PositionalEmbedding(base_channels, 1),
            nn.Linear(base_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        ch = int(channel_mults[0] * base_channels)
        self.down = nn.ModuleList(
            [TimestepEmbedSequential(nn.Conv2d(self.in_channels, base_channels, 3, padding=1))]
        )
        channels = [ch]
        ds = 1

        for i, mult in enumerate(channel_mults):
            for _ in range(num_res_blocks):
                if self.fast_256_enable and ds == 1:
                    res_blk = FastFullResDWBlock(
                        ch,
                        time_embed_dim=time_embed_dim,
                        dropout=dropout,
                        out_channels=base_channels * mult,
                        kernel_size=self.fast_256_kernel,
                    )
                else:
                    res_blk = ResBlock(
                        ch,
                        time_embed_dim=time_embed_dim,
                        out_channels=base_channels * mult,
                        dropout=dropout,
                    )
                layers = [res_blk]
                ch = base_channels * mult

                context = self._build_context_block(ch=ch, ds=ds)
                if context is not None:
                    layers.append(context)

                self.down.append(TimestepEmbedSequential(*layers))
                channels.append(ch)

            if ds in self.bridge_target_ds:
                self.bridge_down_indices[ds] = len(self.down) - 1
                self.bridge_enc_channels[ds] = int(ch)

            if i != len(channel_mults) - 1:
                out_channels = ch
                self.down.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim=time_embed_dim,
                            out_channels=out_channels,
                            dropout=dropout,
                            down=True,
                        )
                        if biggan_updown
                        else nn.AvgPool2d(kernel_size=2, stride=2)
                    )
                )
                ds *= 2
                ch = out_channels
                channels.append(ch)

        middle_layers = [
            ResBlock(
                ch,
                time_embed_dim=time_embed_dim,
                dropout=dropout,
            )
        ]
        middle_context = self._build_context_block(ch=ch, ds=ds, force_attention_fallback=True)
        middle_layers.append(middle_context)
        middle_layers.append(
            ResBlock(
                ch,
                time_embed_dim=time_embed_dim,
                dropout=dropout,
            )
        )
        if self.mamba_mode == "medium" and self.mamba_medium_extra_middle:
            middle_layers.append(
                SpatialMambaBlock(
                    ch,
                    d_state=self.mamba_d_state,
                    d_conv=self.mamba_d_conv,
                    expand=self.mamba_expand,
                    dropout=self.mamba_dropout,
                    bidirectional=self.mamba_bidirectional,
                )
            )
        self.middle = TimestepEmbedSequential(*middle_layers)

        self.up = nn.ModuleList([])
        self.cgsc_gates = nn.ModuleDict()
        min_attn_ds = min(self.attention_ds) if len(self.attention_ds) > 0 else 8
        self.dual_head_deep_up_idx = -1
        self.dual_head_deep_channels = int(ch)

        for i, mult in reversed(list(enumerate(channel_mults))):
            for j in range(num_res_blocks + 1):
                inp_chs = channels.pop()
                prev_ch = int(ch)
                pre_up_ds = ds
                up_block_idx = len(self.up)
                if self.cgsc_enable and (pre_up_ds in {2, 4}) and (pre_up_ds not in self.attention_ds):
                    self.cgsc_gates[str(up_block_idx)] = CoherenceSkipGate(
                        dec_ch=prev_ch,
                        skip_ch=int(inp_chs),
                        hidden_ch=int(cgsc_gate_hidden),
                        max_suppress=float(cgsc_max_suppress),
                    )

                if self.fast_256_enable and pre_up_ds == 1:
                    res_blk = FastFullResDWBlock(
                        ch + inp_chs,
                        time_embed_dim=time_embed_dim,
                        dropout=dropout,
                        out_channels=base_channels * mult,
                        kernel_size=self.fast_256_kernel,
                    )
                else:
                    res_blk = ResBlock(
                        ch + inp_chs,
                        time_embed_dim=time_embed_dim,
                        out_channels=base_channels * mult,
                        dropout=dropout,
                    )
                layers = [res_blk]
                ch = base_channels * mult

                context = self._build_context_block(ch=ch, ds=ds)
                if context is not None:
                    layers.append(context)

                did_upsample = False
                if i and j == num_res_blocks:
                    out_channels = ch
                    layers.append(
                        ResBlock(
                            ch,
                            time_embed_dim=time_embed_dim,
                            out_channels=out_channels,
                            dropout=dropout,
                            up=True,
                        )
                    )
                    ds //= 2
                    did_upsample = True
                self.up.append(TimestepEmbedSequential(*layers))
                if did_upsample and ds in self.bridge_target_ds:
                    self.bridge_up_indices[ds] = len(self.up) - 1
                    self.bridge_dec_channels[ds] = int(ch)
                if pre_up_ds >= min_attn_ds:
                    self.dual_head_deep_up_idx = len(self.up) - 1
                    self.dual_head_deep_channels = int(ch)

        if self.dual_head_deep_up_idx < 0 and len(self.up) > 0:
            self.dual_head_deep_up_idx = max(0, len(self.up) // 2 - 1)
            self.dual_head_deep_channels = int(base_channels * channel_mults[len(channel_mults) // 2])

        self.out = nn.Sequential(
            GroupNorm32(32, ch),
            nn.SiLU(),
            zero_module(nn.Conv2d(base_channels * channel_mults[0], self.out_channels, 3, padding=1)),
        )

        self.dual_head_enable = bool(dual_head_enable)
        self._last_aux_out = None
        self._last_bridge_features = None
        self._last_cgsc_logits = []
        if self.dual_head_enable:
            self.aux_struct_head = DualStructureHead(
                final_ch=int(base_channels * channel_mults[0]),
                deep_ch=int(self.dual_head_deep_channels),
                out_channels=self.out_channels,
                hidden_ch=int(dual_head_hidden_channels),
                backbone_grad_scale=float(dual_head_backbone_grad_scale),
            )
        else:
            self.aux_struct_head = None

        self.cf_ngd_enable = bool(cf_ngd_enable)
        if self.cf_ngd_enable:
            n_anc = max(1, int(cf_num_anchors))
            n_bnd = max(2, int(cf_num_bands))
            default_ts = torch.linspace(60.0, 260.0, steps=n_anc, dtype=torch.float32)
            if n_anc == 4:
                default_ts = torch.tensor([60.0, 140.0, 200.0, 260.0], dtype=torch.float32)
            self.register_buffer("cf_anchor_ts", default_ts)
            self.register_buffer("cf_gain_table", torch.ones((n_anc, n_bnd), dtype=torch.float32))
            self.register_buffer("cf_table_ready", torch.tensor(0, dtype=torch.int64))

    def get_bridge_features(self):
        return self._last_bridge_features

    def get_last_cgsc_logits(self):
        return self._last_cgsc_logits

    def _build_context_block(self, ch, ds, force_attention_fallback=False):
        use_attention = ds in self.attention_ds
        use_mamba = False
        use_hybrid = False

        if self.mamba_mode == "low":
            use_mamba = ds in self.mamba_ds
        elif self.mamba_mode == "medium":
            if self.mamba_medium_broad_coverage:
                use_mamba = (ds in self.mamba_ds) or (ds >= self.mamba_medium_min_ds)
            else:
                use_mamba = ds in self.mamba_ds
        elif self.mamba_mode == "hybrid":
            use_hybrid = ds in self.mamba_ds and (use_attention or force_attention_fallback)

        if use_hybrid:
            return HybridAttentionMambaBlock(
                ch,
                n_heads=self.num_heads,
                n_head_channels=self.num_head_channels,
                d_state=self.mamba_d_state,
                d_conv=self.mamba_d_conv,
                expand=self.mamba_expand,
                dropout=self.mamba_dropout,
                bidirectional=self.mamba_bidirectional,
                gate_init=self.mamba_hybrid_gate_init,
                gate_learnable=self.mamba_hybrid_gate_learnable,
                gate_mode=self.mamba_hybrid_gate_mode,
                gate_hidden_ratio=self.mamba_hybrid_gate_hidden_ratio,
            )

        if use_mamba:
            return SpatialMambaBlock(
                ch,
                d_state=self.mamba_d_state,
                d_conv=self.mamba_d_conv,
                expand=self.mamba_expand,
                dropout=self.mamba_dropout,
                bidirectional=self.mamba_bidirectional,
            )

        if use_attention or force_attention_fallback:
            return AttentionBlock(
                ch,
                n_heads=self.num_heads,
                n_head_channels=self.num_head_channels,
            )

        return None

    def forward(self, x, time):
        time_embed = self.time_embedding(time)

        skips = []
        enc_bridge = {}
        dec_bridge = {}
        cgsc_logits = []
        inv_down_map = {idx: ds for ds, idx in self.bridge_down_indices.items()} if self.cache_bridge_features else {}
        inv_up_map = {idx: ds for ds, idx in self.bridge_up_indices.items()} if self.cache_bridge_features else {}

        h = x.type(self.dtype)
        decoder_feats = []
        for down_idx, module in enumerate(self.down):
            h = module(h, time_embed)
            skips.append(h)
            if down_idx in inv_down_map:
                enc_bridge[inv_down_map[down_idx]] = h.detach()

        h = self.middle(h, time_embed)

        h_deep = None
        for up_idx, module in enumerate(self.up):
            sk = skips.pop()
            gate_key = str(up_idx)
            if gate_key in self.cgsc_gates:
                sk, gate_logit = self.cgsc_gates[gate_key](h, sk)
                cgsc_logits.append(gate_logit)
            h = torch.cat([h, sk], dim=1)
            h = module(h, time_embed)
            decoder_feats.append(h)
            if up_idx in inv_up_map:
                dec_bridge[inv_up_map[up_idx]] = h.detach()
            if up_idx == self.dual_head_deep_up_idx:
                h_deep = h

        self._last_cgsc_logits = cgsc_logits
        if self.cache_bridge_features:
            self._last_bridge_features = {
                ds: (enc_bridge[ds], dec_bridge[ds])
                for ds in self.bridge_target_ds
                if ds in enc_bridge and ds in dec_bridge
            }
        else:
            self._last_bridge_features = None

        h = h.type(x.dtype)
        if self.aux_struct_head is not None:
            h_deep_cast = h_deep.type(x.dtype) if h_deep is not None else h
            self._last_aux_out = self.aux_struct_head(h, h_deep_cast)
        else:
            self._last_aux_out = None
        h = self.out(h)
        if self.return_multiscale_features:
            return h, decoder_feats
        return h


if __name__ == "__main__":
    args = {
        "img_size": 256,
        "base_channels": 128,
        "dropout": 0,
        "num_heads": 4,
        "attention_resolutions": "32,16,8",
    }

    model = UNetModelMamba(
        img_size=args["img_size"],
        base_channels=args["base_channels"],
        dropout=args["dropout"],
        n_heads=args["num_heads"],
        attention_resolutions=args["attention_resolutions"],
        in_channels=3,
        mamba_mode="none",
    )
    x = torch.randn(1, 3, 256, 256)
    t = torch.tensor([10])
    y = model(x, t)
    print(y.shape)
