# https://github.com/openai/guided-diffusion/tree/27c20a8fab9cb472df5d6bdd6c8d11c8f430b924
import math
from abc import abstractmethod

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class TimestepBlock(nn.Module):
    """
    Any module where forward() takes timestep embeddings as a second argument.
    """

    @abstractmethod
    def forward(self, x, emb):
        """
        Apply the module to `x` given `emb` timestep embeddings.
        """


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """
    A sequential module that passes timestep embeddings to the children that
    support it as an extra input.
    """

    def forward(self, x, emb):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


class PositionalEmbedding(nn.Module):
    # PositionalEmbedding
    """
    Computes Positional Embedding of the timestep
    """

    def __init__(self, dim, scale=1):
        super().__init__()
        assert dim % 2 == 0
        self.dim = dim
        self.scale = scale

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = np.log(10000) / half_dim
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = torch.outer(x * self.scale, emb)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class Downsample(nn.Module):
    def __init__(self, in_channels, use_conv, out_channels=None):
        super().__init__()
        self.channels = in_channels
        out_channels = out_channels or in_channels
        if use_conv:
            # downsamples by 1/2
            self.downsample = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1)
        else:
            assert in_channels == out_channels
            self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x, time_embed=None):
        assert x.shape[1] == self.channels
        return self.downsample(x)


class Upsample(nn.Module):
    def __init__(self, in_channels, use_conv, out_channels=None):
        super().__init__()
        self.channels = in_channels
        self.use_conv = use_conv
        # uses upsample then conv to avoid checkerboard artifacts
        # self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        if use_conv:
            self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)

    def forward(self, x, time_embed=None):
        assert x.shape[1] == self.channels
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class AttentionBlock(nn.Module):
    """
    An attention block that allows spatial positions to attend to each other.
    Originally ported from here, but adapted to the N-d case.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66.
    """

    def __init__(self, in_channels, n_heads=1, n_head_channels=-1):
        super().__init__()
        self.in_channels = in_channels
        self.norm = GroupNorm32(32, self.in_channels)
        if n_head_channels == -1:
            self.num_heads = n_heads
        else:
            assert (
                    in_channels % n_head_channels == 0
            ), f"q,k,v channels {in_channels} is not divisible by num_head_channels {n_head_channels}"
            self.num_heads = in_channels // n_head_channels

        # query, key, value for attention
        self.to_qkv = nn.Conv1d(in_channels, in_channels * 3, 1)
        self.attention = QKVAttention(self.num_heads)
        self.proj_out = zero_module(nn.Conv1d(in_channels, in_channels, 1))

    def forward(self, x, time=None):
        b, c, *spatial = x.shape
        x = x.reshape(b, c, -1)
        qkv = self.to_qkv(self.norm(x))
        h = self.attention(qkv)
        h = self.proj_out(h)
        return (x + h).reshape(b, c, *spatial)


class QKVAttention(nn.Module):
    """
    A module which performs QKV attention. Matches legacy QKVAttention + input/ouput heads shaping
    """

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv, time=None):
        """
        Apply QKV attention.
        :param qkv: an [N x (H * 3 * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.reshape(bs * self.n_heads, ch * 3, length).split(ch, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = torch.einsum(
                "bct,bcs->bts", q * scale, k * scale
                )  # More stable with f16 than dividing afterwards
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = torch.einsum("bts,bcs->bct", weight, v)
        return a.reshape(bs, -1, length)


class ResBlock(TimestepBlock):
    def __init__(
            self,
            in_channels,
            time_embed_dim,
            dropout,
            out_channels=None,
            use_conv=False,
            up=False,
            down=False
            ):
        super().__init__()
        out_channels = out_channels or in_channels
        self.in_layers = nn.Sequential(
                GroupNorm32(32, in_channels),
                nn.SiLU(),
                nn.Conv2d(in_channels, out_channels, 3, padding=1)
                )
        self.updown = up or down

        if up:
            self.h_upd = Upsample(in_channels, False)
            self.x_upd = Upsample(in_channels, False)
        elif down:
            self.h_upd = Downsample(in_channels, False)
            self.x_upd = Downsample(in_channels, False)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.embed_layers = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_embed_dim, out_channels)
                )
        self.out_layers = nn.Sequential(
                GroupNorm32(32, out_channels),
                nn.SiLU(),
                nn.Dropout(p=dropout),
                zero_module(nn.Conv2d(out_channels, out_channels, 3, padding=1))
                )
        if out_channels == in_channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        else:
            self.skip_connection = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x, time_embed):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)
        emb_out = self.embed_layers(time_embed).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]

        h = h + emb_out
        h = self.out_layers(h)
        return self.skip_connection(x) + h


class FastFullResDWBlock(TimestepBlock):
    """
    Idea 4: Depthwise-separable large-kernel (5x5) ResBlock for full-resolution (ds=1, 256x256) stages.
    Expands spatial receptive field while reducing full-resolution MACs by >6x.
    """

    def __init__(
        self,
        in_channels,
        time_embed_dim,
        dropout,
        out_channels=None,
        kernel_size=5,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        k = max(3, int(kernel_size))
        if k % 2 == 0:
            k += 1

        self.in_layers = nn.Sequential(
            GroupNorm32(32, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.Conv2d(out_channels, out_channels, kernel_size=k, padding=k // 2, groups=out_channels),
        )
        self.embed_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embed_dim, out_channels),
        )
        self.out_layers = nn.Sequential(
            GroupNorm32(32, out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=k, padding=k // 2, groups=out_channels),
            zero_module(nn.Conv2d(out_channels, out_channels, kernel_size=1)),
        )
        if out_channels == in_channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x, time_embed):
        h = self.in_layers(x)
        emb_out = self.embed_layers(time_embed).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        h = h + emb_out
        h = self.out_layers(h)
        return self.skip_connection(x) + h


class CoherenceSkipGate(nn.Module):
    """
    Idea 2: Semantic Coherence-Gated Skip Connection (CGSC) with Skip Feature Inpainting.
    1) hallu_proj predicts clean normal skip features from post-attention decoder features h_dec
       (trained strictly on normal regions M==0, detached from UNet backbone).
    2) gate blends raw skip s_enc (when coherent, g->1, preserving 100% sharp details) with
       hallucinated clean skip hallu_s (when anomalous, g->1-max_suppress, blocking leaked large anomalies
       without creating out-of-distribution zero-feature holes).
    """

    def __init__(self, dec_ch: int, skip_ch: int, hidden_ch: int = 48, max_suppress: float = 0.85):
        super().__init__()
        hidden_ch = max(16, int(hidden_ch))
        gn_groups = 8 if hidden_ch % 8 == 0 else (4 if hidden_ch % 4 == 0 else 1)
        skip_gn = 32 if skip_ch % 32 == 0 else (16 if skip_ch % 16 == 0 else 8)
        self.max_suppress = float(max(0.0, min(0.95, max_suppress)))

        self.hallu_proj = nn.Sequential(
            nn.Conv2d(dec_ch, hidden_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_groups, hidden_ch),
            nn.SiLU(),
            nn.Conv2d(hidden_ch, skip_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(skip_gn, skip_ch),
            nn.SiLU(),
            nn.Conv2d(skip_ch, skip_ch, kernel_size=1),
        )

        out_conv = zero_module(nn.Conv2d(hidden_ch, 1, kernel_size=1))
        nn.init.constant_(out_conv.bias, -3.0)
        self.gate_net = nn.Sequential(
            nn.Conv2d(skip_ch + 1, hidden_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_groups, hidden_ch),
            nn.SiLU(),
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1, groups=hidden_ch, bias=False),
            nn.GroupNorm(gn_groups, hidden_ch),
            nn.SiLU(),
            out_conv,
        )

    def forward(self, h_dec: torch.Tensor, s_enc: torch.Tensor):
        h_det = h_dec.detach()
        s_det = s_enc.detach()

        hallu_s = self.hallu_proj(h_det)
        s_n = F.normalize(s_det.float(), dim=1, eps=1e-6).type(s_enc.dtype)
        hallu_n = F.normalize(hallu_s.float(), dim=1, eps=1e-6).type(s_enc.dtype)

        cos_dist = (1.0 - (s_n * hallu_n).sum(dim=1, keepdim=True)).clamp(0.0, 2.0)
        abs_diff = (s_n - hallu_n).abs()
        suppress_logit = self.gate_net(torch.cat([abs_diff.detach(), cos_dist.detach()], dim=1))
        suppress_prob = torch.sigmoid(suppress_logit)
        gate = 1.0 - self.max_suppress * suppress_prob.detach()

        gated_skip = gate * s_enc + (1.0 - gate) * hallu_s.detach()
        aux_info = {
            "logit": suppress_logit,
            "hallu_s": hallu_s,
            "target_s": s_det,
        }
        return gated_skip, aux_info


class UNetModel(nn.Module):
    # UNet model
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
        self.dtype = torch.float32
        super().__init__()

        if channel_mults == "":
            if img_size == 512:
                channel_mults = (0.5, 1, 1, 2, 2, 4, 4)
            elif img_size == 256:
                channel_mults = (1, 1, 2, 2, 4, 4)
            elif img_size == 128:
                channel_mults = (1, 1, 2, 3, 4)
            elif img_size == 64:
                channel_mults = (1, 2, 3, 4)
            elif img_size == 32:
                channel_mults = (1, 2, 3, 4)
            else:
                raise ValueError(f"unsupported image size: {img_size}")
        attention_ds = []
        for res in attention_resolutions.split(","):
            attention_ds.append(img_size // int(res))

        self.image_size = img_size
        self.in_channels = in_channels
        self.model_channels = base_channels
        self.out_channels = in_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mults
        self.conv_resample = conv_resample

        self.dtype = torch.float32
        self.num_heads = n_heads
        self.num_head_channels = n_head_channels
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
            # out_channels = base_channels * mult

            for _ in range(num_res_blocks):
                if self.fast_256_enable and ds == 1:
                    blk = FastFullResDWBlock(
                        ch,
                        time_embed_dim=time_embed_dim,
                        dropout=dropout,
                        out_channels=base_channels * mult,
                        kernel_size=self.fast_256_kernel,
                    )
                else:
                    blk = ResBlock(
                        ch,
                        time_embed_dim=time_embed_dim,
                        out_channels=base_channels * mult,
                        dropout=dropout,
                    )
                layers = [blk]
                ch = base_channels * mult

                if ds in attention_ds:
                    layers.append(
                            AttentionBlock(
                                    ch,
                                    n_heads=n_heads,
                                    n_head_channels=n_head_channels,
                                    )
                            )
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
                                        down=True
                                        )
                                if biggan_updown
                                else
                                Downsample(ch, conv_resample, out_channels=out_channels)
                                )
                        )
                ds *= 2
                ch = out_channels
                channels.append(ch)

        self.middle = TimestepEmbedSequential(
                ResBlock(
                        ch,
                        time_embed_dim=time_embed_dim,
                        dropout=dropout
                        ),
                AttentionBlock(
                        ch,
                        n_heads=n_heads,
                        n_head_channels=n_head_channels
                        ),
                ResBlock(
                        ch,
                        time_embed_dim=time_embed_dim,
                        dropout=dropout
                        )
                )
        self.up = nn.ModuleList([])
        self.cgsc_gates = nn.ModuleDict()
        min_attn_ds = min(attention_ds) if len(attention_ds) > 0 else 8
        self.dual_head_deep_up_idx = -1
        self.dual_head_deep_channels = int(ch)

        for i, mult in reversed(list(enumerate(channel_mults))):
            for j in range(num_res_blocks + 1):
                inp_chs = channels.pop()
                prev_ch = int(ch)
                pre_up_ds = ds
                up_block_idx = len(self.up)
                if self.cgsc_enable and (pre_up_ds in {2, 4}) and (pre_up_ds not in attention_ds):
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
                if ds in attention_ds:
                    layers.append(
                            AttentionBlock(
                                    ch,
                                    n_heads=n_heads,
                                    n_head_channels=n_head_channels
                                    ),
                            )

                did_upsample = False
                if i and j == num_res_blocks:
                    out_channels = ch
                    layers.append(
                            ResBlock(
                                    ch,
                                    time_embed_dim=time_embed_dim,
                                    out_channels=out_channels,
                                    dropout=dropout,
                                    up=True
                                    )
                            if biggan_updown
                            else
                            Upsample(ch, conv_resample, out_channels=out_channels)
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
                zero_module(nn.Conv2d(base_channels * channel_mults[0], self.out_channels, 3, padding=1))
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

    def forward(self, x, time):

        time_embed = self.time_embedding(time)

        skips = []
        enc_bridge = {}
        dec_bridge = {}
        cgsc_logits = []
        inv_down_map = {idx: ds for ds, idx in self.bridge_down_indices.items()} if self.cache_bridge_features else {}
        inv_up_map = {idx: ds for ds, idx in self.bridge_up_indices.items()} if self.cache_bridge_features else {}

        h = x.type(self.dtype)
        for i, module in enumerate(self.down):
            h = module(h, time_embed)
            skips.append(h)
            if i in inv_down_map:
                enc_bridge[inv_down_map[i]] = h.detach()
        h = self.middle(h, time_embed)
        h_deep = None
        for i, module in enumerate(self.up):
            sk = skips.pop()
            gate_key = str(i)
            if gate_key in self.cgsc_gates:
                sk, gate_logit = self.cgsc_gates[gate_key](h, sk)
                cgsc_logits.append(gate_logit)
            h = torch.cat([h, sk], dim=1)
            h = module(h, time_embed)
            if i in inv_up_map:
                dec_bridge[inv_up_map[i]] = h.detach()
            if i == self.dual_head_deep_up_idx:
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
        return h


class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


class DualStructureHead(nn.Module):
    """
    Lightweight second head for single-pass norm-guided denoising (Plan A).
    Fuses post-attention deep semantic decoder features (uncontaminated by shallow skips)
    with full-resolution decoder features to predict the anomaly-free structure residual in x_0 space.
    """

    def __init__(
        self,
        final_ch: int,
        deep_ch: int,
        out_channels: int,
        hidden_ch: int = 96,
        backbone_grad_scale: float = 0.0,
        use_spatial_gate: bool = False,
    ):
        super().__init__()
        self.backbone_grad_scale = float(max(0.0, min(1.0, backbone_grad_scale)))
        self.use_spatial_gate = bool(use_spatial_gate)
        hidden_ch = max(32, int(hidden_ch))
        gn_groups = 16 if hidden_ch % 16 == 0 else (8 if hidden_ch % 8 == 0 else 1)

        self.final_norm = GroupNorm32(32, final_ch)
        self.deep_norm = GroupNorm32(32, deep_ch)
        self.final_proj = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(final_ch, hidden_ch, kernel_size=1),
        )
        self.deep_proj = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(deep_ch, hidden_ch, kernel_size=1),
        )
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(hidden_ch * 2, hidden_ch, kernel_size=3, padding=1),
            nn.GroupNorm(gn_groups, hidden_ch),
            nn.SiLU(),
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        if self.use_spatial_gate:
            self.spatial_mask_gate = nn.Sequential(
                nn.Conv2d(hidden_ch * 2, hidden_ch // 2, kernel_size=3, padding=1),
                nn.GroupNorm(max(1, gn_groups // 2), hidden_ch // 2),
                nn.SiLU(),
                nn.Conv2d(hidden_ch // 2, 1, kernel_size=1),
                nn.Sigmoid(),
            )
        else:
            self.spatial_mask_gate = None
        self.refine = nn.Sequential(
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1),
            nn.GroupNorm(gn_groups, hidden_ch),
            nn.SiLU(),
            zero_module(nn.Conv2d(hidden_ch, out_channels, kernel_size=3, padding=1)),
        )
        self._last_spatial_gate = None

    @staticmethod
    def _scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
        if not x.requires_grad or scale >= 1.0:
            return x
        if scale <= 0.0:
            return x.detach()
        return x * scale + x.detach() * (1.0 - scale)

    def forward(self, h_final: torch.Tensor, h_deep: torch.Tensor) -> torch.Tensor:
        h_final_in = h_final.detach()
        h_deep_in = self._scale_grad(h_deep, self.backbone_grad_scale)

        f_final = self.final_proj(self.final_norm(h_final_in))
        f_deep = self.deep_proj(self.deep_norm(h_deep_in))
        if f_deep.shape[-2:] != f_final.shape[-2:]:
            f_deep = F.interpolate(f_deep, size=f_final.shape[-2:], mode="bilinear", align_corners=False)

        concat_feat = torch.cat([f_final, f_deep], dim=1)
        gate = self.fusion_gate(concat_feat)
        fused = gate * f_deep + (1.0 - gate) * f_final
        out = self.refine(fused)
        if self.spatial_mask_gate is not None:
            spatial_gate = self.spatial_mask_gate(concat_feat)
            self._last_spatial_gate = spatial_gate
            return out * spatial_gate
        self._last_spatial_gate = None
        return out


def update_ema_params(target, source, decay_rate=0.9999):
    targParams = dict(target.named_parameters())
    srcParams = dict(source.named_parameters())
    for k in targParams:
        targParams[k].data.mul_(decay_rate).add_(srcParams[k].data, alpha=1 - decay_rate)


if __name__ == "__main__":
    args = {
        'img_size':          256,
        'base_channels':     64,
        'dropout':           0.3,
        'num_heads':         4,
        'num_head_channels': '32,16,8',
        'lr':                1e-4,
        'Batch_Size':        64
        }
    model = UNetModel(
            args['img_size'], args['base_channels'], dropout=args[
                "dropout"], n_heads=args["num_heads"], attention_resolutions=args["num_head_channels"],
            in_channels=3
            )

    x = torch.randn(1, 3, 512, 512)
    t_batch = torch.tensor([1], device=x.device).repeat(x.shape[0])
    print(model(x, t_batch).shape)
