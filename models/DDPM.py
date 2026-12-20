import random
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T

def get_beta_schedule(num_diffusion_steps, name="cosine"):
    betas = []
    if name == "cosine":
        max_beta = 0.999
        f = lambda t: np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2
        for i in range(num_diffusion_steps):
            t1 = i / num_diffusion_steps
            t2 = (i + 1) / num_diffusion_steps
            betas.append(min(1 - f(t2) / f(t1), max_beta))
        betas = np.array(betas)
    elif name == "linear":
        scale = 1000 / num_diffusion_steps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        betas = np.linspace(beta_start, beta_end, num_diffusion_steps, dtype=np.float64)
    else:
        raise NotImplementedError(f"unknown beta schedule: {name}")
    return betas


def extract(arr, timesteps, broadcast_shape, device):
    res = torch.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape).to(device)


def mean_flat(tensor):
    return torch.mean(tensor, dim=list(range(1, len(tensor.shape))))


def normal_kl(mean1, logvar1, mean2, logvar2):
    """
    Compute the KL Divergence between two gaussians

    :param mean1:
    :param logvar1:
    :param mean2:
    :param logvar2:
    :return: KL Divergence between N(mean1,logvar1^2) & N(mean2,logvar2^2))
    """
    return 0.5 * (-1 + logvar2 - logvar1 + torch.exp(logvar1 - logvar2) + ((mean1 - mean2) ** 2) * torch.exp(-logvar2))


def approx_standard_normal_cdf(x):
    """
    A fast approximation of the cumulative distribution function of the
    standard normal.
    """
    return 0.5 * (1.0 + torch.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * torch.pow(x, 3))))


def discretised_gaussian_log_likelihood(x, means, log_scales):
    """
        Compute the log-likelihood of a Gaussian distribution discretizing to a
        given image.
        :param x: the target images. It is assumed that this was uint8 values,
                  rescaled to the range [-1, 1].
        :param means: the Gaussian mean Tensor.
        :param log_scales: the Gaussian log stddev Tensor.
        :return: a tensor like x of log probabilities (in nats).
        """
    assert x.shape == means.shape == log_scales.shape
    centered_x = x - means
    inv_stdv = torch.exp(-log_scales)
    plus_in = inv_stdv * (centered_x + 1.0 / 255.0)
    cdf_plus = approx_standard_normal_cdf(plus_in)

    min_in = inv_stdv * (centered_x - 1.0 / 255.0)
    cdf_min = approx_standard_normal_cdf(min_in)

    log_cdf_plus = torch.log(cdf_plus.clamp(min=1e-12))
    log_one_minus_cdf_min = torch.log((1.0 - cdf_min).clamp(min=1e-12))

    cdf_delta = cdf_plus - cdf_min
    log_probs = torch.where(
            x < -0.999,
            log_cdf_plus,
            torch.where(x > 0.999, log_one_minus_cdf_min, torch.log(cdf_delta.clamp(min=1e-12))),
            )
    assert log_probs.shape == x.shape
    return log_probs




class GaussianDiffusionModel:
    def __init__(
            self,
            img_size,
            betas,
            img_channels=1,
            loss_type="l2",  # l2,l1 hybrid
            loss_weight='none',  # prop t / uniform / None
            noise="gauss",  # gauss / perlin / simplex
            ):
        super().__init__()

        if noise == "gauss":
            self.noise_fn = lambda x, t: torch.randn_like(x)

        self.img_size = img_size
        self.img_channels = img_channels
        self.loss_type = loss_type
        self.num_timesteps = len(betas)

        if loss_weight == 'prop-t':
            self.weights = np.arange(self.num_timesteps, 0, -1)
        elif loss_weight == "uniform":
            self.weights = np.ones(self.num_timesteps)

        self.loss_weight = loss_weight
        alphas = 1 - betas
        self.betas = betas
        self.sqrt_alphas = np.sqrt(alphas)
        self.sqrt_betas = np.sqrt(betas)

        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        # self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:],0.0)


        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
                betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        # log calculation clipped because the posterior variance is 0 at the
        # beginning of the diffusion chain.
        self.posterior_log_variance_clipped = np.log(
                np.append(self.posterior_variance[1], self.posterior_variance[1:])
                )
        self.posterior_mean_coef1 = (
                betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
                (1.0 - self.alphas_cumprod_prev)
                * np.sqrt(alphas)
                / (1.0 - self.alphas_cumprod)
        )

        self.gauss_blur = T.GaussianBlur(kernel_size=31, sigma=3)
        


    def sample_t_with_weights(self, b_size, device):
        p = self.weights / np.sum(self.weights)
        indices_np = np.random.choice(len(p), size=b_size, p=p)
        indices = torch.from_numpy(indices_np).long().to(device)
        weights_np = 1 / len(p) * p[indices_np]
        weights = torch.from_numpy(weights_np).float().to(device)
        return indices, weights

    def predict_x_0_from_eps(self, x_t, t, eps):
        return (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape, x_t.device) * x_t
                - extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape, x_t.device) * eps)

    def predict_eps_from_x_0(self, x_t, t, pred_x_0):
        return (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape, x_t.device) * x_t
                - pred_x_0) \
               / extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape, x_t.device)

    def q_mean_variance(self, x_0, t):
        """
        Get the distribution q(x_t | x_0).
        :param x_start: the [N x C x ...] tensor of noiseless inputs.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :return: A tuple (mean, variance, log_variance), all of x_start's shape.
        """
        mean = (
                extract(self.sqrt_alphas_cumprod, t, x_0.shape, x_0.device) * x_0
        )
        variance = extract(1.0 - self.alphas_cumprod, t, x_0.shape, x_0.device)
        log_variance = extract(
                self.log_one_minus_alphas_cumprod, t, x_0.shape, x_0.device
                )
        return mean, variance, log_variance

    def q_posterior_mean_variance(self, x_0, x_t, t):
        """
        Compute the mean and variance of the diffusion posterior:
            q(x_{t-1} | x_t, x_0)
        """

        # mu (x_t,x_0) = \frac{\sqrt{alphacumprod prev} betas}{1-alphacumprod} *x_0
        # + \frac{\sqrt{alphas}(1-alphacumprod prev)}{ 1- alphacumprod} * x_t
        posterior_mean = (extract(self.posterior_mean_coef1, t, x_t.shape, x_t.device) * x_0
                          + extract(self.posterior_mean_coef2, t, x_t.shape, x_t.device) * x_t)

        # var = \frac{1-alphacumprod prev}{1-alphacumprod} * betas
        posterior_var = extract(self.posterior_variance, t, x_t.shape, x_t.device)
        posterior_log_var_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape, x_t.device)
        return posterior_mean, posterior_var, posterior_log_var_clipped

    def p_mean_variance(self, model, x_t, t, estimate_noise=None):
        """
        Finds the mean & variance from N(x_{t-1}; mu_theta(x_t,t), sigma_theta (x_t,t))

        :param model:
        :param x_t:
        :param t:
        :return:
        """
        if estimate_noise == None:
            estimate_noise_out = model(x_t, t)
            estimate_noise, _ = self._ensure_tensor_and_feats(estimate_noise_out)

        # fixed model variance defined as \hat{\beta}_t - could add learned parameter
        model_var = np.append(self.posterior_variance[1], self.betas[1:])
        model_logvar = np.log(model_var)
        model_var = extract(model_var, t, x_t.shape, x_t.device)
        model_logvar = extract(model_logvar, t, x_t.shape, x_t.device)

        pred_x_0 = self.predict_x_0_from_eps(x_t, t, estimate_noise).clamp(-1, 1)
        model_mean, _, _ = self.q_posterior_mean_variance(
                pred_x_0, x_t, t
                )
        return {
            "mean":         model_mean,
            "variance":     model_var,
            "log_variance": model_logvar,
            "pred_x_0":     pred_x_0,
            }

    def sample_p(self, model, x_t, t, denoise_fn="gauss"):
        out = self.p_mean_variance(model, x_t, t)
        # noise = torch.randn_like(x_t)
        if denoise_fn == "gauss":
            noise = torch.randn_like(x_t) 
        else:
            noise = denoise_fn(x_t, t)

        nonzero_mask = (
            (t != 0).float().view(-1, *([1] * (len(x_t.shape) - 1)))
        )

        sample = out["mean"] + nonzero_mask * torch.exp(0.5 * out["log_variance"]) * noise
        return {"sample": sample, "pred_x_0": out["pred_x_0"]}

    def forward_backward(
            self, model, x, see_whole_sequence="half", t_distance=None, denoise_fn="gauss",
            ):
        assert see_whole_sequence == "whole" or see_whole_sequence == "half" or see_whole_sequence == None

        if t_distance == 0:
            return x.detach()

        if t_distance is None:
            t_distance = self.num_timesteps
        seq = [x.cpu().detach()]
        if see_whole_sequence == "whole":

            for t in range(int(t_distance)):
                t_batch = torch.tensor([t], device=x.device).repeat(x.shape[0])
                # noise = torch.randn_like(x)
                noise = self.noise_fn(x, t_batch).float()
                with torch.no_grad():
                    x = self.sample_q_gradual(x, t_batch, noise)

                seq.append(x.cpu().detach())
        else:
            t_tensor = torch.tensor([t_distance - 1], device=x.device).repeat(x.shape[0])
            x = self.sample_q(
                    x, t_tensor,
                    self.noise_fn(x, t_tensor).float()
                    )
            if see_whole_sequence == "half":
                seq.append(x.cpu().detach())

        for t in range(int(t_distance) - 1, -1, -1):
            t_batch = torch.tensor([t], device=x.device).repeat(x.shape[0])
            with torch.no_grad():
                out = self.sample_p(model, x, t_batch, denoise_fn)
                x = out["sample"]
            if see_whole_sequence:
                seq.append(x.cpu().detach())

        return x.detach() if not see_whole_sequence else seq

    def sample_q(self, x_0, t, noise):
        """
            q (x_t | x_0 )

            :param x_0:
            :param t:
            :param noise:
            :return:
        """
        return (extract(self.sqrt_alphas_cumprod, t, x_0.shape, x_0.device) * x_0 +
                extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape, x_0.device) * noise)

    def sample_q_gradual(self, x_t, t, noise):
        """
        q (x_t | x_{t-1})
        :param x_t:
        :param t:
        :param noise:
        :return:
        """
        return (extract(self.sqrt_alphas, t, x_t.shape, x_t.device) * x_t +
                extract(self.sqrt_betas, t, x_t.shape, x_t.device) * noise)

    def calc_vlb_xt(self, model, x_0, x_t, t, estimate_noise=None):
        # find KL divergence at t
        true_mean, _, true_log_var = self.q_posterior_mean_variance(x_0, x_t, t)
        output = self.p_mean_variance(model, x_t, t, estimate_noise)
        kl = normal_kl(true_mean, true_log_var, output["mean"], output["log_variance"])
        kl = mean_flat(kl) / np.log(2.0)

        decoder_nll = -discretised_gaussian_log_likelihood(
                x_0, output["mean"], log_scales=0.5 * output["log_variance"]
                )
        decoder_nll = mean_flat(decoder_nll) / np.log(2.0)

        nll = torch.where((t == 0), decoder_nll, kl)
        return {"output": nll, "pred_x_0": output["pred_x_0"]}

    def calc_loss(self, model, x_0, t):

        noise = self.noise_fn(x_0, t).float()
        x_t = self.sample_q(x_0, t, noise)
        estimate_noise_out = model(x_t, t)
        estimate_noise, _ = self._ensure_tensor_and_feats(estimate_noise_out)
        loss = {}
        if self.loss_type == "l1":
            loss["loss"] = mean_flat((estimate_noise - noise).abs())
        elif self.loss_type == "l2":
            loss["loss"] = mean_flat((estimate_noise - noise).square())
        elif self.loss_type == "hybrid":
            # add vlb term
            loss["vlb"] = self.calc_vlb_xt(model, x_0, x_t, t, estimate_noise)["output"]
            loss["loss"] = loss["vlb"] + mean_flat((estimate_noise - noise).square())
        else:
            loss["loss"] = mean_flat((estimate_noise - noise).square())
        return loss, x_t, estimate_noise

    @staticmethod
    def _get_arg_value(args, key, default):
        if hasattr(args, "get"):
            value = args.get(key, default)
        else:
            try:
                value = args[key]
            except Exception:
                value = default
        if value == "" or value is None:
            return default
        return value

    @classmethod
    def _get_arg_bool(cls, args, key, default=False):
        value = cls._get_arg_value(args, key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}

    @classmethod
    def _get_arg_float(cls, args, key, default=0.0):
        value = cls._get_arg_value(args, key, default)
        return float(value)

    def _build_timestep_segment_weight(self, normal_t, args, reference_tensor):
        """
        Piecewise guidance schedule over normal_t:
        early (t <= t1), middle (t1 < t < t2), late (t >= t2).
        """
        if not self._get_arg_bool(args, "guidance_timestep_schedule_enable", False):
            return None

        t1 = int(self._get_arg_float(args, "guidance_timestep_schedule_t1", 100))
        t2 = int(self._get_arg_float(args, "guidance_timestep_schedule_t2", 220))
        if t2 < t1:
            t1, t2 = t2, t1

        w_early = self._get_arg_float(args, "guidance_timestep_schedule_w_early", 0.9)
        w_mid = self._get_arg_float(args, "guidance_timestep_schedule_w_mid", 1.1)
        w_late = self._get_arg_float(args, "guidance_timestep_schedule_w_late", 0.9)

        segment_weight = torch.full(normal_t.shape, w_mid, device=normal_t.device, dtype=torch.float32)
        early_weight = torch.full_like(segment_weight, w_early)
        late_weight = torch.full_like(segment_weight, w_late)

        segment_weight = torch.where(normal_t <= t1, early_weight, segment_weight)
        segment_weight = torch.where(normal_t >= t2, late_weight, segment_weight)

        if self._get_arg_bool(args, "guidance_timestep_schedule_detach_weight", True):
            segment_weight = segment_weight.detach()

        view_shape = [segment_weight.shape[0]] + [1] * (reference_tensor.ndim - 1)
        return segment_weight.view(*view_shape).to(dtype=reference_tensor.dtype, device=reference_tensor.device)

    def _build_guidance_scale(self, normal_t, args, reference_tensor, base_scale=1.0):
        base_scale = float(base_scale)
        segment_weight = self._build_timestep_segment_weight(normal_t, args, reference_tensor)
        if segment_weight is None:
            return base_scale
        return segment_weight * base_scale

    def _compute_irf_guidance_weight(self, residual, normal_t, args, anomaly_label=None):
        """
        Build an IRF-based sample-wise guidance weight from whitened residuals.
        """
        norm_eps = self._get_arg_float(args, "single_path_irf_eps", 1e-6)
        residual_norm = extract(
            self.sqrt_one_minus_alphas_cumprod,
            normal_t,
            residual.shape,
            residual.device,
        )
        irf_residual = residual / (residual_norm + norm_eps)

        irf_clip = self._get_arg_float(args, "single_path_irf_clip", 0.0)
        if irf_clip > 0:
            irf_residual = torch.clamp(irf_residual, -irf_clip, irf_clip)

        score_mode = str(self._get_arg_value(args, "single_path_irf_score_mode", "l2")).strip().lower()
        if score_mode == "l1":
            irf_score = mean_flat(irf_residual.abs())
        elif score_mode in {"gaussian", "nll", "gaussian_nll"}:
            ref_irf = irf_residual.detach()
            if anomaly_label is not None:
                normal_mask = anomaly_label == 0
                if normal_mask.ndim == 0:
                    normal_mask = normal_mask.unsqueeze(0)
                if normal_mask.any():
                    ref_irf = ref_irf[normal_mask]

            ref_mean = ref_irf.mean()
            ref_var = ref_irf.var(unbiased=False)
            nll = 0.5 * (
                (irf_residual - ref_mean).square() / (ref_var + norm_eps)
                + torch.log(ref_var + norm_eps)
            )
            irf_score = mean_flat(nll)
        else:
            irf_score = mean_flat(irf_residual.square())

        if self._get_arg_bool(args, "single_path_irf_adaptive_tau", False):
            ref_score = irf_score.detach()
            if anomaly_label is not None:
                normal_mask = anomaly_label == 0
                if normal_mask.ndim == 0:
                    normal_mask = normal_mask.unsqueeze(0)
                if normal_mask.any():
                    ref_score = ref_score[normal_mask]

            tau = ref_score.mean()
            if ref_score.numel() > 1:
                tau = tau + self._get_arg_float(args, "single_path_irf_tau_std_scale", 1.0) * ref_score.std(
                    unbiased=False
                )
        else:
            tau = torch.tensor(
                self._get_arg_float(args, "single_path_irf_tau", 1.0),
                device=residual.device,
                dtype=irf_score.dtype,
            )

        sigmoid_beta = self._get_arg_float(args, "single_path_irf_sigmoid_beta", 4.0)
        gate = torch.sigmoid((irf_score - tau) * sigmoid_beta)

        min_w = self._get_arg_float(args, "single_path_irf_min_weight", 0.5)
        max_w = self._get_arg_float(args, "single_path_irf_max_weight", 1.5)
        if max_w < min_w:
            min_w, max_w = max_w, min_w

        irf_weight = min_w + (max_w - min_w) * gate
        if self._get_arg_bool(args, "single_path_irf_detach_weight", True):
            irf_weight = irf_weight.detach()

        view_shape = [irf_weight.shape[0]] + [1] * (residual.ndim - 1)
        irf_weight = irf_weight.view(*view_shape).to(dtype=residual.dtype)
        return irf_residual, irf_weight

    def _apply_irf_guidance_weight(self, residual, normal_t, args, anomaly_label=None):
        if not self._get_arg_bool(args, "single_path_irf_weight_enable", False):
            return residual
        _irf_residual, irf_weight = self._compute_irf_guidance_weight(
            residual,
            normal_t,
            args,
            anomaly_label=anomaly_label,
        )
        return residual * irf_weight

    @staticmethod
    def _get_model_aux_out(model):
        raw_model = model.module if hasattr(model, "module") else model
        return getattr(raw_model, "_last_aux_out", None)

    @staticmethod
    def _get_model_aux_spatial_gate(model):
        raw_model = model.module if hasattr(model, "module") else model
        aux_head = getattr(raw_model, "aux_struct_head", None)
        if aux_head is None:
            return None
        return getattr(aux_head, "_last_spatial_gate", None)

    @classmethod
    def _is_dual_head_mode(cls, args):
        mode = str(cls._get_arg_value(args, "single_path_proxy_mode", "self")).strip().lower()
        return mode in {"dual_head", "dual-head", "dualhead"} or cls._get_arg_bool(
            args, "single_path_dual_head_enable", False
        )

    def _scale_single_path_residual(self, residual, normal_t, args):
        if not self._is_dual_head_mode(args):
            return residual
        if not self._get_arg_bool(args, "single_path_dual_head_normalize_t", False):
            return residual

        min_denom = self._get_arg_float(args, "single_path_dual_head_min_one_minus_alpha_bar", 0.05)
        one_minus_alpha_bar = 1.0 - extract(
            self.alphas_cumprod,
            normal_t,
            residual.shape,
            residual.device,
        )
        denom = torch.clamp(one_minus_alpha_bar, min=min_denom)
        return residual / denom

    def _spectral_lowpass_project(
            self,
            x: torch.Tensor,
            normal_t: torch.Tensor,
            cutoff_low: float = 0.22,
            cutoff_high: float = 0.08,
            t_max: float = 300.0,
    ) -> torch.Tensor:
        """
        Frequency-Decoupled Norm-Guided Denoising (FD-NGD) spectral projection operator P_low(x; t).
        Applies an exact zero-phase isotropic Gaussian filter in 2D Fourier space with a timestep-adaptive
        normalized frequency cutoff sigma_f(t), emulating the high-frequency anomaly erasure of a noisier
        diffusion trajectory without running a second UNet forward pass.
        """
        b, c, h, w = x.shape
        fy = torch.fft.fftfreq(h, device=x.device, dtype=torch.float32).view(1, 1, h, 1)
        fx = torch.fft.rfftfreq(w, device=x.device, dtype=torch.float32).view(1, 1, 1, w // 2 + 1)
        r2 = fx * fx + fy * fy  # range [0, 0.5]

        t_ratio = (normal_t.float() / max(1.0, float(t_max))).clamp(0.0, 1.5).view(b, 1, 1, 1)
        sigma_f = float(cutoff_low) - (float(cutoff_low) - float(cutoff_high)) * t_ratio.clamp(0.0, 1.0)
        sigma_f = sigma_f.clamp(min=0.03, max=0.5)

        spectral_mask = torch.exp(-r2 / (2.0 * sigma_f * sigma_f))
        x_freq = torch.fft.rfft2(x.float(), dim=(-2, -1))
        x_low = torch.fft.irfft2(x_freq * spectral_mask, s=(h, w), dim=(-2, -1))
        return x_low.to(dtype=x.dtype)

    def _closed_form_spectral_project(
            self,
            model,
            x: torch.Tensor,
            normal_t: torch.Tensor,
            args=None,
            proxy_mix: float = 1.0,
            cutoff_low: float = 0.22,
            cutoff_high: float = 0.08,
            t_max: float = 300.0,
    ) -> torch.Tensor:
        """
        Closed-Form Fidelity-Leakage Spectral Guidance (CF-NGD).
        Uses the paired same-noise optimal radial band gain table h_b*(t) stored in `model.cf_gain_table`,
        projects onto the feasible non-expansive interval [1 - eta_t * rho, 1], and backfills the internal
        FFT mask m_b(t) = 1 - (1 - h_b*(t)) / (eta_t * rho). Falls back to analytical Gaussian during warmup.
        """
        raw_model = model.module if hasattr(model, "module") else model
        table_ready = getattr(raw_model, "cf_table_ready", None)
        gain_table = getattr(raw_model, "cf_gain_table", None)
        anchor_ts = getattr(raw_model, "cf_anchor_ts", None)
        if table_ready is None or gain_table is None or anchor_ts is None or int(table_ready.item()) == 0:
            return self._spectral_lowpass_project(
                x, normal_t, cutoff_low=cutoff_low, cutoff_high=cutoff_high, t_max=t_max
            )

        b, _c, h, w = x.shape
        device = x.device
        n_bnd = int(gain_table.shape[1])
        n_rad = n_bnd - 1

        # Interpolate raw closed-form target gain h_b^raw(t) across anchor timesteps for each sample in batch
        t_f = normal_t.float().to(device=device)
        anc = anchor_ts.float().to(device=device)
        tbl = gain_table.float().to(device=device)
        if anc.numel() == 1:
            h_raw = tbl[0:1].expand(b, n_bnd)
        else:
            t_clamped = t_f.clamp(min=float(anc[0].item()), max=float(anc[-1].item()))
            idx_hi = torch.searchsorted(anc, t_clamped, right=False).clamp(min=1, max=anc.numel() - 1)
            idx_lo = idx_hi - 1
            t_lo = anc[idx_lo]
            t_hi = anc[idx_hi]
            alpha = ((t_clamped - t_lo) / torch.clamp(t_hi - t_lo, min=1e-6)).unsqueeze(1)
            h_raw = (1.0 - alpha) * tbl[idx_lo] + alpha * tbl[idx_hi]

        # Compute exact effective step eta_eff = eta_t * rho for each sample in batch
        one_minus_ab = 1.0 - extract(self.alphas_cumprod, normal_t, (b, 1), device)
        res_scale = self._get_arg_float(args, "single_path_residual_scale", 1.0) if args is not None else 1.0
        cond_w = self._get_arg_float(args, "condition_w", 1.0) if args is not None else 1.0
        cond_sc = self._get_arg_float(args, "single_path_condition_w_scale", 1.0) if args is not None else 1.0
        g_scale = self._build_guidance_scale(normal_t, args, x, base_scale=cond_w * cond_sc) if args is not None else 1.0
        if isinstance(g_scale, torch.Tensor):
            g_scale_2d = g_scale.view(b, 1).float()
        else:
            g_scale_2d = float(g_scale)
        eta_eff = (one_minus_ab * float(res_scale) * g_scale_2d * max(1e-6, float(proxy_mix))).clamp(min=1e-6, max=1.0)

        h_min_cfg = self._get_arg_float(args, "cf_ngd_h_min", 0.0) if args is not None else 0.0
        lower_bound = torch.clamp(1.0 - eta_eff, min=float(h_min_cfg), max=1.0)
        h_star = torch.max(torch.min(h_raw, torch.ones_like(h_raw)), lower_bound)
        h_star[:, 0] = 1.0

        # Exact backfill: m_b = 1 - (1 - h_b*) / eta_eff in [0, 1]
        m_band = (1.0 - (1.0 - h_star) / eta_eff).clamp(0.0, 1.0)

        fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32).view(h, 1).expand(h, w // 2 + 1)
        fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32).view(1, w // 2 + 1).expand(h, w // 2 + 1)
        r = torch.sqrt(fx * fx + fy * fy)
        r_max = (0.5 ** 0.5) + 1e-8
        rad_idx = torch.clamp((r / r_max * n_rad).long() + 1, min=1, max=n_rad)
        rad_idx[0, 0] = 0

        spectral_mask = m_band[:, rad_idx.reshape(-1)].view(b, 1, h, w // 2 + 1)
        x_freq = torch.fft.rfft2(x.float(), dim=(-2, -1))
        x_low = torch.fft.irfft2(x_freq * spectral_mask, s=(h, w), dim=(-2, -1))
        return x_low.to(dtype=x.dtype)

    def _build_single_path_proxy_variant(
            self,
            model,
            x_normal_t,
            normal_t,
            estimate_noise_normal,
            mode="self",
            delta_t=200,
            proxy_mix=1.0,
            detach_high=False,
            detach_aux_for_seg=True,
            freq_cutoff_low=0.22,
            freq_cutoff_high=0.08,
            freq_t_max=300.0,
            args=None,
    ):
        """
        Build a proxy for the missing noisier branch in single-path mode.

        Modes:
        - self (legacy): reproject from normal branch only.
        - freq_lowpass / fd_ngd: parameter-free Fourier low-pass manifold projection (FD-NGD).
        - cf_ngd: paired same-noise closed-form spectral band gain (CF-NGD).
        - pseudo_noisier: create a pseudo high-t state and project it back.
        - dual_head: single-pass auxiliary structure head predicts anomaly-repaired x_0.
        """
        pred_x_0_normal = self.predict_x_0_from_eps(
            x_normal_t, normal_t, estimate_noise_normal
        ).clamp(-1, 1)
        pred_x_t_self = self.sample_q(pred_x_0_normal, normal_t, estimate_noise_normal)

        mode = str(mode).strip().lower()

        pred_x_t_proxy = pred_x_t_self
        proxy_state_t = pred_x_t_self
        pred_x_0_proxy = pred_x_0_normal

        if mode in {"cf_ngd", "cf-ngd", "closed_form_spectral"}:
            proxy_mix = float(max(0.0, min(1.0, proxy_mix)))
            base_x0 = pred_x_0_normal.detach() if detach_high else pred_x_0_normal
            pred_x_0_low = self._closed_form_spectral_project(
                model,
                base_x0,
                normal_t,
                args=args,
                proxy_mix=proxy_mix,
                cutoff_low=freq_cutoff_low,
                cutoff_high=freq_cutoff_high,
                t_max=freq_t_max,
            ).clamp(-1, 1)
            pred_x_t_low = self.sample_q(pred_x_0_low, normal_t, estimate_noise_normal)

            pred_x_t_proxy = (1.0 - proxy_mix) * pred_x_t_self + proxy_mix * pred_x_t_low
            proxy_state_t = pred_x_t_low
            pred_x_0_proxy = pred_x_0_low

        elif mode in {"freq_lowpass", "fd_ngd", "fd-ngd", "spectral"}:
            proxy_mix = float(max(0.0, min(1.0, proxy_mix)))
            base_x0 = pred_x_0_normal.detach() if detach_high else pred_x_0_normal
            pred_x_0_low = self._spectral_lowpass_project(
                base_x0,
                normal_t,
                cutoff_low=freq_cutoff_low,
                cutoff_high=freq_cutoff_high,
                t_max=freq_t_max,
            ).clamp(-1, 1)
            pred_x_t_low = self.sample_q(pred_x_0_low, normal_t, estimate_noise_normal)

            pred_x_t_proxy = (1.0 - proxy_mix) * pred_x_t_self + proxy_mix * pred_x_t_low
            proxy_state_t = pred_x_t_low
            pred_x_0_proxy = pred_x_0_low

        elif mode in {"dual_head", "dual-head", "dualhead"}:
            aux_delta_x0 = self._get_model_aux_out(model)
            if aux_delta_x0 is None:
                raise RuntimeError(
                    "single_path_proxy_mode='dual_head' requires UNet model with dual_head_enable=True."
                )
            proxy_mix = float(max(0.0, min(1.0, proxy_mix)))
            base_x0 = pred_x_0_normal.detach() if detach_high else pred_x_0_normal
            # Raw prediction keeps gradients to train aux_struct_head in _calc_single_path_dual_head_loss
            pred_x_0_struct_raw = pred_x_0_normal.detach() + aux_delta_x0

            # Detach aux_delta_x0 on the path going into seg_model so focal_loss cannot hijack aux_struct_head
            aux_delta_for_guidance = aux_delta_x0.detach() if detach_aux_for_seg else aux_delta_x0
            pred_x_0_struct = (base_x0 + aux_delta_for_guidance).clamp(-1, 1)
            pred_x_t_struct = self.sample_q(pred_x_0_struct, normal_t, estimate_noise_normal)

            pred_x_t_proxy = (1.0 - proxy_mix) * pred_x_t_self + proxy_mix * pred_x_t_struct
            proxy_state_t = pred_x_0_struct_raw
            pred_x_0_proxy = pred_x_0_struct

        elif mode in {"pseudo_noisier", "pseudo-high", "pseudo_high", "v2"}:
            delta_t = max(1, int(delta_t))
            proxy_mix = float(max(0.0, min(1.0, proxy_mix)))

            high_t = torch.clamp(normal_t + delta_t, max=self.num_timesteps - 1)
            x_pseudo_noisier_t = self.sample_q(pred_x_0_normal, high_t, estimate_noise_normal)
            if detach_high:
                x_pseudo_noisier_t = x_pseudo_noisier_t.detach()

            estimate_noise_high = model(x_pseudo_noisier_t, high_t)
            pred_x_0_high = self.predict_x_0_from_eps(
                x_pseudo_noisier_t, high_t, estimate_noise_high
            ).clamp(-1, 1)
            pred_x_t_high = self.sample_q(pred_x_0_high, normal_t, estimate_noise_normal)

            pred_x_t_proxy = (1.0 - proxy_mix) * pred_x_t_self + proxy_mix * pred_x_t_high
            proxy_state_t = x_pseudo_noisier_t
            pred_x_0_proxy = pred_x_0_high

        return pred_x_0_normal, pred_x_t_proxy, proxy_state_t, pred_x_0_proxy

    def _build_single_path_proxy(self, model, x_normal_t, normal_t, estimate_noise_normal, args):
        mode = str(self._get_arg_value(args, "single_path_proxy_mode", "self")).strip().lower()
        if self._get_arg_bool(args, "single_path_dual_head_enable", False) and mode == "self":
            mode = "dual_head"
        delta_t = self._get_arg_float(args, "single_path_delta_t", 200)
        proxy_mix = self._get_arg_float(args, "single_path_proxy_mix", 1.0)
        detach_aux_for_seg = self._get_arg_bool(args, "single_path_dual_head_detach_for_seg", True)
        freq_cutoff_low = self._get_arg_float(args, "fd_ngd_cutoff_low", 0.22)
        freq_cutoff_high = self._get_arg_float(args, "fd_ngd_cutoff_high", 0.08)
        freq_t_max = self._get_arg_float(args, "less_t_range", 300.0)

        if mode in {"dual_head", "dual-head", "dualhead"}:
            default_dh_mix = 1.0 if proxy_mix <= 0.0 else proxy_mix
            proxy_mix = self._get_arg_float(args, "single_path_dual_head_mix", default_dh_mix)
            detach_high = self._get_arg_bool(args, "single_path_dual_head_detach_normal", False)
        elif mode in {"freq_lowpass", "fd_ngd", "fd-ngd", "spectral", "cf_ngd", "cf-ngd", "closed_form_spectral"}:
            default_fd_mix = 1.0 if proxy_mix <= 0.0 else proxy_mix
            proxy_mix = self._get_arg_float(args, "fd_ngd_mix", default_fd_mix)
            detach_high = self._get_arg_bool(args, "fd_ngd_detach_low", False)
        else:
            detach_high = self._get_arg_bool(args, "single_path_proxy_detach_high", False)

        return self._build_single_path_proxy_variant(
            model,
            x_normal_t,
            normal_t,
            estimate_noise_normal,
            mode=mode,
            delta_t=delta_t,
            proxy_mix=proxy_mix,
            detach_high=detach_high,
            detach_aux_for_seg=detach_aux_for_seg,
            freq_cutoff_low=freq_cutoff_low,
            freq_cutoff_high=freq_cutoff_high,
            freq_t_max=freq_t_max,
            args=args,
        )

    def _apply_consistency_guidance_weight(
            self,
            model,
            residual,
            x_normal_t,
            normal_t,
            estimate_noise_normal,
            args,
    ):
        """
        Native dual-proxy consistency weighting:
        compare primary residual with a secondary proxy residual and scale guidance
        by their sample-wise cosine consistency.
        """
        if not self._get_arg_bool(args, "single_path_consistency_enable", False):
            return residual

        second_mode = str(
            self._get_arg_value(args, "single_path_consistency_proxy_mode", "pseudo_noisier")
        ).strip().lower()
        second_delta_t = self._get_arg_float(args, "single_path_consistency_delta_t", 160)
        second_proxy_mix = self._get_arg_float(args, "single_path_consistency_proxy_mix", 1.0)
        second_detach_high = self._get_arg_bool(args, "single_path_consistency_detach_high", True)

        _, pred_x_t_proxy_2, _, _ = self._build_single_path_proxy_variant(
            model,
            x_normal_t,
            normal_t,
            estimate_noise_normal,
            mode=second_mode,
            delta_t=second_delta_t,
            proxy_mix=second_proxy_mix,
            detach_high=second_detach_high,
        )

        second_scale = self._get_arg_float(args, "single_path_consistency_residual_scale", 1.0)
        residual_2 = (pred_x_t_proxy_2 - x_normal_t) * second_scale

        cos_eps = self._get_arg_float(args, "single_path_consistency_cosine_eps", 1e-6)
        if self._get_arg_bool(args, "single_path_consistency_normalize", True):
            norm_eps = self._get_arg_float(args, "single_path_consistency_norm_eps", 1e-6)
            residual_norm = extract(
                self.sqrt_one_minus_alphas_cumprod,
                normal_t,
                residual.shape,
                residual.device,
            )
            residual_1_view = residual / (residual_norm + norm_eps)
            residual_2_view = residual_2 / (residual_norm + norm_eps)
        else:
            residual_1_view = residual
            residual_2_view = residual_2

        residual_1_flat = residual_1_view.flatten(start_dim=1)
        residual_2_flat = residual_2_view.flatten(start_dim=1)
        consistency_cos = F.cosine_similarity(
            residual_1_flat,
            residual_2_flat,
            dim=1,
            eps=cos_eps,
        )
        consistency_gate = (consistency_cos + 1.0) * 0.5

        gate_tau = self._get_arg_float(args, "single_path_consistency_tau", 0.5)
        gate_beta = self._get_arg_float(args, "single_path_consistency_beta", 8.0)
        consistency_gate = torch.sigmoid((consistency_gate - gate_tau) * gate_beta)

        min_w = self._get_arg_float(args, "single_path_consistency_min_weight", 0.5)
        max_w = self._get_arg_float(args, "single_path_consistency_max_weight", 1.5)
        if max_w < min_w:
            min_w, max_w = max_w, min_w

        consistency_weight = min_w + (max_w - min_w) * consistency_gate
        if self._get_arg_bool(args, "single_path_consistency_detach_weight", True):
            consistency_weight = consistency_weight.detach()

        view_shape = [consistency_weight.shape[0]] + [1] * (residual.ndim - 1)
        consistency_weight = consistency_weight.view(*view_shape).to(dtype=residual.dtype)
        return residual * consistency_weight

    def _sample_single_path_distill_noisier_t(self, normal_t, args):
        if self._get_arg_bool(args, "single_path_distill_use_delta_t", False):
            delta_t = max(1, int(self._get_arg_float(args, "single_path_distill_delta_t", 200)))
            return torch.clamp(normal_t + delta_t, max=self.num_timesteps - 1)

        min_t = int(self._get_arg_value(args, "single_path_distill_min_t", args["less_t_range"]))
        min_t = max(0, min_t)
        if min_t >= self.num_timesteps:
            min_t = self.num_timesteps - 1

        if min_t >= self.num_timesteps - 1:
            return torch.full_like(normal_t, self.num_timesteps - 1)

        return torch.randint(min_t, self.num_timesteps, normal_t.shape, device=normal_t.device)

    def _calc_single_path_residual_distill_loss(
            self,
            model,
            x_0,
            x_normal_t,
            normal_t,
            estimate_noise_normal,
            pred_x_t_proxy,
            anomaly_label,
            args,
    ):
        if not self._get_arg_bool(args, "single_path_residual_distill", False):
            return x_normal_t.new_zeros(())

        distill_weight = self._get_arg_float(args, "single_path_distill_weight", 0.0)
        if distill_weight <= 0:
            return x_normal_t.new_zeros(())

        distill_prob = self._get_arg_float(args, "single_path_distill_prob", 1.0)
        distill_prob = float(max(0.0, min(1.0, distill_prob)))
        if distill_prob <= 0:
            return x_normal_t.new_zeros(())
        if distill_prob < 1.0 and torch.rand(1, device=x_0.device).item() >= distill_prob:
            return x_normal_t.new_zeros(())

        noisier_t = self._sample_single_path_distill_noisier_t(normal_t, args)

        with torch.no_grad():
            teacher_noise = self.noise_fn(x_0, noisier_t).float()
            x_noisier_t = self.sample_q(x_0, noisier_t, teacher_noise)
            estimate_noise_noisier = model(x_noisier_t, noisier_t)
            pred_x_0_noisier = self.predict_x_0_from_eps(
                x_noisier_t, noisier_t, estimate_noise_noisier
            ).clamp(-1, 1)
            pred_x_t_teacher = self.sample_q(pred_x_0_noisier, normal_t, estimate_noise_normal)
            teacher_residual = pred_x_t_teacher - x_normal_t

        student_residual = pred_x_t_proxy - x_normal_t

        if self._get_arg_bool(args, "single_path_distill_normalize", True):
            residual_norm = extract(
                self.sqrt_one_minus_alphas_cumprod,
                normal_t,
                x_normal_t.shape,
                x_0.device,
            )
            norm_eps = self._get_arg_float(args, "single_path_distill_eps", 1e-6)
            student_residual = student_residual / (residual_norm + norm_eps)
            teacher_residual = teacher_residual / (residual_norm + norm_eps)

        per_sample_loss = mean_flat((student_residual - teacher_residual).square())

        normal_mask = anomaly_label == 0
        if normal_mask.ndim == 0:
            normal_mask = normal_mask.unsqueeze(0)

        if normal_mask.any():
            return per_sample_loss[normal_mask].mean()
        return x_normal_t.new_zeros(())

    def _ensure_tensor_and_feats(self, model_out):
        if isinstance(model_out, (tuple, list)):
            if len(model_out) == 0:
                raise RuntimeError("model output tuple/list is empty")
            pred = model_out[0]
            feats = model_out[1] if len(model_out) > 1 else None
            if feats is None:
                feats = []
            return pred, list(feats)
        return model_out, []

    def _resize_to(self, feat, ref):
        if feat.shape[-2:] == ref.shape[-2:]:
            return feat
        return F.interpolate(feat, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def _align_feature_channels(self, student_feat, teacher_feat):
        s_ch = student_feat.shape[1]
        t_ch = teacher_feat.shape[1]
        if s_ch == t_ch:
            return student_feat, teacher_feat

        target_ch = min(s_ch, t_ch)
        return student_feat[:, :target_ch], teacher_feat[:, :target_ch]

    def _calc_single_path_multiscale_feature_distill_loss(
            self,
            student_feats,
            teacher_feats,
            anomaly_label,
            args,
    ):
        if not self._get_arg_bool(args, "single_path_feature_distill_enable", False):
            return None

        if not student_feats or not teacher_feats:
            return None

        num_levels = int(self._get_arg_float(args, "single_path_feature_distill_levels", 3))
        num_levels = max(1, num_levels)

        paired = list(zip(student_feats[-num_levels:], teacher_feats[-num_levels:]))
        if len(paired) == 0:
            return None

        l1_ratio = self._get_arg_float(args, "single_path_feature_distill_l1_ratio", 0.0)
        l1_ratio = float(max(0.0, min(1.0, l1_ratio)))

        per_level = []
        for s_feat, t_feat in paired:
            if s_feat is None or t_feat is None:
                continue

            s_aligned = self._resize_to(s_feat, t_feat)
            t_aligned = t_feat
            s_aligned, t_aligned = self._align_feature_channels(s_aligned, t_aligned)

            mse = mean_flat((s_aligned - t_aligned).square())
            if l1_ratio > 0:
                l1 = mean_flat((s_aligned - t_aligned).abs())
                level_loss = (1.0 - l1_ratio) * mse + l1_ratio * l1
            else:
                level_loss = mse
            per_level.append(level_loss)

        if len(per_level) == 0:
            return None

        stacked = torch.stack(per_level, dim=0).mean(dim=0)

        normal_mask = anomaly_label == 0
        if normal_mask.ndim == 0:
            normal_mask = normal_mask.unsqueeze(0)

        if normal_mask.any():
            return stacked[normal_mask].mean()
        return stacked.new_zeros(())

    @staticmethod
    def _masked_mean(tensor, mask, eps=1e-6):
        if mask is None:
            return tensor.mean()
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if mask.shape[-2:] != tensor.shape[-2:]:
            mask = F.interpolate(mask.float(), size=tensor.shape[-2:], mode="nearest")
        mask_exp = mask.to(dtype=tensor.dtype, device=tensor.device).expand_as(tensor)
        denom = mask_exp.sum()
        if denom <= eps:
            return tensor.new_zeros(())
        return (tensor * mask_exp).sum() / (denom + eps)

    def _calc_single_path_dual_head_loss(
            self,
            model,
            pred_x_0_normal,
            pred_x_0_struct_raw,
            clean_x_0,
            anomaly_mask,
            args,
    ):
        if not self._is_dual_head_mode(args):
            return pred_x_0_normal.new_zeros(())

        dh_weight = self._get_arg_float(args, "single_path_dual_head_loss_weight", 1.0)
        if dh_weight <= 0.0 or clean_x_0 is None:
            return pred_x_0_normal.new_zeros(())

        target_clean = clean_x_0.to(dtype=pred_x_0_struct_raw.dtype, device=pred_x_0_struct_raw.device)
        base_normal_detached = pred_x_0_normal.detach()
        aux_delta = pred_x_0_struct_raw - base_normal_detached

        if anomaly_mask is not None:
            fg_mask = anomaly_mask.to(dtype=target_clean.dtype, device=target_clean.device)
            if fg_mask.ndim == 3:
                fg_mask = fg_mask.unsqueeze(1)
            fg_mask = fg_mask.clamp(0.0, 1.0)
            bg_mask = (1.0 - fg_mask).clamp(0.0, 1.0)
        else:
            fg_mask = None
            bg_mask = None

        err_struct = 0.5 * F.smooth_l1_loss(
            pred_x_0_struct_raw, target_clean, reduction="none", beta=0.05
        ) + 0.5 * (pred_x_0_struct_raw - target_clean).square()

        struct_clamped = pred_x_0_struct_raw.clamp(-1, 1)
        grad_x_err = (
            (struct_clamped[:, :, :, 1:] - struct_clamped[:, :, :, :-1])
            - (target_clean[:, :, :, 1:] - target_clean[:, :, :, :-1])
        ).abs()
        grad_y_err = (
            (struct_clamped[:, :, 1:, :] - struct_clamped[:, :, :-1, :])
            - (target_clean[:, :, 1:, :] - target_clean[:, :, :-1, :])
        ).abs()

        fg_weight = self._get_arg_float(args, "single_path_dual_head_anom_weight", 2.0)
        grad_weight = self._get_arg_float(args, "single_path_dual_head_grad_weight", 0.5)
        bg_preserve_weight = self._get_arg_float(args, "single_path_dual_head_bg_preserve_weight", 1.0)
        gate_sup_weight = self._get_arg_float(args, "single_path_dual_head_gate_weight", 0.25)

        delta_penalty = aux_delta.abs() + 0.5 * aux_delta.square()
        spatial_gate = self._get_model_aux_spatial_gate(model)

        if fg_mask is not None and bg_mask is not None:
            loss_fg_repair = fg_weight * self._masked_mean(err_struct, fg_mask)
            fg_x = torch.maximum(fg_mask[:, :, :, 1:], fg_mask[:, :, :, :-1])
            fg_y = torch.maximum(fg_mask[:, :, 1:, :], fg_mask[:, :, :-1, :])
            loss_grad = 0.5 * (
                self._masked_mean(grad_x_err, fg_x) + self._masked_mean(grad_y_err, fg_y)
            )
            loss_bg_preserve = self._masked_mean(delta_penalty, bg_mask)

            loss_gate = pred_x_0_normal.new_zeros(())
            if spatial_gate is not None and gate_sup_weight > 0.0:
                gate_target = fg_mask
                if gate_target.shape[-2:] != spatial_gate.shape[-2:]:
                    gate_target = F.interpolate(gate_target, size=spatial_gate.shape[-2:], mode="nearest")
                loss_gate_bg = self._masked_mean(spatial_gate.square(), (1.0 - gate_target).clamp(0.0, 1.0))
                loss_gate_fg = self._masked_mean((1.0 - spatial_gate).square(), gate_target)
                loss_gate = loss_gate_bg + 0.5 * loss_gate_fg
        else:
            loss_fg_repair = err_struct.mean()
            loss_grad = 0.5 * (grad_x_err.mean() + grad_y_err.mean())
            loss_bg_preserve = delta_penalty.mean()
            loss_gate = pred_x_0_normal.new_zeros(())

        return (
            loss_fg_repair
            + grad_weight * loss_grad
            + bg_preserve_weight * loss_bg_preserve
            + gate_sup_weight * loss_gate
        )

    def _calc_cgsc_gate_loss(self, model, anomaly_mask, args):
        if not self._get_arg_bool(args, "cgsc_enable", False):
            return None
        raw_model = model.module if hasattr(model, "module") else model
        cgsc_aux_list = getattr(raw_model, "_last_cgsc_logits", None)
        if not cgsc_aux_list:
            return None

        per_gate_losses = []
        for item in cgsc_aux_list:
            logit = item["logit"]
            hallu_s = item["hallu_s"]
            target_s = item["target_s"]
            h_sz, w_sz = logit.shape[-2:]

            if anomaly_mask is not None:
                fg = anomaly_mask.to(dtype=logit.dtype, device=logit.device)
                if fg.ndim == 3:
                    fg = fg.unsqueeze(1)
                if fg.shape[-2:] != (h_sz, w_sz):
                    fg = F.interpolate(fg.float(), size=(h_sz, w_sz), mode="bilinear", align_corners=False)
                fg = fg.clamp(0.0, 1.0)
                bg = (1.0 - fg).clamp(0.0, 1.0)
            else:
                fg = None
                bg = None

            # 1) Train hallu_proj strictly on normal background pixels (M == 0)
            mse_map = (hallu_s - target_s).square()
            cos_map = 1.0 - F.cosine_similarity(hallu_s.float(), target_s.float(), dim=1, eps=1e-6).unsqueeze(1)
            hallu_err = mse_map.mean(dim=1, keepdim=True) + 0.5 * cos_map.to(dtype=logit.dtype)
            loss_hallu = self._masked_mean(hallu_err, bg) if bg is not None else hallu_err.mean()

            # 2) Train gate_net with balanced BG/FG BCE so gate -> 1 on normal and -> 1-max_suppress on anomalies
            bce_bg = F.binary_cross_entropy_with_logits(logit, torch.zeros_like(logit), reduction="none")
            bce_fg = F.binary_cross_entropy_with_logits(logit, torch.ones_like(logit), reduction="none")
            if bg is not None and fg is not None:
                loss_gate = self._masked_mean(bce_bg, bg)
                if fg.sum() > 1e-4:
                    loss_gate = 0.5 * loss_gate + 0.5 * self._masked_mean(bce_fg, fg)
            else:
                loss_gate = bce_bg.mean()

            per_gate_losses.append(loss_hallu + loss_gate)

        if not per_gate_losses:
            return None
        return torch.stack(per_gate_losses, dim=0).mean()

    def norm_guided_one_step_denoising(self, model, x_0, anomaly_label, args, clean_x_0=None, anomaly_mask=None):
        # two-scale t
        normal_t = torch.randint(0, args["less_t_range"], (x_0.shape[0],),device=x_0.device)

        noise_normal = self.noise_fn(x_0, normal_t).float()
        x_normal_t = self.sample_q(x_0, normal_t, noise_normal)
        estimate_noise_normal_out = model(x_normal_t, normal_t)
        estimate_noise_normal, normal_student_feats = self._ensure_tensor_and_feats(estimate_noise_normal_out)

        normal_loss = {}
        if self.loss_type == "l1":
            normal_loss["loss"] = mean_flat((estimate_noise_normal - noise_normal).abs())
        elif self.loss_type == "l2":
            normal_loss["loss"] = mean_flat((estimate_noise_normal - noise_normal).square())
        elif self.loss_type == "hybrid":
            normal_loss["vlb"] = self.calc_vlb_xt(model, x_0, x_normal_t, normal_t, estimate_noise_normal)["output"]
            normal_loss["loss"] = normal_loss["vlb"] + mean_flat((estimate_noise_normal - noise_normal).square())
        else:
            normal_loss["loss"] = mean_flat((estimate_noise_normal - noise_normal).square())

        if self._get_arg_bool(args, "diffusion_single_path", False):
            loss_scale = self._get_arg_float(args, "single_path_loss_scale", 2.0)
            condition_scale = self._get_arg_float(args, "single_path_condition_w_scale", 1.0)

            pred_x_0_normal, pred_x_t_proxy, proxy_state_t, _pred_x_0_proxy = self._build_single_path_proxy(
                model, x_normal_t, normal_t, estimate_noise_normal, args
            )

            residual_scale = self._get_arg_float(args, "single_path_residual_scale", 1.0)
            residual = (pred_x_t_proxy - x_normal_t) * residual_scale
            residual = self._scale_single_path_residual(residual, normal_t, args)
            residual = self._apply_consistency_guidance_weight(
                model,
                residual,
                x_normal_t,
                normal_t,
                estimate_noise_normal,
                args,
            )
            residual = self._apply_irf_guidance_weight(
                residual,
                normal_t,
                args,
                anomaly_label=anomaly_label,
            )

            guidance_scale = self._build_guidance_scale(
                normal_t,
                args,
                x_normal_t,
                base_scale=self._get_arg_float(args, "condition_w", 1.0) * condition_scale,
            )

            estimate_noise_hat = estimate_noise_normal - extract(
                self.sqrt_one_minus_alphas_cumprod,
                normal_t,
                x_normal_t.shape,
                x_0.device,
            ) * guidance_scale * residual

            pred_x_0_norm_guided_raw = self.predict_x_0_from_eps(x_normal_t, normal_t, estimate_noise_hat)
            pred_x_0_norm_guided = pred_x_0_norm_guided_raw.clamp(-1, 1)

            # Approximate the two-path training loss with scaled single-path noise loss.
            normal_noise_loss = (normal_loss["loss"] * loss_scale)[anomaly_label == 0].mean()
            if torch.isnan(normal_noise_loss):
                normal_noise_loss = x_normal_t.new_zeros(())

            dual_head_loss = x_normal_t.new_zeros(())
            dual_head_loss_weight = self._get_arg_float(args, "single_path_dual_head_loss_weight", 1.0)
            if self._is_dual_head_mode(args) and dual_head_loss_weight > 0.0:
                dual_head_loss = self._calc_single_path_dual_head_loss(
                    model=model,
                    pred_x_0_normal=pred_x_0_normal,
                    pred_x_0_struct_raw=proxy_state_t,
                    clean_x_0=clean_x_0,
                    anomaly_mask=anomaly_mask,
                    args=args,
                )

            distill_loss = x_normal_t.new_zeros(())
            if self._get_arg_bool(args, "single_path_residual_distill", False):
                distill_loss = self._calc_single_path_residual_distill_loss(
                    model,
                    x_0,
                    x_normal_t,
                    normal_t,
                    estimate_noise_normal,
                    pred_x_t_proxy,
                    anomaly_label,
                    args,
                )

            feature_distill_loss = x_normal_t.new_zeros(())
            feature_distill_weight = self._get_arg_float(args, "single_path_feature_distill_weight", 0.0)
            if (
                    self._get_arg_bool(args, "single_path_feature_distill_enable", False)
                    and feature_distill_weight > 0
            ):
                noisier_t = self._sample_single_path_distill_noisier_t(normal_t, args)
                with torch.no_grad():
                    teacher_noise = self.noise_fn(x_0, noisier_t).float()
                    x_noisier_t = self.sample_q(x_0, noisier_t, teacher_noise)
                    teacher_out = model(x_noisier_t, noisier_t)
                    _teacher_est_noise, teacher_feats = self._ensure_tensor_and_feats(teacher_out)

                maybe_feat_loss = self._calc_single_path_multiscale_feature_distill_loss(
                    normal_student_feats,
                    teacher_feats,
                    anomaly_label,
                    args,
                )
                if maybe_feat_loss is not None:
                    feature_distill_loss = maybe_feat_loss

            cgsc_loss = x_normal_t.new_zeros(())
            cgsc_loss_weight = self._get_arg_float(args, "cgsc_loss_weight", 0.3)
            if self._get_arg_bool(args, "cgsc_enable", False) and cgsc_loss_weight > 0.0:
                maybe_cgsc = self._calc_cgsc_gate_loss(model, anomaly_mask, args)
                if maybe_cgsc is not None:
                    cgsc_loss = maybe_cgsc

            distill_weight = self._get_arg_float(args, "single_path_distill_weight", 0.0)
            loss = (
                    normal_noise_loss
                    + dual_head_loss_weight * dual_head_loss
                    + cgsc_loss_weight * cgsc_loss
                    + distill_weight * distill_loss
                    + feature_distill_weight * feature_distill_loss
            )
            if torch.isnan(loss):
                loss.fill_(0.0)

            return loss, pred_x_0_norm_guided, normal_t, x_normal_t, proxy_state_t

        noisier_t = torch.randint(args["less_t_range"],self.num_timesteps,(x_0.shape[0],),device=x_0.device)
        noisier_loss, x_noiser_t, estimate_noise_noisier = self.calc_loss(model, x_0, noisier_t)
        
        pred_x_0_noisier = self.predict_x_0_from_eps(x_noiser_t, noisier_t, estimate_noise_noisier).clamp(-1, 1)
        pred_x_t_noisier = self.sample_q(pred_x_0_noisier, normal_t, estimate_noise_normal)   

        # Only calculate the noise loss of normal samples according to formula 9.
        loss = (normal_loss["loss"]+noisier_loss["loss"])[anomaly_label==0].mean()
        # When the batch size is small, it may lead to an entire batch consisting solely of abnormal samples
        # If they are all abnormal samples, set loss to 0.
        if torch.isnan(loss):
            loss.fill_(0.0)

        guidance_scale = self._build_guidance_scale(
            normal_t,
            args,
            x_normal_t,
            base_scale=self._get_arg_float(args, "condition_w", 1.0),
        )
        estimate_noise_hat = estimate_noise_normal - extract(self.sqrt_one_minus_alphas_cumprod, normal_t, x_normal_t.shape, x_0.device) * guidance_scale * (pred_x_t_noisier-x_normal_t)
        pred_x_0_norm_guided = self.predict_x_0_from_eps(x_normal_t, normal_t, estimate_noise_hat).clamp(-1, 1)

        return loss,pred_x_0_norm_guided,normal_t,x_normal_t,x_noiser_t


    def norm_guided_one_step_denoising_eval(self, model, x_0, normal_t,noisier_t,args):

        
        normal_loss, x_normal_t, estimate_noise_normal = self.calc_loss(model, x_0, normal_t)

        if self._get_arg_bool(args, "diffusion_single_path", False):
            loss_scale = self._get_arg_float(args, "single_path_loss_scale", 2.0)
            condition_scale = self._get_arg_float(args, "single_path_condition_w_scale", 1.0)

            loss = (normal_loss["loss"] * loss_scale).mean()
            pred_x_0_normal, pred_x_t_proxy, proxy_state_t, pred_x_0_proxy = self._build_single_path_proxy(
                model, x_normal_t, normal_t, estimate_noise_normal, args
            )

            residual_scale = self._get_arg_float(args, "single_path_residual_scale", 1.0)
            residual = (pred_x_t_proxy - x_normal_t) * residual_scale
            residual = self._scale_single_path_residual(residual, normal_t, args)
            residual = self._apply_consistency_guidance_weight(
                model,
                residual,
                x_normal_t,
                normal_t,
                estimate_noise_normal,
                args,
            )
            residual = self._apply_irf_guidance_weight(
                residual,
                normal_t,
                args,
                anomaly_label=None,
            )

            guidance_scale = self._build_guidance_scale(
                normal_t,
                args,
                x_normal_t,
                base_scale=self._get_arg_float(args, "condition_w", 1.0) * condition_scale,
            )

            estimate_noise_hat = estimate_noise_normal - extract(
                self.sqrt_one_minus_alphas_cumprod,
                normal_t,
                x_0.shape,
                x_0.device,
            ) * guidance_scale * residual
            pred_x_0_norm_guided = self.predict_x_0_from_eps(x_normal_t, normal_t, estimate_noise_hat).clamp(-1, 1)

            return (
                loss,
                pred_x_0_norm_guided,
                pred_x_0_normal,
                pred_x_0_proxy,
                x_normal_t,
                proxy_state_t,
                pred_x_t_proxy,
            )

        noisier_loss, x_noisier_t, estimate_noise_noisier = self.calc_loss(model, x_0, noisier_t)

        pred_x_0_noisier = self.predict_x_0_from_eps(x_noisier_t, noisier_t, estimate_noise_noisier).clamp(-1, 1)
        pred_x_t_noisier = self.sample_q(pred_x_0_noisier, normal_t, estimate_noise_normal)    

        loss = (normal_loss["loss"]+noisier_loss["loss"]).mean()
        pred_x_0_normal = self.predict_x_0_from_eps(x_normal_t, normal_t, estimate_noise_normal).clamp(-1, 1)
        guidance_scale = self._build_guidance_scale(
            normal_t,
            args,
            x_normal_t,
            base_scale=self._get_arg_float(args, "condition_w", 1.0),
        )
        estimate_noise_hat = estimate_noise_normal - extract(self.sqrt_one_minus_alphas_cumprod, normal_t, x_0.shape, x_0.device) * guidance_scale * (pred_x_t_noisier-x_normal_t)
        pred_x_0_norm_guided = self.predict_x_0_from_eps(x_normal_t, normal_t, estimate_noise_hat).clamp(-1, 1)
        
        return loss,pred_x_0_norm_guided,pred_x_0_normal,pred_x_0_noisier,x_normal_t,x_noisier_t,pred_x_t_noisier  
    

    def noise_t(self, model, x_0, t,args):
        loss, x_t, estimate_noise = self.calc_loss(model, x_0, t)
        loss = (loss["loss"] ).mean()
        pred_x_0 = self.predict_x_0_from_eps(x_t, t, estimate_noise).clamp(-1, 1)
        return loss,pred_x_0,x_t

