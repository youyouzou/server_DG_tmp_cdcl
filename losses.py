from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


# -------------------------
# Basic supervised objective
# -------------------------

def cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    return F.cross_entropy(logits, targets, label_smoothing=label_smoothing)


def compute_objective(
    method: str,
    logits: torch.Tensor,
    targets: torch.Tensor,
    envs: torch.Tensor,
    epoch: int,
    label_smoothing: float,
):
    """ERM objective. Non-ERM structured objectives are implemented below."""
    method = str(method).lower()
    if method != "erm":
        raise ValueError(f"compute_objective only supports method='erm', got: {method}")

    loss = cross_entropy_loss(logits, targets, label_smoothing=label_smoothing)
    aux = {
        "erm_loss": float(loss.detach().item()),
        "erm_term": float(loss.detach().item()),
        "penalty": 0.0,
        "weight": 0.0,
        "penalty_type": "erm",
    }
    return loss, aux


# -------------------------
# Shared channel-counterfactual utilities
# -------------------------

def _forward_model_with_features(
    model,
    representation: str,
    raw_inputs: torch.Tensor,
    stft_inputs: Optional[torch.Tensor] = None,
):
    """Forward wrapper. Project models are expected to expose return_features=True."""
    rep = str(representation).lower()
    if rep == "raw_stft_dual":
        out = model((raw_inputs, stft_inputs), return_features=True)
    else:
        out = model(raw_inputs, return_features=True)

    if isinstance(out, tuple) and len(out) == 2:
        return out
    # Fallback for older models: use logits as a low-dimensional feature proxy.
    return out, out


def _ramp_weight(base_weight: float, epoch: int, anneal_epochs: int) -> float:
    base_weight = float(base_weight)
    anneal_epochs = int(anneal_epochs)
    if base_weight <= 0.0:
        return 0.0
    if anneal_epochs <= 0:
        return base_weight
    progress = min(1.0, float(epoch + 1) / float(max(anneal_epochs, 1)))
    return base_weight * progress


def _make_cross_env_permutation(envs: torch.Tensor, cross_env_only: bool = True) -> torch.Tensor:
    """Choose static-channel donors. Prefer donors from a different environment."""
    batch_size = int(envs.numel())
    device = envs.device
    if batch_size <= 1:
        return torch.arange(batch_size, device=device)

    if not cross_env_only or torch.unique(envs).numel() <= 1:
        perm = torch.randperm(batch_size, device=device)
        if bool(torch.any(perm == torch.arange(batch_size, device=device))):
            perm = torch.roll(perm, shifts=1, dims=0)
        return perm

    donors = []
    all_indices = torch.arange(batch_size, device=device)
    for i in range(batch_size):
        candidates = all_indices[envs != envs[i]]
        if candidates.numel() == 0:
            candidates = all_indices[all_indices != i]
        choice = candidates[torch.randint(0, int(candidates.numel()), (1,), device=device)]
        donors.append(choice)
    return torch.cat(donors, dim=0)


def _get_clip_range(cfg: Dict[str, Any], key: str, default):
    value = cfg.get(key, default)
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return default
    low = float(min(value[0], value[1]))
    high = float(max(value[0], value[1]))
    if high < low:
        low, high = high, low
    return low, high


def _time_mean_std(x: torch.Tensor, time_dim: int, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return temporal mean/std with keepdim=True for channel-style transfer."""
    mu = x.mean(dim=time_dim, keepdim=True)
    sigma = x.std(dim=time_dim, keepdim=True, unbiased=False).clamp_min(float(eps))
    return mu, sigma


def _temporal_median(x: torch.Tensor, time_dim: int) -> torch.Tensor:
    return torch.median(x, dim=time_dim, keepdim=True).values


def _rebuild_raw_delta_channel(cf_amp: torch.Tensor) -> torch.Tensor:
    # cf_amp: [B, 1, T, F]
    delta = torch.zeros_like(cf_amp)
    delta[:, :, 1:, :] = cf_amp[:, :, 1:, :] - cf_amp[:, :, :-1, :]
    return delta


def channel_style_transfer_raw(
    raw_inputs: torch.Tensor,
    donor_perm: torch.Tensor,
    cfg: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""
    Counterfactual Channel Style Transfer in raw CSI amplitude space.

    Formula for the amplitude channel:
        x_i_cf = sigma_t(x_j) * (x_i - mu_t(x_i)) / (sigma_t(x_i) + eps) + mu_t(x_j)

    raw_inputs is [B, C, T, F]. Channel 0 is treated as raw CSI amplitude.
    If channel 1 exists, it is rebuilt as the signed temporal-delta channel of
    the generated counterfactual amplitude so that raw_delta mode stays valid.

    Returns:
        cf_raw: counterfactual raw tensor with the same shape as raw_inputs
        ratio:  sigma_j / sigma_i with shape [B, 1, 1, F], optionally clipped
    """
    if raw_inputs.ndim != 4:
        raise ValueError(f"raw_inputs must have shape [B, C, T, F], got {tuple(raw_inputs.shape)}")

    eps = float(cfg.get("style_eps", cfg.get("eps", 1e-6)))
    amp = raw_inputs[:, 0:1, :, :]

    mu_i, sigma_i = _time_mean_std(amp, time_dim=2, eps=eps)
    mu_j = mu_i[donor_perm]
    sigma_j = sigma_i[donor_perm]

    ratio = sigma_j / (sigma_i + eps)
    clip_range = _get_clip_range(cfg, "style_ratio_clip", cfg.get("sigma_ratio_clip", [0.5, 2.0]))
    if clip_range is not None:
        ratio = ratio.clamp(min=float(clip_range[0]), max=float(clip_range[1]))

    cf_amp = ratio * (amp - mu_i) + mu_j

    # Optional convex mixing with the original amplitude. Default=1 keeps the
    # exact counterfactual formula. Smaller values make the perturbation milder.
    strength = float(cfg.get("style_strength", 1.0))
    if strength < 1.0:
        strength = max(strength, 0.0)
        cf_amp = strength * cf_amp + (1.0 - strength) * amp

    if raw_inputs.size(1) == 1:
        cf_raw = cf_amp
    else:
        channels = [cf_amp, _rebuild_raw_delta_channel(cf_amp)]
        if raw_inputs.size(1) > 2:
            channels.append(raw_inputs[:, 2:, :, :])
        cf_raw = torch.cat(channels, dim=1)

    return cf_raw, ratio


def channel_style_transfer_stft(
    stft_inputs: Optional[torch.Tensor],
    raw_style_ratio: torch.Tensor,
    mode: str = "channel_scale",
) -> Optional[torch.Tensor]:
    """
    Build the STFT-side counterfactual input.

    In this project STFT features are precomputed and normalized before the
    training loop, so we cannot exactly run STFT(x_cf - median(x_cf)) here.
    The default 'channel_scale' mode applies the same per-subcarrier dynamic
    scale sigma_j/sigma_i to the STFT channels, which approximates the effect
    of recomputing STFT from the channel-style-transferred raw signal.

    Supported modes:
        - 'channel_scale' / 'scale': multiply STFT channel c by raw ratio c.
        - 'reuse': keep original STFT input unchanged.
    """
    if stft_inputs is None:
        return None
    mode = str(mode).lower()
    if mode == "reuse":
        return stft_inputs
    if mode not in {"channel_scale", "scale", "ratio_scale"}:
        raise ValueError("stft_counterfactual_mode must be 'channel_scale' or 'reuse'")
    if stft_inputs.ndim != 4:
        raise ValueError(f"stft_inputs must have shape [B, C, T, F], got {tuple(stft_inputs.shape)}")

    # raw_style_ratio: [B,1,1,F_raw]. STFT channels correspond to raw subcarriers.
    ratio = raw_style_ratio.squeeze(1).squeeze(1)  # [B, F_raw]
    if ratio.size(1) != stft_inputs.size(1):
        # If a future STFT implementation has a different channel count, fall
        # back to no STFT-side perturbation rather than producing invalid shape.
        return stft_inputs
    return stft_inputs * ratio[:, :, None, None]


def recombine_raw_static_dynamic(
    raw_inputs: torch.Tensor,
    donor_perm: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Backward-compatible wrapper. It now uses channel-style transfer rather than
    median static + alpha dynamic recombination.
    """
    cfg = {"style_ratio_clip": None}
    cf_raw, _ = channel_style_transfer_raw(raw_inputs, donor_perm, cfg)
    return cf_raw


def recombine_generic_static_dynamic(
    inputs: torch.Tensor,
    donor_perm: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    time_dim: int = 2,
) -> torch.Tensor:
    """Kept only for backward compatibility with older imports."""
    if inputs is None:
        return None
    if inputs.ndim != 4:
        raise ValueError(f"inputs must have shape [B, C, T, F], got {tuple(inputs.shape)}")
    static = _temporal_median(inputs, time_dim=time_dim)
    dynamic = inputs - static
    if alpha is None:
        alpha = torch.ones(inputs.size(0), 1, 1, 1, device=inputs.device, dtype=inputs.dtype)
    return static[donor_perm] + alpha * dynamic


def make_counterfactual_inputs(
    raw_inputs: torch.Tensor,
    stft_inputs: Optional[torch.Tensor],
    representation: str,
    envs: torch.Tensor,
    cfg: Dict[str, Any],
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    r"""
    Build channel-counterfactual samples with CSI channel-style transfer:

        x_i_cf = sigma_t(x_j) * (x_i - mu_t(x_i)) / (sigma_t(x_i) + eps) + mu_t(x_j)

    Donor x_j is preferably sampled from a different source environment. For
    raw_stft_dual, the raw counterfactual is physically constructed in raw CSI
    amplitude space. Since this training pipeline uses precomputed STFT tensors,
    the STFT-side counterfactual defaults to per-subcarrier channel scaling,
    which is the closest cheap approximation to recomputing
    STFT(x_i_cf - median(x_i_cf)) inside the training loop.
    """
    rep = str(representation).lower()
    cross_env_only = bool(cfg.get("cross_env_static", True))
    donor_perm = _make_cross_env_permutation(envs=envs, cross_env_only=cross_env_only)

    if rep == "raw_stft_dual":
        cf_raw, style_ratio = channel_style_transfer_raw(raw_inputs, donor_perm, cfg)
        stft_mode = str(cfg.get("stft_counterfactual_mode", "channel_scale")).lower()
        cf_stft = channel_style_transfer_stft(stft_inputs, style_ratio, mode=stft_mode)
        return cf_raw, cf_stft, donor_perm

    if rep == "raw":
        cf_raw, _ = channel_style_transfer_raw(raw_inputs, donor_perm, cfg)
        return cf_raw, None, donor_perm

    if rep == "stft":
        # STFT-only has no raw amplitude to define mu_t/sigma_t physically.
        # Keep the old generic static-dynamic recombination as a fallback.
        cf_stft_as_raw = recombine_generic_static_dynamic(raw_inputs, donor_perm, alpha=None, time_dim=2)
        return cf_stft_as_raw, None, donor_perm

    raise ValueError("input_representation must be one of ['raw', 'stft', 'raw_stft_dual']")


# Backward-compatible alias for previous CDCL code paths.
make_cdcl_counterfactual_inputs = make_counterfactual_inputs


# -------------------------
# Channel style / dependence utilities
# -------------------------

def _raw_static_profile(raw_inputs: torch.Tensor) -> torch.Tensor:
    """Return static amplitude profile [B, F] from raw input [B, C, T, F]."""
    if raw_inputs.ndim != 4:
        raise ValueError(f"raw_inputs must have shape [B, C, T, F], got {tuple(raw_inputs.shape)}")
    amp = raw_inputs[:, 0, :, :]
    return torch.median(amp, dim=1).values


def _generic_static_profile(inputs: torch.Tensor) -> torch.Tensor:
    """Return flattened static profile from generic [B, C, T, F] input."""
    if inputs.ndim != 4:
        raise ValueError(f"inputs must have shape [B, C, T, F], got {tuple(inputs.shape)}")
    static = torch.median(inputs, dim=2).values
    return static.flatten(1)


def static_profile(
    raw_inputs: torch.Tensor,
    stft_inputs: Optional[torch.Tensor],
    representation: str,
) -> torch.Tensor:
    rep = str(representation).lower()
    if rep in {"raw", "raw_stft_dual"}:
        return _raw_static_profile(raw_inputs)
    return _generic_static_profile(raw_inputs)


def channel_style_statistics_from_raw(raw_inputs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Physically motivated continuous channel-style proxy from amplitude input."""
    if raw_inputs.ndim != 4:
        raise ValueError(f"raw_inputs must have shape [B, C, T, F], got {tuple(raw_inputs.shape)}")

    amp = raw_inputs[:, 0, :, :]  # [B, T, F]
    static = torch.median(amp, dim=1).values  # [B, F]
    dynamic = amp - static.unsqueeze(1)

    mean_profile = amp.mean(dim=1)
    std_profile = amp.std(dim=1, unbiased=False)
    dyn_energy_profile = dynamic.pow(2).mean(dim=1)

    total_power = amp.pow(2).mean(dim=(1, 2), keepdim=False).unsqueeze(1)
    static_energy = static.pow(2).mean(dim=1, keepdim=True)
    dynamic_energy = dynamic.pow(2).mean(dim=(1, 2), keepdim=False).unsqueeze(1)
    dyn_static_ratio = dynamic_energy / (static_energy + eps)

    if static.size(1) > 1:
        freq_smoothness = (static[:, 1:] - static[:, :-1]).abs().mean(dim=1, keepdim=True)
    else:
        freq_smoothness = torch.zeros_like(total_power)

    style = torch.cat(
        [
            static,
            mean_profile,
            std_profile,
            dyn_energy_profile,
            total_power,
            static_energy,
            dynamic_energy,
            dyn_static_ratio,
            freq_smoothness,
        ],
        dim=1,
    )
    return style


def channel_style_statistics_generic(inputs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fallback channel-style proxy for STFT-only input [B, C, T, F]."""
    if inputs.ndim != 4:
        raise ValueError(f"inputs must have shape [B, C, T, F], got {tuple(inputs.shape)}")
    static = torch.median(inputs, dim=2).values  # [B, C, F]
    dynamic = inputs - static.unsqueeze(2)
    static_flat = static.flatten(1)
    mean_ch = inputs.mean(dim=(2, 3))
    std_ch = inputs.std(dim=(2, 3), unbiased=False)
    dyn_energy = dynamic.pow(2).mean(dim=(2, 3))
    total_power = inputs.pow(2).mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
    static_energy = static.pow(2).mean(dim=(1, 2), keepdim=False).unsqueeze(1)
    dynamic_energy = dynamic.pow(2).mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
    ratio = dynamic_energy / (static_energy + eps)
    return torch.cat([static_flat, mean_ch, std_ch, dyn_energy, total_power, static_energy, dynamic_energy, ratio], dim=1)


def channel_style_statistics(
    raw_inputs: torch.Tensor,
    stft_inputs: Optional[torch.Tensor],
    representation: str,
) -> torch.Tensor:
    rep = str(representation).lower()
    if rep in {"raw", "raw_stft_dual"}:
        return channel_style_statistics_from_raw(raw_inputs)
    return channel_style_statistics_generic(raw_inputs)


def linear_hsic_loss(features: torch.Tensor, style: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """A stable linear-HSIC style dependence penalty."""
    if features.size(0) <= 1:
        return features.new_tensor(0.0)
    z = features.float()
    c = style.float()
    z = z - z.mean(dim=0, keepdim=True)
    c = c - c.mean(dim=0, keepdim=True)
    z = z / (z.std(dim=0, keepdim=True, unbiased=False) + eps)
    c = c / (c.std(dim=0, keepdim=True, unbiased=False) + eps)
    cov = torch.matmul(z.t(), c) / float(max(z.size(0) - 1, 1))
    # Normalize by dimensionality so the magnitude is comparable across model sizes.
    return cov.pow(2).mean()



def prediction_kl_consistency_loss(
    logits: torch.Tensor,
    cf_logits: torch.Tensor,
    temperature: float = 1.0,
    symmetric: bool = False,
    detach_teacher: bool = True,
) -> torch.Tensor:
    """KL consistency between original and counterfactual predictions."""
    temp = max(float(temperature), 1e-6)
    log_p_cf = F.log_softmax(cf_logits / temp, dim=1)
    p = F.softmax(logits / temp, dim=1)
    if detach_teacher:
        p = p.detach()
    loss = F.kl_div(log_p_cf, p, reduction="batchmean") * (temp ** 2)

    if symmetric:
        log_p = F.log_softmax(logits / temp, dim=1)
        p_cf = F.softmax(cf_logits / temp, dim=1)
        if detach_teacher:
            p_cf = p_cf.detach()
        reverse = F.kl_div(log_p, p_cf, reduction="batchmean") * (temp ** 2)
        loss = 0.5 * (loss + reverse)
    return loss

def feature_consistency_loss(features_a: torch.Tensor, features_b: torch.Tensor) -> torch.Tensor:
    a = F.normalize(features_a, dim=1)
    b = F.normalize(features_b, dim=1)
    return (1.0 - (a * b).sum(dim=1)).mean()


def _theta_sq_from_static_profiles(
    static_a: torch.Tensor,
    static_b: torch.Tensor,
    normalize: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Dimensionless squared channel-perturbation magnitude per sample.

    If normalize=True, both static profiles are z-scored using batch statistics
    before measuring their mean squared difference. This keeps the denominator
    stable across raw normalization choices and sensor scales.
    """
    a = static_a.float()
    b = static_b.float()
    if normalize:
        stacked = torch.cat([a, b], dim=0)
        mu = stacked.mean(dim=0, keepdim=True)
        sigma = stacked.std(dim=0, keepdim=True, unbiased=False).clamp_min(eps)
        a = (a - mu) / sigma
        b = (b - mu) / sigma
    return (b - a).pow(2).mean(dim=1)


# -------------------------
# CDCL now implements Wi-C2I / CST-CCL
# -------------------------

def compute_cdcl_objective(
    model,
    representation: str,
    raw_inputs: torch.Tensor,
    stft_inputs: Optional[torch.Tensor],
    targets: torch.Tensor,
    envs: torch.Tensor,
    epoch: int,
    cdcl_cfg: Dict[str, Any],
    label_smoothing: float = 0.0,
):
    r"""
    Wi-C2I / CST-CCL objective under the existing method name 'cdcl'.

    Counterfactual construction in raw CSI amplitude space:

        x_i_cf = sigma_t(x_j) * (x_i - mu_t(x_i)) / (sigma_t(x_i) + eps) + mu_t(x_j)

    Main objective:

        L = CE(f(x_i), y_i) + lambda_ccl * KL(stopgrad(p_i) || p_i_cf)

    The old CDCL terms CE(counterfactual), feature consistency and leakage-HSIC
    are intentionally not used by default, so the method is no longer a stack of
    multiple losses. Optional CE on the counterfactual branch can still be enabled
    with lambda_cf_ce > 0 for debugging/ablation, but keep it 0 for the clean method.
    """
    cfg = dict(cdcl_cfg or {})

    logits, features = _forward_model_with_features(
        model=model,
        representation=representation,
        raw_inputs=raw_inputs,
        stft_inputs=stft_inputs,
    )
    cls_loss = cross_entropy_loss(logits, targets, label_smoothing=label_smoothing)

    ccl_base_weight = float(cfg.get("lambda_ccl", cfg.get("lambda", cfg.get("lambda_cons", 0.5))))
    ccl_weight = _ramp_weight(
        ccl_base_weight,
        epoch=epoch,
        anneal_epochs=int(cfg.get("ccl_anneal_epochs", cfg.get("cons_anneal_epochs", 0))),
    )
    cf_ce_weight = _ramp_weight(
        float(cfg.get("lambda_cf_ce", cfg.get("lambda_cf", 0.0))),
        epoch=epoch,
        anneal_epochs=int(cfg.get("cf_ce_anneal_epochs", cfg.get("cf_anneal_epochs", 0))),
    )

    ccl_loss = logits.new_tensor(0.0)
    cf_ce_loss = logits.new_tensor(0.0)
    penalty = logits.new_tensor(0.0)

    if ccl_weight > 0.0 or cf_ce_weight > 0.0:
        cf_raw, cf_stft, _ = make_counterfactual_inputs(
            raw_inputs=raw_inputs,
            stft_inputs=stft_inputs,
            representation=representation,
            envs=envs,
            cfg=cfg,
        )
        cf_logits, _ = _forward_model_with_features(
            model=model,
            representation=representation,
            raw_inputs=cf_raw,
            stft_inputs=cf_stft,
        )

        if ccl_weight > 0.0:
            ccl_loss = prediction_kl_consistency_loss(
                logits=logits,
                cf_logits=cf_logits,
                temperature=float(cfg.get("temperature", cfg.get("ccl_temperature", 1.0))),
                symmetric=bool(cfg.get("symmetric_kl", False)),
                detach_teacher=bool(cfg.get("detach_teacher", True)),
            )
            penalty = penalty + ccl_weight * ccl_loss

        if cf_ce_weight > 0.0:
            cf_ce_loss = cross_entropy_loss(cf_logits, targets, label_smoothing=label_smoothing)
            penalty = penalty + cf_ce_weight * cf_ce_loss

    total_loss = cls_loss + penalty

    aux = {
        "erm_term": float(cls_loss.detach().item()),
        "erm_loss": float(cls_loss.detach().item()),
        "penalty": float(penalty.detach().item()),
        "weight": float(ccl_weight),
        "penalty_type": "cst_ccl",
        # Keep old engine column names for compatibility. Here cf_* records the
        # main CCL/KL term; cons_* and leak_* are zero because the clean method
        # deliberately avoids extra stacked losses.
        "cf_loss": float(ccl_loss.detach().item()),
        "cf_weight": float(ccl_weight),
        "cf_term": float((ccl_weight * ccl_loss).detach().item()),
        "cons_loss": float(cf_ce_loss.detach().item()),
        "cons_weight": float(cf_ce_weight),
        "cons_term": float((cf_ce_weight * cf_ce_loss).detach().item()),
        "leak_loss": 0.0,
        "leak_weight": 0.0,
        "leak_term": 0.0,
    }
    return total_loss, aux, logits


# -------------------------
# CFI: Channel Fisher Invariance
# -------------------------

def channel_fisher_invariance_loss(
    logits: torch.Tensor,
    cf_logits: torch.Tensor,
    theta_sq: torch.Tensor,
    temperature: float = 1.0,
    eta: float = 1e-3,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Normalized prediction sensitivity along a channel-counterfactual direction.

    L_CFI = KL(stopgrad(p(x)) || p(T_theta(x))) / (||theta||^2 + eta)

    For small theta, KL(p_0 || p_theta) approximates one half of the Fisher
    information of the predictive distribution with respect to the channel
    nuisance parameter along direction theta.
    """
    temp = max(float(temperature), 1e-6)
    eta = float(eta)

    p_anchor = F.softmax(logits.detach() / temp, dim=1)
    log_p_cf = F.log_softmax(cf_logits / temp, dim=1)
    kl_per_sample = F.kl_div(log_p_cf, p_anchor, reduction="none").sum(dim=1) * (temp ** 2)

    denom = theta_sq.detach().float().clamp_min(0.0) + eta
    cfi_per_sample = kl_per_sample / denom
    return cfi_per_sample.mean(), kl_per_sample.mean(), theta_sq.detach().mean()


def compute_cfi_objective(
    model,
    representation: str,
    raw_inputs: torch.Tensor,
    stft_inputs: Optional[torch.Tensor],
    targets: torch.Tensor,
    envs: torch.Tensor,
    epoch: int,
    cfi_cfg: Dict[str, Any],
    label_smoothing: float = 0.0,
):
    """
    Channel Fisher Invariance objective.

    L = L_CE + lambda_cfi * L_CFI

    T_theta is implemented by the same static-dynamic channel counterfactual
    transformation as CDCL. Unlike CDCL, the counterfactual branch is not trained
    with a hard label. It is constrained to preserve the original predictive
    distribution per unit static-channel change.
    """
    cfg = dict(cfi_cfg or {})

    logits, _ = _forward_model_with_features(
        model=model,
        representation=representation,
        raw_inputs=raw_inputs,
        stft_inputs=stft_inputs,
    )
    cls_loss = cross_entropy_loss(logits, targets, label_smoothing=label_smoothing)

    cfi_weight = _ramp_weight(
        float(cfg.get("lambda", cfg.get("lambda_cfi", 0.5))),
        epoch=epoch,
        anneal_epochs=int(cfg.get("anneal_epochs", cfg.get("cfi_anneal_epochs", 0))),
    )

    cfi_loss = logits.new_tensor(0.0)
    kl_loss = logits.new_tensor(0.0)
    theta_sq_mean = logits.new_tensor(0.0)
    theta_sq = logits.new_zeros(logits.size(0))

    if cfi_weight > 0.0:
        cf_raw, cf_stft, _ = make_counterfactual_inputs(
            raw_inputs=raw_inputs,
            stft_inputs=stft_inputs,
            representation=representation,
            envs=envs,
            cfg=cfg,
        )
        cf_logits, _ = _forward_model_with_features(
            model=model,
            representation=representation,
            raw_inputs=cf_raw,
            stft_inputs=cf_stft,
        )

        static_orig = static_profile(raw_inputs, stft_inputs, representation)
        static_cf = static_profile(cf_raw, cf_stft, representation)
        theta_sq = _theta_sq_from_static_profiles(
            static_orig,
            static_cf,
            normalize=bool(cfg.get("theta_normalize", True)),
            eps=float(cfg.get("theta_eps", 1e-6)),
        )
        cfi_loss, kl_loss, theta_sq_mean = channel_fisher_invariance_loss(
            logits=logits,
            cf_logits=cf_logits,
            theta_sq=theta_sq,
            temperature=float(cfg.get("temperature", 1.0)),
            eta=float(cfg.get("eta", 1e-3)),
        )

    total_loss = cls_loss + cfi_weight * cfi_loss
    cfi_term = cfi_weight * cfi_loss

    aux = {
        "erm_term": float(cls_loss.detach().item()),
        "erm_loss": float(cls_loss.detach().item()),
        "penalty": float(cfi_loss.detach().item()),
        "weight": float(cfi_weight),
        "penalty_type": "cfi",
        "cfi_loss": float(cfi_loss.detach().item()),
        "cfi_weight": float(cfi_weight),
        "cfi_term": float(cfi_term.detach().item()),
        "cfi_kl_loss": float(kl_loss.detach().item()),
        "cfi_theta_sq_mean": float(theta_sq_mean.detach().item()),
    }
    return total_loss, aux, logits
