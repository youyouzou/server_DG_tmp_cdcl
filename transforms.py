from typing import Any, Dict, Tuple

import numpy as np
import torch


DEFAULT_STFT_CFG: Dict[str, Any] = {
    "enable": True,
    "n_fft": 256,
    "win_length": 256,
    "hop_length": 64,
    "window": "hann",
    "power": 2.0,
    "log_compress": True,
    "freq_max_hz": 40.0,
}


def _deep_merge(default_cfg: Dict[str, Any], user_cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(default_cfg)
    out.update(user_cfg or {})
    return out


def resolve_stft_cfg(user_cfg: Dict[str, Any]) -> Dict[str, Any]:
    return _deep_merge(DEFAULT_STFT_CFG, user_cfg or {})


def _build_window(name: str, win_length: int) -> torch.Tensor:
    name = str(name).lower()
    if name == "hann":
        return torch.hann_window(win_length)
    if name == "hamming":
        return torch.hamming_window(win_length)
    raise ValueError("stft.window must be one of ['hann', 'hamming']")


def _channel_stats(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # x: [N, C, H, W]
    mean = x.mean(axis=(0, 2, 3), keepdims=True)
    std = x.std(axis=(0, 2, 3), keepdims=True)
    std = np.clip(std, 1e-6, None)
    return mean, std


def normalize_stft_with_train_stats(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, std = _channel_stats(x_train)
    return (x_train - mean) / std, (x_val - mean) / std, (x_test - mean) / std


def temporal_median_residual(x: np.ndarray) -> np.ndarray:
    median = np.median(x, axis=1, keepdims=True)
    return np.ascontiguousarray((x - median).astype(np.float32, copy=False))


def compute_stft_features(
    x: np.ndarray,
    stft_cfg: Dict[str, Any],
    sampling_rate_hz: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    # x shape: [N, T, F]
    cfg = resolve_stft_cfg(stft_cfg)
    if not bool(cfg.get("enable", True)):
        raise ValueError("STFT requested but stft.enable is false.")

    n_fft = int(cfg.get("n_fft", 256))
    win_length = int(cfg.get("win_length", 256))
    hop_length = int(cfg.get("hop_length", 64))
    power = float(cfg.get("power", 2.0))
    log_compress = bool(cfg.get("log_compress", True))
    freq_max_hz = float(cfg.get("freq_max_hz", float(sampling_rate_hz) / 2.0))

    if x.ndim != 3:
        raise ValueError(f"Expected x with shape [N, T, F], got {x.shape}")

    n, t, f = x.shape
    if win_length > t:
        win_length = t
    n_fft = max(n_fft, win_length)

    window = _build_window(str(cfg.get("window", "hann")), win_length)

    x = temporal_median_residual(x)
    x_tensor = torch.from_numpy(x).float()  # [N, T, F]
    x_tensor = x_tensor.permute(0, 2, 1).contiguous().view(n * f, t)  # [N*F, T]

    stft = torch.stft(
        x_tensor,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    # [N*F, Freq, Time]
    spec = stft.abs()
    if power != 1.0:
        spec = spec.pow(power)
    if log_compress:
        spec = torch.log1p(spec)

    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(sampling_rate_hz))
    freq_mask = freqs <= float(freq_max_hz)
    if torch.any(freq_mask):
        spec = spec[:, freq_mask, :]
        kept_freqs = freqs[freq_mask]
    else:
        kept_freqs = freqs

    n_freq = int(spec.shape[1])
    n_time = int(spec.shape[2])

    spec = spec.view(n, f, n_freq, n_time)
    spec = spec.permute(0, 1, 3, 2).contiguous()  # [N, F, TimeBins, FreqBins]

    out = spec.cpu().numpy().astype(np.float32)
    info = {
        "stft_input_transform": "temporal_median_residual",
        "stft_in_time_len": int(t),
        "stft_time_bins": int(n_time),
        "stft_freq_bins": int(n_freq),
        "stft_channels": int(f),
        "stft_freq_max_hz": float(kept_freqs[-1].item()) if len(kept_freqs) > 0 else 0.0,
    }
    return out, info
