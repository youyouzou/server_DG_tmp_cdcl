from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_PREPROCESS_CFG: Dict[str, Any] = {
    "sampling_rate_hz": 500,
    "dc_remove": True,
    "detrend": True,
    "median_filter": {
        "enable": True,
        "kernel_size": 5,
    },
}


def _deep_merge(default_cfg: Dict[str, Any], user_cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(default_cfg)
    for key, value in (user_cfg or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            merged = dict(out[key])
            merged.update(value)
            out[key] = merged
        else:
            out[key] = value
    return out


def resolve_preprocess_cfg(user_cfg: Dict[str, Any]) -> Dict[str, Any]:
    return _deep_merge(DEFAULT_PREPROCESS_CFG, user_cfg or {})


def remove_dc(x: np.ndarray) -> np.ndarray:
    return x - np.mean(x, axis=1, keepdims=True)


def detrend_linear(x: np.ndarray) -> np.ndarray:
    # x: [N, T, F]
    n, t, f = x.shape
    time_axis = np.linspace(-1.0, 1.0, t, dtype=np.float32).reshape(1, t, 1)
    denom = float(np.sum(time_axis ** 2)) + 1e-8

    mean_x = np.mean(x, axis=1, keepdims=True)
    slope = np.sum(time_axis * (x - mean_x), axis=1, keepdims=True) / denom
    trend = mean_x + slope * time_axis
    return x - trend


def median_filter_time(x: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size <= 1:
        return x
    if kernel_size % 2 == 0:
        kernel_size += 1

    # reshape to [N, F, T] for 1D filtering along time
    x_t = torch.from_numpy(x.transpose(0, 2, 1)).float()
    pad = kernel_size // 2
    x_pad = F.pad(x_t, (pad, pad), mode="reflect")
    windows = x_pad.unfold(dimension=2, size=kernel_size, step=1)
    med = torch.median(windows, dim=-1).values
    y = med.permute(0, 2, 1).contiguous().cpu().numpy()
    return y


def apply_preprocess_pipeline(x: np.ndarray, preprocess_cfg: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    cfg = resolve_preprocess_cfg(preprocess_cfg)
    y = x.astype(np.float32, copy=True)

    sampling_rate = float(cfg.get("sampling_rate_hz", 500.0))
    applied = {
        "sampling_rate_hz_in": sampling_rate,
        "sampling_rate_hz_out": sampling_rate,
        "time_len_in": int(x.shape[1]),
        "time_len_out": int(x.shape[1]),
        "dc_remove": bool(cfg.get("dc_remove", False)),
        "detrend": bool(cfg.get("detrend", False)),
        "median_filter": dict(cfg.get("median_filter", {})),
    }

    if bool(cfg.get("dc_remove", False)):
        y = remove_dc(y)

    if bool(cfg.get("detrend", False)):
        y = detrend_linear(y)

    median_cfg = dict(cfg.get("median_filter", {}))
    if bool(median_cfg.get("enable", False)):
        kernel_size = int(median_cfg.get("kernel_size", 5))
        y = median_filter_time(y, kernel_size=kernel_size)

    return y.astype(np.float32), applied
