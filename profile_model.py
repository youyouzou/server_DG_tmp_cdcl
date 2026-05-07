import argparse
import json
import os
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from models import build_model
from preprocess import apply_preprocess_pipeline
from transforms import compute_stft_features


def str2bool(value: str) -> bool:
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {value}")


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def resolve_path(path: str, config_path: str) -> str:
    if os.path.isabs(path):
        return path
    config_dir = os.path.dirname(os.path.abspath(config_path))
    cwd_path = os.path.abspath(path)
    config_path_candidate = os.path.abspath(os.path.join(config_dir, path))
    if os.path.exists(cwd_path):
        return cwd_path
    return config_path_candidate


def stack_raw_with_time_delta(x: np.ndarray) -> np.ndarray:
    delta = np.zeros_like(x, dtype=np.float32)
    delta[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
    return np.stack([x.astype(np.float32), delta], axis=1)


def build_raw_model_input(x: np.ndarray, raw_input_mode: str) -> np.ndarray:
    mode = str(raw_input_mode).lower()
    if mode == "raw":
        return x.astype(np.float32)[:, None, :, :]
    if mode == "raw_delta":
        return stack_raw_with_time_delta(x)
    raise ValueError("raw_input_mode must be one of ['raw', 'raw_delta']")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return int(total), int(trainable)


def module_parameter_counts(model: nn.Module) -> Dict[str, int]:
    names = ["raw_encoder", "stft_encoder", "fusion", "encoder", "fc1", "fc2"]
    counts: Dict[str, int] = {}
    for name in names:
        module = getattr(model, name, None)
        if module is not None:
            counts[name] = int(sum(param.numel() for param in module.parameters()))
    if len(counts) == 0:
        for name, module in model.named_children():
            counts[name] = int(sum(param.numel() for param in module.parameters()))
    return counts


def infer_shapes_from_real_data(
    cfg: Dict[str, Any],
    config_path: str,
    batch_size: int,
) -> Tuple[str, Tuple[int, ...], Tuple[int, ...], int, int]:
    dataset_cfg = cfg["dataset"]
    x_path = resolve_path(dataset_cfg["x_path"], config_path)
    if not os.path.exists(x_path):
        raise FileNotFoundError(f"x_path not found: {x_path}")

    sample_count = max(1, int(batch_size))
    x = np.load(x_path, mmap_mode="r")
    x_small = np.asarray(x[:sample_count], dtype=np.float32)
    if len(x_small) < sample_count:
        repeats = int(np.ceil(sample_count / max(len(x_small), 1)))
        x_small = np.tile(x_small, (repeats, 1, 1))[:sample_count]

    x_pre, pre_info = apply_preprocess_pipeline(x_small, cfg.get("preprocess", {}))
    rep = str(cfg.get("input_representation", "raw")).lower()
    raw_input_mode = str(cfg.get("model_params", {}).get("raw_input_mode", "raw_delta")).lower()

    if rep == "raw":
        raw_shape = (batch_size, 1, int(x_pre.shape[1]), int(x_pre.shape[2]))
        return rep, raw_shape, tuple(), 1, 0

    x_stft, _ = compute_stft_features(
        x=x_pre,
        stft_cfg=cfg.get("stft", {}),
        sampling_rate_hz=pre_info["sampling_rate_hz_out"],
    )
    stft_shape = tuple(int(v) for v in x_stft.shape)
    stft_shape = (batch_size,) + stft_shape[1:]

    if rep == "stft":
        return rep, tuple(), stft_shape, 1, int(stft_shape[1])

    if rep == "raw_stft_dual":
        x_raw_model = build_raw_model_input(x_pre, raw_input_mode=raw_input_mode)
        raw_shape = tuple(int(v) for v in x_raw_model.shape)
        raw_shape = (batch_size,) + raw_shape[1:]
        return rep, raw_shape, stft_shape, int(raw_shape[1]), int(stft_shape[1])

    raise ValueError("input_representation must be one of ['raw', 'stft', 'raw_stft_dual']")


def infer_shapes_from_config(
    cfg: Dict[str, Any],
    batch_size: int,
) -> Tuple[str, Tuple[int, ...], Tuple[int, ...], int, int]:
    dataset_cfg = cfg["dataset"]
    win_len = int(dataset_cfg.get("win_len", 2000))
    feature_size = int(dataset_cfg.get("feature_size", 30))
    rep = str(cfg.get("input_representation", "raw")).lower()
    raw_input_mode = str(cfg.get("model_params", {}).get("raw_input_mode", "raw_delta")).lower()
    x = np.zeros((batch_size, win_len, feature_size), dtype=np.float32)
    x_pre, pre_info = apply_preprocess_pipeline(x, cfg.get("preprocess", {}))

    if rep == "raw":
        raw_shape = (batch_size, 1, int(x_pre.shape[1]), int(x_pre.shape[2]))
        return rep, raw_shape, tuple(), 1, 0

    x_stft, _ = compute_stft_features(
        x=x_pre,
        stft_cfg=cfg.get("stft", {}),
        sampling_rate_hz=pre_info["sampling_rate_hz_out"],
    )
    stft_shape = tuple(int(v) for v in x_stft.shape)

    if rep == "stft":
        return rep, tuple(), stft_shape, 1, int(stft_shape[1])

    if rep == "raw_stft_dual":
        raw_channels = 1 if raw_input_mode == "raw" else 2
        if raw_input_mode not in {"raw", "raw_delta"}:
            raise ValueError("raw_input_mode must be one of ['raw', 'raw_delta']")
        raw_shape = (batch_size, raw_channels, int(x_pre.shape[1]), int(x_pre.shape[2]))
        return rep, raw_shape, stft_shape, raw_channels, int(stft_shape[1])

    raise ValueError("input_representation must be one of ['raw', 'stft', 'raw_stft_dual']")


def make_inputs(
    representation: str,
    raw_shape: Tuple[int, ...],
    stft_shape: Tuple[int, ...],
    device: torch.device,
):
    if representation == "raw":
        return torch.randn(*raw_shape, device=device)
    if representation == "stft":
        return torch.randn(*stft_shape, device=device)
    return (
        torch.randn(*raw_shape, device=device),
        torch.randn(*stft_shape, device=device),
    )


def benchmark_model(
    model: nn.Module,
    inputs,
    device: torch.device,
    warmup: int,
    iters: int,
) -> float:
    model.eval()
    warmup = max(0, int(warmup))
    iters = max(1, int(iters))
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(inputs)

        if device.type == "cuda":
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                _ = model(inputs)
            end.record()
            torch.cuda.synchronize()
            return float(start.elapsed_time(end) / iters)

        start_time = time.perf_counter()
        for _ in range(iters):
            _ = model(inputs)
        elapsed = time.perf_counter() - start_time
        return float(elapsed * 1000.0 / iters)


def resolve_device(device_arg: str) -> torch.device:
    device_arg = str(device_arg).lower()
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda but CUDA is not available.")
    if device_arg not in {"cpu", "cuda"}:
        raise ValueError("--device must be one of: auto, cpu, cuda")
    return torch.device(device_arg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile model parameters and inference speed.")
    parser.add_argument("--config", type=str, required=True, help="Path to config json.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch_size", type=int, default=None, help="Benchmark batch size.")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup forward iterations.")
    parser.add_argument("--iters", type=int, default=100, help="Measured forward iterations.")
    parser.add_argument(
        "--use_real_shape",
        type=str2bool,
        default=True,
        help="Infer input shape from real data when possible.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    batch_size = int(args.batch_size or cfg.get("train", {}).get("batch_size", 1))
    device = resolve_device(args.device)

    if args.use_real_shape:
        try:
            representation, raw_shape, stft_shape, raw_in_channels, stft_in_channels = infer_shapes_from_real_data(
                cfg=cfg,
                config_path=args.config,
                batch_size=batch_size,
            )
            shape_source = "real_data"
        except Exception as exc:
            print(f"[WARN] Failed to infer real-data shape: {exc}")
            representation, raw_shape, stft_shape, raw_in_channels, stft_in_channels = infer_shapes_from_config(
                cfg=cfg,
                batch_size=batch_size,
            )
            shape_source = "config_fallback"
    else:
        representation, raw_shape, stft_shape, raw_in_channels, stft_in_channels = infer_shapes_from_config(
            cfg=cfg,
            batch_size=batch_size,
        )
        shape_source = "config"

    model = build_model(
        model_name=cfg.get("model", "msse_cnn"),
        num_classes=int(cfg["dataset"]["num_classes"]),
        representation=representation,
        model_params=cfg.get("model_params", {}),
        raw_in_channels=raw_in_channels,
        stft_in_channels=stft_in_channels,
    ).to(device)

    inputs = make_inputs(
        representation=representation,
        raw_shape=raw_shape,
        stft_shape=stft_shape,
        device=device,
    )

    total_params, trainable_params = count_parameters(model)
    param_mb = total_params * 4.0 / (1024.0 ** 2)
    avg_ms = benchmark_model(
        model=model,
        inputs=inputs,
        device=device,
        warmup=args.warmup,
        iters=args.iters,
    )
    ms_per_sample = avg_ms / float(batch_size)
    samples_per_sec = 1000.0 * float(batch_size) / avg_ms if avg_ms > 0 else 0.0

    print("===== Model Profile =====")
    print(f"config: {os.path.abspath(args.config)}")
    print(f"model: {cfg.get('model', 'msse_cnn')}")
    print(f"representation: {representation}")
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"cuda_name: {torch.cuda.get_device_name(device)}")
    print(f"shape_source: {shape_source}")
    print(f"batch_size: {batch_size}")
    print(f"raw_shape: {raw_shape if raw_shape else 'N/A'}")
    print(f"stft_shape: {stft_shape if stft_shape else 'N/A'}")
    print(f"raw_in_channels: {raw_in_channels}")
    print(f"stft_in_channels: {stft_in_channels}")
    print(f"total_params: {total_params:,}")
    print(f"trainable_params: {trainable_params:,}")
    print(f"param_size_fp32_mb: {param_mb:.3f}")
    print("module_params:")
    for name, count in module_parameter_counts(model).items():
        print(f"  {name}: {count:,}")
    print(f"warmup_iters: {int(args.warmup)}")
    print(f"benchmark_iters: {int(args.iters)}")
    print(f"avg_inference_ms_per_batch: {avg_ms:.4f}")
    print(f"avg_inference_ms_per_sample: {ms_per_sample:.4f}")
    print(f"throughput_samples_per_sec: {samples_per_sec:.2f}")


if __name__ == "__main__":
    main()
