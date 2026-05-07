import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from preprocess import apply_preprocess_pipeline
from transforms import compute_stft_features, normalize_stft_with_train_stats


class RawDataset(Dataset):
    def __init__(
        self,
        x_raw: np.ndarray,
        y: np.ndarray,
        env: np.ndarray,
        is_train: bool = False,
        augment_cfg: Optional[Dict[str, Any]] = None,
    ):
        self.x = x_raw.astype(np.float32)
        self.y = y.astype(np.int64)
        self.env = env.astype(np.int64)
        self.is_train = bool(is_train)

        aug = dict(augment_cfg or {})
        self.augment_enable = bool(aug.get("enable", False)) and self.is_train

        amp_range = aug.get("amp_scale_range", [1.0, 1.0])
        if not isinstance(amp_range, (list, tuple)) or len(amp_range) != 2:
            amp_range = [1.0, 1.0]
        self.amp_scale_min = float(min(amp_range[0], amp_range[1]))
        self.amp_scale_max = float(max(amp_range[0], amp_range[1]))

        self.gaussian_noise_std = float(aug.get("gaussian_noise_std", 0.0))
        self.time_shift_max = int(aug.get("time_shift_max", 0))
        self.feature_dropout_p = float(aug.get("feature_dropout_p", 0.0))

    def __len__(self) -> int:
        return len(self.x)

    def _time_shift_zero_pad(self, sample: np.ndarray, shift: int) -> np.ndarray:
        if shift == 0:
            return sample
        out = np.zeros_like(sample)
        if shift > 0:
            out[shift:, :] = sample[:-shift, :]
        else:
            out[:shift, :] = sample[-shift:, :]
        return out

    def _augment(self, sample: np.ndarray) -> np.ndarray:
        if not self.augment_enable:
            return sample
        out = sample.copy()

        if self.amp_scale_max > self.amp_scale_min:
            scale = np.random.uniform(self.amp_scale_min, self.amp_scale_max)
            out = out * np.float32(scale)
        elif self.amp_scale_min != 1.0:
            out = out * np.float32(self.amp_scale_min)

        if self.gaussian_noise_std > 0:
            noise = np.random.normal(0.0, self.gaussian_noise_std, out.shape).astype(np.float32)
            out = out + noise

        if self.time_shift_max > 0:
            shift = int(np.random.randint(-self.time_shift_max, self.time_shift_max + 1))
            out = self._time_shift_zero_pad(out, shift)

        if self.feature_dropout_p > 0:
            drop_mask = (np.random.rand(out.shape[1]) < self.feature_dropout_p)
            if np.any(drop_mask):
                out[:, drop_mask] = 0.0

        return out

    def __getitem__(self, idx: int):
        sample = self._augment(self.x[idx])
        sample = np.expand_dims(sample, axis=0)  # [1, T, F]
        return (
            torch.from_numpy(sample),
            torch.tensor(self.y[idx], dtype=torch.long),
            torch.tensor(self.env[idx], dtype=torch.long),
        )


class STFTDataset(Dataset):
    def __init__(self, x_stft: np.ndarray, y: np.ndarray, env: np.ndarray):
        self.x = x_stft.astype(np.float32)
        self.y = y.astype(np.int64)
        self.env = env.astype(np.int64)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.x[idx]),
            torch.tensor(self.y[idx], dtype=torch.long),
            torch.tensor(self.env[idx], dtype=torch.long),
        )


class RawStftDualDataset(Dataset):
    def __init__(
        self,
        x_raw: np.ndarray,
        x_stft: np.ndarray,
        y: np.ndarray,
        env: np.ndarray,
        is_train: bool = False,
        augment_cfg: Optional[Dict[str, Any]] = None,
    ):
        self.x_raw = x_raw.astype(np.float32)
        self.x_stft = x_stft.astype(np.float32)
        self.y = y.astype(np.int64)
        self.env = env.astype(np.int64)
        self.is_train = bool(is_train)

        aug = dict(augment_cfg or {})
        self.augment_enable = bool(aug.get("enable", False)) and self.is_train

        amp_range = aug.get("amp_scale_range", [1.0, 1.0])
        if not isinstance(amp_range, (list, tuple)) or len(amp_range) != 2:
            amp_range = [1.0, 1.0]
        self.amp_scale_min = float(min(amp_range[0], amp_range[1]))
        self.amp_scale_max = float(max(amp_range[0], amp_range[1]))

        self.gaussian_noise_std = float(aug.get("gaussian_noise_std", 0.0))
        self.time_shift_max = int(aug.get("time_shift_max", 0))
        self.feature_dropout_p = float(aug.get("feature_dropout_p", 0.0))

    def __len__(self) -> int:
        return len(self.x_raw)

    def _time_shift_zero_pad_3d(self, sample: np.ndarray, shift: int, time_axis: int = 1) -> np.ndarray:
        if shift == 0:
            return sample

        out = np.zeros_like(sample)
        src = [slice(None)] * sample.ndim
        dst = [slice(None)] * sample.ndim
        if shift > 0:
            src[time_axis] = slice(0, -shift)
            dst[time_axis] = slice(shift, None)
        else:
            src[time_axis] = slice(-shift, None)
            dst[time_axis] = slice(0, shift)
        out[tuple(dst)] = sample[tuple(src)]
        return out

    def _augment_pair(self, raw_sample: np.ndarray, stft_sample: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self.augment_enable:
            return raw_sample, stft_sample

        raw_out = raw_sample.copy()
        stft_out = stft_sample.copy()

        if self.amp_scale_max > self.amp_scale_min:
            scale = np.float32(np.random.uniform(self.amp_scale_min, self.amp_scale_max))
            raw_out = raw_out * scale
            stft_out = stft_out * scale
        elif self.amp_scale_min != 1.0:
            scale = np.float32(self.amp_scale_min)
            raw_out = raw_out * scale
            stft_out = stft_out * scale

        if self.gaussian_noise_std > 0:
            raw_noise = np.random.normal(0.0, self.gaussian_noise_std, raw_out.shape).astype(np.float32)
            stft_noise = np.random.normal(0.0, self.gaussian_noise_std, stft_out.shape).astype(np.float32)
            raw_out = raw_out + raw_noise
            stft_out = stft_out + stft_noise

        if self.time_shift_max > 0:
            raw_shift = int(np.random.randint(-self.time_shift_max, self.time_shift_max + 1))
            raw_out = self._time_shift_zero_pad_3d(raw_out, raw_shift, time_axis=1)

            raw_time_len = max(int(raw_out.shape[1]), 1)
            stft_time_len = max(int(stft_out.shape[1]), 1)
            stft_shift = int(round(raw_shift * stft_time_len / raw_time_len))
            stft_shift = int(max(min(stft_shift, stft_time_len - 1), -(stft_time_len - 1)))
            stft_out = self._time_shift_zero_pad_3d(stft_out, stft_shift, time_axis=1)

        if self.feature_dropout_p > 0:
            raw_feature_dim = int(raw_out.shape[2])
            stft_channel_dim = int(stft_out.shape[0])
            shared_dim = max(raw_feature_dim, stft_channel_dim)
            drop_mask = np.random.rand(shared_dim) < self.feature_dropout_p
            if np.any(drop_mask):
                raw_out[:, :, drop_mask[:raw_feature_dim]] = 0.0
                stft_out[drop_mask[:stft_channel_dim], :, :] = 0.0

        return raw_out, stft_out

    def __getitem__(self, idx: int):
        raw_sample = self.x_raw[idx]  # [C_raw, T, F]
        stft_sample = self.x_stft[idx]  # [C, T_bins, F_bins]
        raw_sample, stft_sample = self._augment_pair(raw_sample, stft_sample)
        return (
            torch.from_numpy(raw_sample),
            torch.from_numpy(stft_sample),
            torch.tensor(self.y[idx], dtype=torch.long),
            torch.tensor(self.env[idx], dtype=torch.long),
        )


def _build_signed_time_delta_channel(x: np.ndarray) -> np.ndarray:
    if x.ndim != 3:
        raise ValueError(f"Expected x with shape [N, T, F], got {x.shape}")
    delta = np.zeros_like(x, dtype=np.float32)
    delta[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
    return delta


def _stack_raw_with_time_delta(x: np.ndarray) -> np.ndarray:
    delta = _build_signed_time_delta_channel(x)
    return np.stack([x.astype(np.float32), delta], axis=1).astype(np.float32)


def build_raw_model_input(x: np.ndarray, raw_input_mode: str = "raw_delta") -> np.ndarray:
    mode = str(raw_input_mode).lower()
    if mode == "raw":
        return x.astype(np.float32)[:, None, :, :]
    if mode == "raw_delta":
        return _stack_raw_with_time_delta(x)
    raise ValueError("raw_input_mode must be one of ['raw', 'raw_delta']")


def load_numpy_data(x_path: str, y_path: str, env_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.load(x_path)
    y = np.load(y_path)
    env = np.load(env_path)

    if len(x) != len(y) or len(x) != len(env):
        raise ValueError(
            f"Length mismatch: len(x)={len(x)} len(y)={len(y)} len(env)={len(env)}"
        )
    if x.ndim != 3:
        raise ValueError(f"x must be [N, T, F], got shape {x.shape}")
    return x, y, env


def load_optional_id_data(path: Optional[str], expected_len: int, name: str) -> Optional[np.ndarray]:
    if path is None:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} file not found: {path}")
    arr = np.load(path)
    if len(arr) != expected_len:
        raise ValueError(f"{name} length mismatch: {len(arr)} vs {expected_len}")
    return arr


def compute_feature_mean_std(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=(0, 1), keepdims=True)
    std = x.std(axis=(0, 1), keepdims=True)
    std = np.clip(std, a_min=1e-6, a_max=None)
    return mean, std


def normalize_with_train_stats(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


def _random_split_indices(indices: np.ndarray, val_ratio: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    indices = indices.copy()
    rng.shuffle(indices)

    if len(indices) < 2:
        return indices, np.asarray([], dtype=np.int64)

    val_size = int(len(indices) * val_ratio)
    val_size = max(1, val_size)
    val_size = min(val_size, len(indices) - 1)

    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    return train_idx, val_idx


def _grouped_split_indices(
    indices: np.ndarray,
    group_ids: np.ndarray,
    val_ratio: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    unique_groups = np.unique(group_ids)
    if len(unique_groups) < 2:
        return _random_split_indices(indices, val_ratio, rng)

    shuffled_groups = unique_groups.copy()
    rng.shuffle(shuffled_groups)

    val_group_size = int(len(shuffled_groups) * val_ratio)
    val_group_size = max(1, val_group_size)
    val_group_size = min(val_group_size, len(shuffled_groups) - 1)

    val_groups = set(shuffled_groups[:val_group_size].tolist())
    val_mask = np.asarray([gid in val_groups for gid in group_ids], dtype=bool)

    val_idx = indices[val_mask]
    train_idx = indices[~val_mask]

    if len(train_idx) == 0 or len(val_idx) == 0:
        return _random_split_indices(indices, val_ratio, rng)

    return train_idx, val_idx


def _encode_group_ids(
    subject: Optional[np.ndarray],
    sample_id: Optional[np.ndarray],
    group_key: str,
) -> np.ndarray:
    key = group_key.lower()

    if key == "subject+sample_id":
        if subject is None or sample_id is None:
            raise ValueError("group_key='subject+sample_id' requires subject and sample_id")
        subject_tokens = np.asarray(subject).astype(str)
        sample_tokens = np.asarray(sample_id).astype(str)
        group_tokens = np.char.add(np.char.add(subject_tokens, "::"), sample_tokens)
    elif key == "subject":
        if subject is None:
            raise ValueError("group_key='subject' requires subject")
        group_tokens = np.asarray(subject).astype(str)
    elif key == "sample_id":
        if sample_id is None:
            raise ValueError("group_key='sample_id' requires sample_id")
        group_tokens = np.asarray(sample_id).astype(str)
    else:
        raise ValueError(
            f"Unsupported group_key={group_key}. Use subject+sample_id / subject / sample_id"
        )

    _, group_ids = np.unique(group_tokens, return_inverse=True)
    return group_ids.astype(np.int64)


def split_by_env_loeo(
    x: np.ndarray,
    y: np.ndarray,
    env: np.ndarray,
    train_envs: list,
    test_env: int,
    val_ratio: float = 0.2,
    seed: int = 42,
    split_mode: str = "random",
    group_key: str = "subject+sample_id",
    subject: Optional[np.ndarray] = None,
    sample_id: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    split_mode = str(split_mode).lower()
    if split_mode not in {"random", "grouped"}:
        raise ValueError("split_mode must be random or grouped")

    if subject is not None and len(subject) != len(x):
        raise ValueError("subject length mismatch")
    if sample_id is not None and len(sample_id) != len(x):
        raise ValueError("sample_id length mismatch")

    group_ids = None
    if split_mode == "grouped":
        group_ids = _encode_group_ids(subject=subject, sample_id=sample_id, group_key=group_key)

    test_mask = env == test_env
    x_test = x[test_mask]
    y_test = y[test_mask]
    env_test = env[test_mask]
    group_test = group_ids[test_mask] if group_ids is not None else None

    trainval_mask = np.isin(env, train_envs)
    x_trainval = x[trainval_mask]
    y_trainval = y[trainval_mask]
    env_trainval = env[trainval_mask]
    group_trainval = group_ids[trainval_mask] if group_ids is not None else None

    x_train_list = []
    y_train_list = []
    env_train_list = []
    group_train_list = []

    x_val_list = []
    y_val_list = []
    env_val_list = []
    group_val_list = []

    grouped_train_mask = None
    grouped_val_mask = None
    if split_mode == "grouped":
        global_indices = np.arange(len(x_trainval))
        grouped_train_indices, grouped_val_indices = _grouped_split_indices(
            indices=global_indices,
            group_ids=group_trainval,
            val_ratio=val_ratio,
            rng=rng,
        )
        grouped_train_mask = np.zeros(len(x_trainval), dtype=bool)
        grouped_val_mask = np.zeros(len(x_trainval), dtype=bool)
        grouped_train_mask[grouped_train_indices] = True
        grouped_val_mask[grouped_val_indices] = True

    for e in train_envs:
        env_mask = env_trainval == e
        if split_mode == "grouped":
            train_mask = env_mask & grouped_train_mask
            val_mask = env_mask & grouped_val_mask
        else:
            x_e = x_trainval[env_mask]
            indices = np.arange(len(x_e))
            train_idx, val_idx = _random_split_indices(indices, val_ratio, rng)
            train_mask = np.zeros(len(x_trainval), dtype=bool)
            val_mask = np.zeros(len(x_trainval), dtype=bool)
            env_global_indices = np.where(env_mask)[0]
            train_mask[env_global_indices[train_idx]] = True
            val_mask[env_global_indices[val_idx]] = True

        if train_mask.sum() == 0 or val_mask.sum() == 0:
            raise ValueError(
                f"Empty train/val split for env={e}. Adjust val_ratio or split_mode."
            )

        x_train_list.append(x_trainval[train_mask])
        y_train_list.append(y_trainval[train_mask])
        env_train_list.append(env_trainval[train_mask])
        if group_trainval is not None:
            group_train_list.append(group_trainval[train_mask])

        x_val_list.append(x_trainval[val_mask])
        y_val_list.append(y_trainval[val_mask])
        env_val_list.append(env_trainval[val_mask])
        if group_trainval is not None:
            group_val_list.append(group_trainval[val_mask])

    x_train = np.concatenate(x_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    env_train = np.concatenate(env_train_list, axis=0)

    x_val = np.concatenate(x_val_list, axis=0)
    y_val = np.concatenate(y_val_list, axis=0)
    env_val = np.concatenate(env_val_list, axis=0)

    group_train = np.concatenate(group_train_list, axis=0) if len(group_train_list) > 0 else None
    group_val = np.concatenate(group_val_list, axis=0) if len(group_val_list) > 0 else None

    diagnostics: Dict[str, Any] = {
        "split_mode": split_mode,
        "group_key": group_key,
        "val_ratio": float(val_ratio),
        "train_val_group_overlap_count": None,
        "train_test_group_overlap_count": None,
    }

    if group_train is not None and group_val is not None and group_test is not None:
        train_groups = set(group_train.tolist())
        val_groups = set(group_val.tolist())
        test_groups = set(group_test.tolist())
        diagnostics["train_val_group_overlap_count"] = int(len(train_groups & val_groups))
        diagnostics["train_test_group_overlap_count"] = int(len(train_groups & test_groups))
        diagnostics["num_unique_train_groups"] = int(len(train_groups))
        diagnostics["num_unique_val_groups"] = int(len(val_groups))
        diagnostics["num_unique_test_groups"] = int(len(test_groups))

    return {
        "x_train": x_train,
        "y_train": y_train,
        "env_train": env_train,
        "x_val": x_val,
        "y_val": y_val,
        "env_val": env_val,
        "x_test": x_test,
        "y_test": y_test,
        "env_test": env_test,
        "group_id_train": group_train,
        "group_id_val": group_val,
        "group_id_test": group_test,
        "diagnostics": diagnostics,
    }


def _resolve_input_representation(representation: str) -> str:
    rep = str(representation).lower()
    if rep not in {"raw", "stft", "raw_stft_dual"}:
        raise ValueError("input_representation must be one of ['raw', 'stft', 'raw_stft_dual']")
    return rep


def build_dataloaders(
    x_train: np.ndarray,
    y_train: np.ndarray,
    env_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    env_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    env_test: np.ndarray,
    batch_size: int = 16,
    num_workers: int = 0,
    normalize: bool = True,
    pin_memory: bool = False,
    augment_cfg: Optional[Dict[str, Any]] = None,
    preprocess_cfg: Optional[Dict[str, Any]] = None,
    stft_cfg: Optional[Dict[str, Any]] = None,
    input_representation: str = "raw",
    raw_input_mode: str = "raw_delta",
    env_balanced_batch: bool = False,
    env_balance_drop_last: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    rep = _resolve_input_representation(input_representation)
    raw_input_mode = str(raw_input_mode).lower()

    x_train_p, preproc_train_info = apply_preprocess_pipeline(x_train, preprocess_cfg or {})
    x_val_p, preproc_val_info = apply_preprocess_pipeline(x_val, preprocess_cfg or {})
    x_test_p, preproc_test_info = apply_preprocess_pipeline(x_test, preprocess_cfg or {})

    if normalize:
        mean, std = compute_feature_mean_std(x_train_p)
        x_train_p = normalize_with_train_stats(x_train_p, mean, std)
        x_val_p = normalize_with_train_stats(x_val_p, mean, std)
        x_test_p = normalize_with_train_stats(x_test_p, mean, std)

    data_info: Dict[str, Any] = {
        "representation": rep,
        "raw_train_shape": list(x_train_p.shape),
        "raw_val_shape": list(x_val_p.shape),
        "raw_test_shape": list(x_test_p.shape),
        "preprocess_train": preproc_train_info,
        "preprocess_val": preproc_val_info,
        "preprocess_test": preproc_test_info,
        "raw_in_channels": 1,
        "stft_in_channels": 0,
        "train_sampler_type": "shuffle",
        "train_env_counts": {},
        "augment_dual_enabled": False,
    }

    if rep == "raw":
        train_dataset = RawDataset(x_train_p, y_train, env_train, is_train=True, augment_cfg=augment_cfg)
        val_dataset = RawDataset(x_val_p, y_val, env_val, is_train=False, augment_cfg=None)
        test_dataset = RawDataset(x_test_p, y_test, env_test, is_train=False, augment_cfg=None)

    elif rep == "stft":
        x_train_stft, stft_info_train = compute_stft_features(
            x_train_p,
            stft_cfg or {},
            sampling_rate_hz=preproc_train_info["sampling_rate_hz_out"],
        )
        x_val_stft, stft_info_val = compute_stft_features(
            x_val_p,
            stft_cfg or {},
            sampling_rate_hz=preproc_val_info["sampling_rate_hz_out"],
        )
        x_test_stft, stft_info_test = compute_stft_features(
            x_test_p,
            stft_cfg or {},
            sampling_rate_hz=preproc_test_info["sampling_rate_hz_out"],
        )

        if normalize:
            x_train_stft, x_val_stft, x_test_stft = normalize_stft_with_train_stats(
                x_train_stft,
                x_val_stft,
                x_test_stft,
            )

        train_dataset = STFTDataset(x_train_stft, y_train, env_train)
        val_dataset = STFTDataset(x_val_stft, y_val, env_val)
        test_dataset = STFTDataset(x_test_stft, y_test, env_test)

        data_info.update(
            {
                "stft_train_shape": list(x_train_stft.shape),
                "stft_val_shape": list(x_val_stft.shape),
                "stft_test_shape": list(x_test_stft.shape),
                "stft_info_train": stft_info_train,
                "stft_info_val": stft_info_val,
                "stft_info_test": stft_info_test,
                "stft_in_channels": int(x_train_stft.shape[1]),
            }
        )

    else:
        x_train_raw_model = build_raw_model_input(x_train_p, raw_input_mode=raw_input_mode)
        x_val_raw_model = build_raw_model_input(x_val_p, raw_input_mode=raw_input_mode)
        x_test_raw_model = build_raw_model_input(x_test_p, raw_input_mode=raw_input_mode)

        x_train_stft, stft_info_train = compute_stft_features(
            x_train_p,
            stft_cfg or {},
            sampling_rate_hz=preproc_train_info["sampling_rate_hz_out"],
        )
        x_val_stft, stft_info_val = compute_stft_features(
            x_val_p,
            stft_cfg or {},
            sampling_rate_hz=preproc_val_info["sampling_rate_hz_out"],
        )
        x_test_stft, stft_info_test = compute_stft_features(
            x_test_p,
            stft_cfg or {},
            sampling_rate_hz=preproc_test_info["sampling_rate_hz_out"],
        )

        if normalize:
            x_train_stft, x_val_stft, x_test_stft = normalize_stft_with_train_stats(
                x_train_stft,
                x_val_stft,
                x_test_stft,
            )

        train_dataset = RawStftDualDataset(
            x_train_raw_model,
            x_train_stft,
            y_train,
            env_train,
            is_train=True,
            augment_cfg=augment_cfg,
        )
        val_dataset = RawStftDualDataset(
            x_val_raw_model,
            x_val_stft,
            y_val,
            env_val,
            is_train=False,
            augment_cfg=None,
        )
        test_dataset = RawStftDualDataset(
            x_test_raw_model,
            x_test_stft,
            y_test,
            env_test,
            is_train=False,
            augment_cfg=None,
        )

        data_info.update(
            {
                "raw_input_mode": raw_input_mode,
                "raw_in_channels": int(x_train_raw_model.shape[1]),
                "raw_model_input_train_shape": list(x_train_raw_model.shape),
                "raw_model_input_val_shape": list(x_val_raw_model.shape),
                "raw_model_input_test_shape": list(x_test_raw_model.shape),
                "stft_train_shape": list(x_train_stft.shape),
                "stft_val_shape": list(x_val_stft.shape),
                "stft_test_shape": list(x_test_stft.shape),
                "stft_info_train": stft_info_train,
                "stft_info_val": stft_info_val,
                "stft_info_test": stft_info_test,
                "stft_in_channels": int(x_train_stft.shape[1]),
                "augment_dual_enabled": bool((augment_cfg or {}).get("enable", False)),
            }
        )

    unique_envs, env_counts = np.unique(env_train.astype(np.int64), return_counts=True)
    env_count_map = {int(env_id): int(count) for env_id, count in zip(unique_envs, env_counts)}
    data_info["train_env_counts"] = {str(k): int(v) for k, v in env_count_map.items()}

    train_sampler = None
    if env_balanced_batch:
        sample_weights = np.asarray(
            [1.0 / max(env_count_map[int(env_id)], 1) for env_id in env_train],
            dtype=np.float64,
        )
        train_sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights).double(),
            num_samples=int(len(sample_weights)),
            replacement=True,
        )
        data_info["train_sampler_type"] = "weighted_random_env_balanced"

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=bool(env_balance_drop_last) if train_sampler is not None else False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader, data_info
