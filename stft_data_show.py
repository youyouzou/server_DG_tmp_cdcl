import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocess import apply_preprocess_pipeline
from transforms import compute_stft_features


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def resolve_class_names(config: Dict, num_classes: int) -> List[str]:
    names = config.get("class_names", None)
    if isinstance(names, list) and len(names) >= num_classes:
        return [str(names[i]) for i in range(num_classes)]
    return [str(i) for i in range(num_classes)]

def sample_indices_by_env_class(
    y: np.ndarray,
    env: np.ndarray,
    env_values: List[int],
    class_ids: List[int],
    samples_per_class: int,
    rng: np.random.Generator,
) -> Tuple[List[int], Dict[Tuple[int, int, int], int]]:
    selected_indices: List[int] = []
    slot_to_global: Dict[Tuple[int, int, int], int] = {}

    for env_idx, env_value in enumerate(env_values):
        env_mask = env == env_value
        for class_col, class_id in enumerate(class_ids):
            candidate = np.where(env_mask & (y == class_id))[0]
            if len(candidate) == 0:
                raise ValueError(
                    f"No sample for env={env_value}, class={class_id}. "
                    "Cannot visualize this env/class grid."
                )

            replace = len(candidate) < samples_per_class
            chosen = rng.choice(candidate, size=samples_per_class, replace=replace)
            for sample_slot in range(samples_per_class):
                global_idx = int(chosen[sample_slot])
                selected_indices.append(global_idx)
                slot_to_global[(env_idx, sample_slot, class_col)] = global_idx

    return selected_indices, slot_to_global


def parse_args() -> argparse.Namespace:
    default_config = os.path.join(CURRENT_DIR, "configs", "5300_adg_raw_stft_dual.json")
    default_save_path = os.path.join(CURRENT_DIR, "stft_5300_env_class_grid.png")

    parser = argparse.ArgumentParser(
        description="Visualize STFT maps for 5300 dataset by env x class."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=default_config,
        help="Path to config json.",
    )
    parser.add_argument(
        "--samples_per_class",
        type=int,
        default=2,
        help="Number of samples per (env, class). Default: 2",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sample selection.",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default=default_save_path,
        help="Path to save the output image.",
    )
    parser.add_argument(
        "--cmap",
        type=str,
        default="magma",
        help="Colormap for STFT visualization. Default: magma",
    )
    parser.add_argument(
        "--db_min",
        type=float,
        default=-80.0,
        help="Kept for compatibility; ignored in original style mode.",
    )
    parser.add_argument(
        "--db_max",
        type=float,
        default=0.0,
        help="Kept for compatibility; ignored in original style mode.",
    )
    return parser.parse_args()


def render_grid_figure(
    x_stft: np.ndarray,
    slot_to_global: Dict[Tuple[int, int, int], int],
    global_to_local: Dict[int, int],
    env_values: List[int],
    class_ids: List[int],
    class_names: List[str],
    samples_per_class: int,
    title_prefix: str,
    cmap: str,
    save_path: str,
) -> None:
    n_rows = len(env_values) * samples_per_class
    n_cols = len(class_ids)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(max(14, n_cols * 2.2), max(8, n_rows * 1.8)),
        squeeze=False,
    )

    im = None
    for env_idx, env_value in enumerate(env_values):
        for sample_slot in range(samples_per_class):
            row = env_idx * samples_per_class + sample_slot
            for class_col, class_id in enumerate(class_ids):
                global_idx = slot_to_global[(env_idx, sample_slot, class_col)]
                local_idx = global_to_local[global_idx]

                sample_stft = x_stft[local_idx]  # [C, T_bins, Freq_bins]
                tf_map = sample_stft.mean(axis=0)

                ax = axes[row, class_col]
                im = ax.imshow(
                    tf_map.T,
                    aspect="auto",
                    origin="lower",
                    cmap=cmap,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(
                    f"Env{env_value} | {class_names[class_id]} | sample#{global_idx}",
                    fontsize=8,
                )

    fig.suptitle(title_prefix, fontsize=14)
    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.012, pad=0.01)
        cbar.set_label("STFT Intensity")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    save_dir = os.path.dirname(os.path.abspath(save_path))
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    fig.savefig(save_path, dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.samples_per_class <= 0:
        raise ValueError("--samples_per_class must be > 0")

    config = load_config(args.config)
    dataset_cfg = config["dataset"]

    x = np.load(dataset_cfg["x_path"])  # [N, T, F]
    y = np.load(dataset_cfg["y_path"]).astype(np.int64)  # [N]
    env = np.load(dataset_cfg["env_path"]).astype(np.int64)  # [N]

    num_classes = int(dataset_cfg.get("num_classes", int(np.max(y)) + 1))
    class_ids = list(range(num_classes))
    class_names = resolve_class_names(config, num_classes)

    unique_envs = sorted(np.unique(env).tolist())
    if len(unique_envs) < 3:
        raise ValueError(f"Expected at least 3 environments, got {len(unique_envs)}: {unique_envs}")
    env_values = unique_envs[:3]

    rng = np.random.default_rng(args.seed)
    selected_indices, slot_to_global = sample_indices_by_env_class(
        y=y,
        env=env,
        env_values=env_values,
        class_ids=class_ids,
        samples_per_class=args.samples_per_class,
        rng=rng,
    )

    # Keep order deterministic and compact for one-pass preprocess+stft.
    ordered_unique_indices = []
    seen = set()
    for idx in selected_indices:
        if idx not in seen:
            seen.add(idx)
            ordered_unique_indices.append(idx)
    ordered_unique_indices = np.asarray(ordered_unique_indices, dtype=np.int64)

    x_sel = x[ordered_unique_indices]

    preprocess_cfg = config.get("preprocess", {})
    stft_cfg = config.get("stft", {})

    x_pre, pre_info = apply_preprocess_pipeline(x_sel, preprocess_cfg)
    x_stft, stft_info = compute_stft_features(
        x=x_pre,
        stft_cfg=stft_cfg,
        sampling_rate_hz=pre_info["sampling_rate_hz_out"],
    )

    # Build index remap from global dataset index -> local selected tensor index.
    global_to_local = {int(g): i for i, g in enumerate(ordered_unique_indices.tolist())}

    render_grid_figure(
        x_stft=x_stft,
        slot_to_global=slot_to_global,
        global_to_local=global_to_local,
        env_values=env_values,
        class_ids=class_ids,
        class_names=class_names,
        samples_per_class=args.samples_per_class,
        title_prefix="5300 STFT Maps",
        cmap=args.cmap,
        save_path=args.save_path,
    )

    print("[INFO] config:", args.config)
    print("[INFO] selected_envs:", env_values)
    print("[INFO] samples_per_class:", args.samples_per_class)
    print("[INFO] raw_selected_shape:", x_sel.shape)
    print("[INFO] plot_cmap:", args.cmap)
    print("[INFO] preprocessed_shape:", x_pre.shape)
    print("[INFO] stft_shape:", x_stft.shape)
    print("[INFO] preprocess_info:", pre_info)
    print("[INFO] stft_info:", stft_info)
    print("[INFO] saved_image:", os.path.abspath(args.save_path))


if __name__ == "__main__":
    main()
