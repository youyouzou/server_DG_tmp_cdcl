import argparse
import json
import os
import random
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from data import build_dataloaders, load_numpy_data, load_optional_id_data, split_by_env_loeo
from engine import train_and_evaluate
from models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def copy_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(config))


def save_json(data: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_optimizer_by_spec(model: nn.Module, spec: Dict[str, Any]) -> torch.optim.Optimizer:
    name = str(spec.get("name", "adamw")).lower()
    lr = float(spec.get("lr", 2e-4))
    weight_decay = float(spec.get("weight_decay", 5e-4))

    if name == "adamw":
        betas = spec.get("betas", [0.9, 0.999])
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=tuple(betas),
        )

    if name == "sgd":
        momentum = float(spec.get("momentum", 0.9))
        nesterov = bool(spec.get("nesterov", False))
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
        )

    raise ValueError("optimizer_name must be one of ['adamw', 'sgd']")


def build_optimizer(model: nn.Module, train_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    optimizer_mode = str(train_cfg.get("optimizer_mode", "single")).lower()

    if optimizer_mode == "two_stage":
        stage1_spec = train_cfg.get(
            "optimizer_stage1",
            {
                "name": "adamw",
                "lr": train_cfg.get("learning_rate", 2e-4),
                "weight_decay": train_cfg.get("weight_decay", 5e-4),
            },
        )
        return build_optimizer_by_spec(model, stage1_spec)

    single_spec = {
        "name": str(train_cfg.get("optimizer_name", "adamw")),
        "lr": train_cfg.get("learning_rate", 2e-4),
        "weight_decay": train_cfg.get("weight_decay", 5e-4),
    }
    return build_optimizer_by_spec(model, single_spec)


def build_scheduler(optimizer: torch.optim.Optimizer, train_cfg: Dict[str, Any]):
    min_lr = train_cfg.get("min_learning_rate", None)
    if min_lr is None:
        return None

    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer=optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=min_lr,
    )


def get_outer_splits(config: Dict[str, Any]) -> List[Tuple[List[int], int]]:
    outer_settings = config.get("outer_settings", None)
    if outer_settings is None:
        raise ValueError("Missing outer_settings in config")
    return [(item[0], item[1]) for item in outer_settings]


def build_run_output_dir(
    output_root: str,
    dataset_name: str,
    model_name: str,
    method: str,
    seed: int,
    fold_idx: int,
    train_envs: List[int],
    test_env: int,
) -> str:
    env_tag = f"train_{'_'.join(map(str, train_envs))}__test_{test_env}"
    return os.path.join(
        output_root,
        dataset_name,
        model_name,
        method,
        f"seed_{seed}",
        f"fold_{fold_idx}_{env_tag}",
    )


def build_seed_output_dir(
    output_root: str,
    dataset_name: str,
    model_name: str,
    method: str,
    seed: int,
) -> str:
    return os.path.join(output_root, dataset_name, model_name, method, f"seed_{seed}")


def summarize_seed_results(
    seed: int,
    fold_results: List[Dict[str, Any]],
    output_path: str,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    test_accs = [item["final_test_metrics"]["acc"] for item in fold_results]
    test_f1s = [item["final_test_metrics"]["f1"] for item in fold_results]
    test_precisions = [item["final_test_metrics"]["precision"] for item in fold_results]
    test_recalls = [item["final_test_metrics"]["recall"] for item in fold_results]
    test_losses = [item["final_test_metrics"]["loss"] for item in fold_results]

    val_accs = [item["best_val_acc"] for item in fold_results]
    selection_scores = [item.get("best_selection_score", item["best_val_acc"]) for item in fold_results]
    best_epochs = [item["best_epoch"] for item in fold_results]

    summary = {
        "seed": seed,
        "num_folds": len(fold_results),
        "folds": fold_results,
        "aggregate": {
            "best_val_acc_mean": float(np.mean(val_accs)),
            "best_val_acc_std": float(np.std(val_accs)),
            "best_selection_score_mean": float(np.mean(selection_scores)),
            "best_selection_score_std": float(np.std(selection_scores)),
            "best_epoch_mean": float(np.mean(best_epochs)),
            "best_epoch_std": float(np.std(best_epochs)),
            "test_loss_mean": float(np.mean(test_losses)),
            "test_loss_std": float(np.std(test_losses)),
            "test_acc_mean": float(np.mean(test_accs)),
            "test_acc_std": float(np.std(test_accs)),
            "test_precision_mean": float(np.mean(test_precisions)),
            "test_precision_std": float(np.std(test_precisions)),
            "test_recall_mean": float(np.mean(test_recalls)),
            "test_recall_std": float(np.std(test_recalls)),
            "test_f1_mean": float(np.mean(test_f1s)),
            "test_f1_std": float(np.std(test_f1s)),
        },
        "config": config,
    }
    save_json(summary, output_path)
    return summary


def run_experiment(config: Dict[str, Any]) -> None:
    dataset_name = config["dataset_name"]
    output_root = config.get("output_root", "./outputs_5300_train")
    model_name = config.get("model", "msse_cnn")
    method = str(config.get("method", "erm")).lower()
    if method not in {"erm", "cdcl", "cfi"}:
        raise ValueError("5300_train supports methods: erm / cdcl / cfi")

    train_cfg = config.get("train", {})
    model_params_cfg = config.get("model_params", {}) or {}
    random_seeds = config.get("random_seeds", [42])
    input_representation = str(config.get("input_representation", "raw")).lower()
    raw_input_mode = str(model_params_cfg.get("raw_input_mode", "raw_delta")).lower()

    device = get_device(prefer_cuda=train_cfg.get("prefer_cuda", True))
    print(f"[INFO] device={device}")

    dataset_cfg = config["dataset"]
    x, y, env = load_numpy_data(
        x_path=dataset_cfg["x_path"],
        y_path=dataset_cfg["y_path"],
        env_path=dataset_cfg["env_path"],
    )
    subject = load_optional_id_data(
        path=dataset_cfg.get("subject_path"),
        expected_len=len(x),
        name="subject",
    )
    sample_id = load_optional_id_data(
        path=dataset_cfg.get("sample_id_path"),
        expected_len=len(x),
        name="sample_id",
    )

    print(
        f"[INFO] dataset={dataset_name} x={x.shape} y={y.shape} env={env.shape} "
        f"num_classes={dataset_cfg['num_classes']} "
        f"subject_loaded={subject is not None} sample_id_loaded={sample_id is not None}"
    )

    outer_splits = get_outer_splits(config)

    for seed in random_seeds:
        print(f"\n[INFO] ===== Seed {seed} =====")
        set_seed(seed)
        fold_results: List[Dict[str, Any]] = []

        for fold_idx, (train_envs, test_env) in enumerate(outer_splits):
            print(f"[INFO] Fold {fold_idx} | train_envs={train_envs} | test_env={test_env}")

            split_dict = split_by_env_loeo(
                x=x,
                y=y,
                env=env,
                train_envs=train_envs,
                test_env=test_env,
                val_ratio=train_cfg.get("val_ratio", 0.2),
                seed=seed,
                split_mode=train_cfg.get("split_mode", "random"),
                group_key=train_cfg.get("group_key", "subject+sample_id"),
                subject=subject,
                sample_id=sample_id,
            )

            split_diagnostics = split_dict.get("diagnostics", {})
            if split_diagnostics:
                print(
                    "[INFO] split diagnostics | "
                    f"mode={split_diagnostics.get('split_mode')} "
                    f"group_key={split_diagnostics.get('group_key')} "
                    f"train_val_overlap={split_diagnostics.get('train_val_group_overlap_count')} "
                    f"train_test_overlap={split_diagnostics.get('train_test_group_overlap_count')}"
                )

            train_loader, val_loader, test_loader, data_info = build_dataloaders(
                x_train=split_dict["x_train"],
                y_train=split_dict["y_train"],
                env_train=split_dict["env_train"],
                x_val=split_dict["x_val"],
                y_val=split_dict["y_val"],
                env_val=split_dict["env_val"],
                x_test=split_dict["x_test"],
                y_test=split_dict["y_test"],
                env_test=split_dict["env_test"],
                batch_size=train_cfg.get("batch_size", 16),
                num_workers=train_cfg.get("num_workers", 0),
                normalize=train_cfg.get("normalize", True),
                pin_memory=train_cfg.get("pin_memory", False),
                augment_cfg=train_cfg.get("augment", {}),
                preprocess_cfg=config.get("preprocess", {}),
                stft_cfg=config.get("stft", {}),
                input_representation=input_representation,
                raw_input_mode=raw_input_mode,
                env_balanced_batch=train_cfg.get("env_balanced_batch", False),
                env_balance_drop_last=train_cfg.get("env_balance_drop_last", False),
            )

            print(
                f"[INFO] representation={input_representation} "
                f"raw_input_mode={data_info.get('raw_input_mode', None)} "
                f"raw_train_shape={data_info.get('raw_train_shape')} "
                f"stft_train_shape={data_info.get('stft_train_shape', None)}"
            )

            model = build_model(
                model_name=model_name,
                num_classes=dataset_cfg["num_classes"],
                representation=input_representation,
                model_params=model_params_cfg,
                raw_in_channels=int(data_info.get("raw_in_channels", 1)),
                stft_in_channels=int(data_info.get("stft_in_channels", 0)),
            ).to(device)

            criterion = nn.CrossEntropyLoss()
            optimizer = build_optimizer(model, train_cfg)
            scheduler = build_scheduler(optimizer, train_cfg)

            run_output_dir = build_run_output_dir(
                output_root=output_root,
                dataset_name=dataset_name,
                model_name=model_name,
                method=method,
                seed=seed,
                fold_idx=fold_idx,
                train_envs=train_envs,
                test_env=test_env,
            )
            os.makedirs(run_output_dir, exist_ok=True)

            run_config = copy_config(config)
            run_config["runtime"] = {
                "seed": seed,
                "fold_idx": fold_idx,
                "train_envs": train_envs,
                "test_env": test_env,
                "device": str(device),
                "split_diagnostics": split_diagnostics,
                "data_info": data_info,
            }

            result = train_and_evaluate(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                num_epochs=train_cfg.get("epochs", 50),
                output_dir=run_output_dir,
                config=run_config,
                representation=input_representation,
                method=method,
                scheduler=scheduler,
                early_stopping_patience=train_cfg.get("early_stopping_patience", None),
            )

            result["fold_idx"] = fold_idx
            result["train_envs"] = train_envs
            result["test_env"] = test_env
            result["split_diagnostics"] = split_diagnostics
            fold_results.append(result)

        seed_output_dir = build_seed_output_dir(
            output_root=output_root,
            dataset_name=dataset_name,
            model_name=model_name,
            method=method,
            seed=seed,
        )
        os.makedirs(seed_output_dir, exist_ok=True)

        seed_summary_path = os.path.join(seed_output_dir, f"summary_seed_{seed}.json")
        seed_summary = summarize_seed_results(seed, fold_results, seed_summary_path, config)
        agg = seed_summary["aggregate"]
        print(
            f"[Seed Summary] seed={seed} | "
            f"test_acc_mean={agg['test_acc_mean']:.4f}+-{agg['test_acc_std']:.4f} | "
            f"test_f1_mean={agg['test_f1_mean']:.4f}+-{agg['test_f1_std']:.4f}"
        )
        print(f"[Seed Summary Saved] {seed_summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="5300_train Subproject Entry")
    parser.add_argument("--config", type=str, required=True, help="Path to config json")
    args = parser.parse_args()

    config = load_config(args.config)
    run_experiment(config)


if __name__ == "__main__":
    main()
