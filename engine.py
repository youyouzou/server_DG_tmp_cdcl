import copy
import csv
import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from tqdm import tqdm

from losses import compute_cdcl_objective, compute_cfi_objective, compute_objective
from metrics import compute_classification_metrics, save_confusion_matrix_figure


def _json_default(obj):
    import numpy as np

    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def save_json(data: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_penalty_epoch_csv(rows: List[Dict[str, Any]], path: str) -> None:
    fieldnames = [
        "epoch",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "worst_env_val_acc",
        "selection_score",
        "optimizer_stage",
        "optimizer_name",
        "optimizer_lr",
        "erm_term_mean",
        "penalty_mean",
        "penalty_weight_mean",
        "penalty_term_mean",
        "cdcl_cf_loss_mean",
        "cdcl_cf_weight_mean",
        "cdcl_cf_term_mean",
        "cdcl_cons_loss_mean",
        "cdcl_cons_weight_mean",
        "cdcl_cons_term_mean",
        "cdcl_leak_loss_mean",
        "cdcl_leak_weight_mean",
        "cdcl_leak_term_mean",
        "cfi_loss_mean",
        "cfi_weight_mean",
        "cfi_term_mean",
        "cfi_kl_loss_mean",
        "cfi_theta_sq_mean",
        "num_steps",
        "penalty_active_steps",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, 0) for key in fieldnames})


def _build_optimizer_from_spec(model: nn.Module, spec: Dict[str, Any]) -> torch.optim.Optimizer:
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

    raise ValueError("optimizer name must be one of ['adamw', 'sgd']")


def _build_scheduler_from_train_cfg(optimizer: torch.optim.Optimizer, train_cfg: Dict[str, Any]):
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


def _build_optimizer_for_stage(model: nn.Module, train_cfg: Dict[str, Any], stage_name: str) -> torch.optim.Optimizer:
    stage_name = stage_name.lower()
    if stage_name == "stage1":
        spec = train_cfg.get(
            "optimizer_stage1",
            {
                "name": "adamw",
                "lr": train_cfg.get("learning_rate", 2e-4),
                "weight_decay": train_cfg.get("weight_decay", 5e-4),
            },
        )
        return _build_optimizer_from_spec(model, spec)

    if stage_name == "stage2":
        spec = train_cfg.get(
            "optimizer_stage2",
            {
                "name": "sgd",
                "lr": train_cfg.get("learning_rate", 2e-4),
                "weight_decay": train_cfg.get("weight_decay", 5e-4),
                "momentum": 0.9,
                "nesterov": True,
            },
        )
        return _build_optimizer_from_spec(model, spec)

    spec = {
        "name": str(train_cfg.get("optimizer_name", "adamw")),
        "lr": train_cfg.get("learning_rate", 2e-4),
        "weight_decay": train_cfg.get("weight_decay", 5e-4),
    }
    return _build_optimizer_from_spec(model, spec)


def move_batch_to_device(batch, device: torch.device, representation: str):
    rep = str(representation).lower()
    if rep == "raw_stft_dual":
        raw_inputs, stft_inputs, labels, envs = batch
        return (
            raw_inputs.to(device, non_blocking=True),
            stft_inputs.to(device, non_blocking=True),
            labels.to(device, non_blocking=True),
            envs.to(device, non_blocking=True),
        )

    inputs, labels, envs = batch
    return (
        inputs.to(device, non_blocking=True),
        None,
        labels.to(device, non_blocking=True),
        envs.to(device, non_blocking=True),
    )


def plot_loss_curve(history: List[Dict[str, Any]], best_epoch: int, save_path: str) -> None:
    if len(history) == 0:
        return

    epochs = [item["epoch"] for item in history]
    train_losses = [item["train_loss"] for item in history]
    val_losses = [item["val_loss"] for item in history]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Val Loss")

    if best_epoch and best_epoch > 0:
        idx = best_epoch - 1
        if 0 <= idx < len(history):
            plt.scatter([best_epoch], [history[idx]["val_loss"]], label=f"Best Epoch={best_epoch}")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train/Val Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def _forward_model(
    model: nn.Module,
    representation: str,
    raw_inputs: torch.Tensor,
    stft_inputs: Optional[torch.Tensor],
    return_features: bool = False,
):
    rep = str(representation).lower()
    if rep == "raw_stft_dual":
        return model((raw_inputs, stft_inputs), return_features=return_features)
    return model(raw_inputs, return_features=return_features)


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    representation: str,
    method: str = "erm",
    epoch: int = 0,
    num_epochs: int = 0,
    cdcl_cfg: Optional[Dict[str, Any]] = None,
    cfi_cfg: Optional[Dict[str, Any]] = None,
    label_smoothing: float = 0.0,
    grad_clip: Optional[float] = None,
    show_progress: bool = True,
) -> Dict[str, Any]:
    model.train()
    cdcl_cfg = cdcl_cfg or {}
    cfi_cfg = cfi_cfg or {}

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    num_steps = 0
    erm_term_sum = 0.0
    penalty_sum = 0.0
    penalty_weight_sum = 0.0
    penalty_term_sum = 0.0
    penalty_active_steps = 0

    cdcl_cf_loss_sum = 0.0
    cdcl_cf_weight_sum = 0.0
    cdcl_cf_term_sum = 0.0
    cdcl_cons_loss_sum = 0.0
    cdcl_cons_weight_sum = 0.0
    cdcl_cons_term_sum = 0.0
    cdcl_leak_loss_sum = 0.0
    cdcl_leak_weight_sum = 0.0
    cdcl_leak_term_sum = 0.0
    cfi_loss_sum = 0.0
    cfi_weight_sum = 0.0
    cfi_term_sum = 0.0
    cfi_kl_loss_sum = 0.0
    cfi_theta_sq_sum = 0.0

    iterator = loader
    if show_progress:
        iterator = tqdm(
            loader,
            desc=f"Train Epoch [{epoch + 1}/{num_epochs}]",
            leave=False,
            ncols=120,
            position=0,
            dynamic_ncols=True,
        )

    for batch in iterator:
        raw_inputs, stft_inputs, labels, envs = move_batch_to_device(batch, device, representation)

        optimizer.zero_grad()

        method_lower = str(method).lower()
        if method_lower == "cdcl":
            final_loss, aux, logits = compute_cdcl_objective(
                model=model,
                representation=representation,
                raw_inputs=raw_inputs,
                stft_inputs=stft_inputs,
                targets=labels,
                envs=envs,
                epoch=epoch,
                cdcl_cfg=cdcl_cfg,
                label_smoothing=label_smoothing,
            )
        elif method_lower == "cfi":
            final_loss, aux, logits = compute_cfi_objective(
                model=model,
                representation=representation,
                raw_inputs=raw_inputs,
                stft_inputs=stft_inputs,
                targets=labels,
                envs=envs,
                epoch=epoch,
                cfi_cfg=cfi_cfg,
                label_smoothing=label_smoothing,
            )
        else:
            logits = _forward_model(model, representation, raw_inputs, stft_inputs)
            final_loss, aux = compute_objective(
                method=method_lower,
                logits=logits,
                targets=labels,
                envs=envs,
                epoch=epoch,
                label_smoothing=label_smoothing,
            )

        final_loss.backward()
        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        preds = torch.argmax(logits, dim=1)
        bs = labels.size(0)
        total_loss += final_loss.item() * bs
        total_correct += (preds == labels).sum().item()
        total_samples += bs
        num_steps += 1

        erm_term = float(aux.get("erm_term", aux.get("erm_loss", 0.0)))
        penalty = float(aux.get("penalty", 0.0))
        penalty_weight = float(aux.get("weight", 0.0))

        erm_term_sum += erm_term
        penalty_sum += penalty
        penalty_weight_sum += penalty_weight
        penalty_term_sum += penalty * penalty_weight

        cdcl_cf_loss_sum += float(aux.get("cf_loss", 0.0))
        cdcl_cf_weight_sum += float(aux.get("cf_weight", 0.0))
        cdcl_cf_term_sum += float(aux.get("cf_term", 0.0))
        cdcl_cons_loss_sum += float(aux.get("cons_loss", 0.0))
        cdcl_cons_weight_sum += float(aux.get("cons_weight", 0.0))
        cdcl_cons_term_sum += float(aux.get("cons_term", 0.0))
        cdcl_leak_loss_sum += float(aux.get("leak_loss", 0.0))
        cdcl_leak_weight_sum += float(aux.get("leak_weight", 0.0))
        cdcl_leak_term_sum += float(aux.get("leak_term", 0.0))
        cfi_loss_sum += float(aux.get("cfi_loss", 0.0))
        cfi_weight_sum += float(aux.get("cfi_weight", 0.0))
        cfi_term_sum += float(aux.get("cfi_term", 0.0))
        cfi_kl_loss_sum += float(aux.get("cfi_kl_loss", 0.0))
        cfi_theta_sq_sum += float(aux.get("cfi_theta_sq_mean", 0.0))

        if penalty_weight > 0:
            penalty_active_steps += 1

        if show_progress:
            postfix = {
                "loss": f"{total_loss / max(total_samples, 1):.4f}",
                "acc": f"{total_correct / max(total_samples, 1):.4f}",
            }
            if "penalty" in aux:
                postfix["pen"] = f"{penalty:.4f}"
            if "cf_loss" in aux:
                postfix["cf"] = f"{float(aux.get('cf_loss', 0.0)):.4f}"
            if float(aux.get("cons_weight", 0.0)) > 0:
                postfix["cons"] = f"{float(aux.get('cons_loss', 0.0)):.4f}"
            if float(aux.get("leak_weight", 0.0)) > 0:
                postfix["leak"] = f"{float(aux.get('leak_loss', 0.0)):.4f}"
            if float(aux.get("cfi_weight", 0.0)) > 0:
                postfix["cfi"] = f"{float(aux.get('cfi_loss', 0.0)):.4f}"
                postfix["kl"] = f"{float(aux.get('cfi_kl_loss', 0.0)):.4f}"
            iterator.set_postfix(postfix)

    mean_div = max(num_steps, 1)
    return {
        "loss": total_loss / max(total_samples, 1),
        "acc": total_correct / max(total_samples, 1),
        "erm_term_mean": erm_term_sum / mean_div,
        "penalty_mean": penalty_sum / mean_div,
        "penalty_weight_mean": penalty_weight_sum / mean_div,
        "penalty_term_mean": penalty_term_sum / mean_div,
        "cdcl_cf_loss_mean": cdcl_cf_loss_sum / mean_div,
        "cdcl_cf_weight_mean": cdcl_cf_weight_sum / mean_div,
        "cdcl_cf_term_mean": cdcl_cf_term_sum / mean_div,
        "cdcl_cons_loss_mean": cdcl_cons_loss_sum / mean_div,
        "cdcl_cons_weight_mean": cdcl_cons_weight_sum / mean_div,
        "cdcl_cons_term_mean": cdcl_cons_term_sum / mean_div,
        "cdcl_leak_loss_mean": cdcl_leak_loss_sum / mean_div,
        "cdcl_leak_weight_mean": cdcl_leak_weight_sum / mean_div,
        "cdcl_leak_term_mean": cdcl_leak_term_sum / mean_div,
        "cfi_loss_mean": cfi_loss_sum / mean_div,
        "cfi_weight_mean": cfi_weight_sum / mean_div,
        "cfi_term_mean": cfi_term_sum / mean_div,
        "cfi_kl_loss_mean": cfi_kl_loss_sum / mean_div,
        "cfi_theta_sq_mean": cfi_theta_sq_sum / mean_div,
        "num_steps": int(num_steps),
        "penalty_active_steps": int(penalty_active_steps),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    criterion: nn.Module,
    representation: str,
    split_name: str = "val",
    epoch: int = 0,
    num_epochs: int = 0,
    show_progress: bool = True,
) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []
    all_envs: List[int] = []

    iterator = loader
    if show_progress:
        iterator = tqdm(
            loader,
            desc=f"{split_name.capitalize()} Epoch [{epoch + 1}/{num_epochs}]",
            leave=False,
            ncols=120,
            position=1,
            dynamic_ncols=True,
        )

    for batch in iterator:
        raw_inputs, stft_inputs, labels, envs = move_batch_to_device(batch, device, representation)
        logits = _forward_model(model, representation, raw_inputs, stft_inputs)
        loss = criterion(logits, labels)
        preds = torch.argmax(logits, dim=1)

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        all_preds.extend(preds.detach().cpu().tolist())
        all_targets.extend(labels.detach().cpu().tolist())
        all_envs.extend(envs.detach().cpu().tolist())

        if show_progress:
            iterator.set_postfix({"loss": f"{total_loss / max(total_samples, 1):.4f}"})

    metrics = compute_classification_metrics(all_targets, all_preds)
    metrics["loss"] = total_loss / max(total_samples, 1)
    metrics["env_metrics"] = {}

    unique_envs = sorted(set(int(v) for v in all_envs))
    for env_id in unique_envs:
        indices = [idx for idx, value in enumerate(all_envs) if int(value) == env_id]
        env_targets = [all_targets[idx] for idx in indices]
        env_preds = [all_preds[idx] for idx in indices]
        env_result = compute_classification_metrics(env_targets, env_preds)
        metrics["env_metrics"][str(env_id)] = {
            "num_samples": int(len(indices)),
            "acc": float(env_result["acc"]),
            "precision": float(env_result["precision"]),
            "recall": float(env_result["recall"]),
            "f1": float(env_result["f1"]),
        }

    if len(metrics["env_metrics"]) > 0:
        env_acc_values = [item["acc"] for item in metrics["env_metrics"].values()]
        env_f1_values = [item["f1"] for item in metrics["env_metrics"].values()]
        metrics["worst_env_val_acc"] = float(min(env_acc_values))
        metrics["mean_env_acc"] = float(sum(env_acc_values) / len(env_acc_values))
        metrics["mean_env_f1"] = float(sum(env_f1_values) / len(env_f1_values))
    else:
        metrics["worst_env_val_acc"] = float(metrics["acc"])
        metrics["mean_env_acc"] = float(metrics["acc"])
        metrics["mean_env_f1"] = float(metrics["f1"])

    metrics["y_true"] = all_targets
    metrics["y_pred"] = all_preds
    metrics["y_env"] = all_envs

    return metrics


def train_and_evaluate(
    model: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    num_epochs: int,
    output_dir: str,
    config: Dict[str, Any],
    representation: str,
    method: str = "erm",
    scheduler=None,
    early_stopping_patience=None,
):
    ensure_dir(output_dir)
    summary_path = os.path.join(output_dir, "summary.json")
    loss_curve_path = os.path.join(output_dir, "loss_curve_best_epoch.png")
    cm_count_path = os.path.join(output_dir, "confusion_matrix_count.png")
    cm_norm_path = os.path.join(output_dir, "confusion_matrix_normalized.png")
    penalty_csv_path = os.path.join(output_dir, "train_penalty_epoch.csv")
    cls_report_path = os.path.join(output_dir, "classification_report_test.json")
    pred_hist_path = os.path.join(output_dir, "pred_class_hist_test.json")

    history: List[Dict[str, Any]] = []
    penalty_history: List[Dict[str, Any]] = []

    best_val_acc = -1.0
    best_epoch = -1
    best_model_state = None
    best_epoch_record = None
    best_selection_score = -1.0
    patience_counter = 0

    train_cfg = config.get("train", {})
    cdcl_cfg = config.get("cdcl", {})
    cfi_cfg = config.get("cfi", {})

    label_smoothing = float(train_cfg.get("label_smoothing", 0.0))
    grad_clip = train_cfg.get("grad_clip", None)
    early_stopping_min_delta = float(train_cfg.get("early_stopping_min_delta", 0.0))
    show_progress = bool(train_cfg.get("show_progress", True))
    class_names = config.get("class_names", None)

    selection_metric = str(train_cfg.get("selection_metric", "val_acc")).lower()
    selection_gap_alpha = float(train_cfg.get("selection_gap_alpha", 0.4))

    optimizer_mode = str(train_cfg.get("optimizer_mode", "single")).lower()
    switch_epoch = train_cfg.get("switch_epoch", None)
    if optimizer_mode == "two_stage":
        if switch_epoch is None:
            switch_epoch = max(2, int(num_epochs * 0.3))
        switch_epoch = int(switch_epoch)
    else:
        switch_epoch = None

    current_optimizer_stage = "single" if optimizer_mode != "two_stage" else "stage1"
    optimizer_switched = False

    def get_selection_score(val_metrics_local: Dict[str, Any]) -> float:
        env_metrics_local = val_metrics_local.get("env_metrics", {})
        env_acc_values = [float(item.get("acc", 0.0)) for item in env_metrics_local.values()]
        if selection_metric == "worst_env_val_acc":
            return float(val_metrics_local.get("worst_env_val_acc", val_metrics_local["acc"]))
        if selection_metric == "worst_env_val_acc_minus_gap":
            if len(env_acc_values) == 0:
                return float(val_metrics_local["acc"])
            min_env_acc = float(min(env_acc_values))
            max_env_acc = float(max(env_acc_values))
            return float(min_env_acc - selection_gap_alpha * (max_env_acc - min_env_acc))
        if selection_metric == "mean_env_val_acc":
            return float(val_metrics_local.get("mean_env_acc", val_metrics_local["acc"]))
        if selection_metric == "mean_env_val_f1":
            return float(val_metrics_local.get("mean_env_f1", val_metrics_local["f1"]))
        return float(val_metrics_local["acc"])

    print(
        f"[INFO] optimizer_mode={optimizer_mode} "
        f"switch_epoch={switch_epoch if switch_epoch is not None else 'N/A'} "
        f"initial_optimizer={optimizer.__class__.__name__}"
    )
    print(f"[INFO] train penalty epoch log => {penalty_csv_path}")

    for epoch_idx in range(num_epochs):
        epoch_num = epoch_idx + 1

        if (
            optimizer_mode == "two_stage"
            and (not optimizer_switched)
            and switch_epoch is not None
            and epoch_num >= switch_epoch
        ):
            optimizer = _build_optimizer_for_stage(model, train_cfg, "stage2")
            scheduler = _build_scheduler_from_train_cfg(optimizer, train_cfg)
            current_optimizer_stage = "stage2"
            optimizer_switched = True
            print(
                f"[INFO] optimizer switched to stage2 at epoch={epoch_num} "
                f"optimizer={optimizer.__class__.__name__} "
                f"lr={optimizer.param_groups[0].get('lr', 0.0):.6g}"
            )

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            representation=representation,
            method=method,
            epoch=epoch_idx,
            num_epochs=num_epochs,
            cdcl_cfg=cdcl_cfg,
            cfi_cfg=cfi_cfg,
            label_smoothing=label_smoothing,
            grad_clip=grad_clip,
            show_progress=show_progress,
        )

        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            criterion=criterion,
            representation=representation,
            split_name="valid",
            epoch=epoch_idx,
            num_epochs=num_epochs,
            show_progress=show_progress,
        )

        if scheduler is not None:
            if scheduler.__class__.__name__.lower() == "reducelronplateau":
                scheduler.step(val_metrics["loss"])
            else:
                scheduler.step()

        selection_score = get_selection_score(val_metrics)
        current_lr = float(optimizer.param_groups[0].get("lr", 0.0))

        epoch_record = {
            "epoch": epoch_num,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_env_acc": {k: float(v["acc"]) for k, v in val_metrics.get("env_metrics", {}).items()},
            "val_env_f1": {k: float(v["f1"]) for k, v in val_metrics.get("env_metrics", {}).items()},
            "worst_env_val_acc": float(val_metrics.get("worst_env_val_acc", val_metrics["acc"])),
            "selection_metric": selection_metric,
            "selection_score": float(selection_score),
            "optimizer_stage": current_optimizer_stage,
            "optimizer_name": optimizer.__class__.__name__.lower(),
            "optimizer_lr": current_lr,
        }
        history.append(epoch_record)

        penalty_row = {
            "epoch": epoch_num,
            "train_loss": float(train_metrics["loss"]),
            "train_acc": float(train_metrics["acc"]),
            "val_loss": float(val_metrics["loss"]),
            "val_acc": float(val_metrics["acc"]),
            "worst_env_val_acc": float(val_metrics.get("worst_env_val_acc", val_metrics["acc"])),
            "selection_score": float(selection_score),
            "optimizer_stage": current_optimizer_stage,
            "optimizer_name": optimizer.__class__.__name__.lower(),
            "optimizer_lr": current_lr,
            "erm_term_mean": float(train_metrics.get("erm_term_mean", 0.0)),
            "penalty_mean": float(train_metrics.get("penalty_mean", 0.0)),
            "penalty_weight_mean": float(train_metrics.get("penalty_weight_mean", 0.0)),
            "penalty_term_mean": float(train_metrics.get("penalty_term_mean", 0.0)),
            "cdcl_cf_loss_mean": float(train_metrics.get("cdcl_cf_loss_mean", 0.0)),
            "cdcl_cf_weight_mean": float(train_metrics.get("cdcl_cf_weight_mean", 0.0)),
            "cdcl_cf_term_mean": float(train_metrics.get("cdcl_cf_term_mean", 0.0)),
            "cdcl_cons_loss_mean": float(train_metrics.get("cdcl_cons_loss_mean", 0.0)),
            "cdcl_cons_weight_mean": float(train_metrics.get("cdcl_cons_weight_mean", 0.0)),
            "cdcl_cons_term_mean": float(train_metrics.get("cdcl_cons_term_mean", 0.0)),
            "cdcl_leak_loss_mean": float(train_metrics.get("cdcl_leak_loss_mean", 0.0)),
            "cdcl_leak_weight_mean": float(train_metrics.get("cdcl_leak_weight_mean", 0.0)),
            "cdcl_leak_term_mean": float(train_metrics.get("cdcl_leak_term_mean", 0.0)),
            "cfi_loss_mean": float(train_metrics.get("cfi_loss_mean", 0.0)),
            "cfi_weight_mean": float(train_metrics.get("cfi_weight_mean", 0.0)),
            "cfi_term_mean": float(train_metrics.get("cfi_term_mean", 0.0)),
            "cfi_kl_loss_mean": float(train_metrics.get("cfi_kl_loss_mean", 0.0)),
            "cfi_theta_sq_mean": float(train_metrics.get("cfi_theta_sq_mean", 0.0)),
            "num_steps": int(train_metrics.get("num_steps", 0)),
            "penalty_active_steps": int(train_metrics.get("penalty_active_steps", 0)),
        }
        penalty_history.append(penalty_row)
        save_penalty_epoch_csv(penalty_history, penalty_csv_path)

        print(
            f"[Epoch {epoch_num:03d}] "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['acc']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['acc']:.4f} "
            f"worst_env_val_acc={val_metrics.get('worst_env_val_acc', val_metrics['acc']):.4f} "
            f"sel({selection_metric})={selection_score:.4f} "
            f"opt={current_optimizer_stage}:{optimizer.__class__.__name__.lower()}@{current_lr:.3e}"
        )

        if selection_score > (best_selection_score + early_stopping_min_delta):
            best_val_acc = float(val_metrics["acc"])
            best_selection_score = float(selection_score)
            best_epoch = epoch_num
            best_model_state = copy.deepcopy(model.state_dict())
            best_epoch_record = copy.deepcopy(epoch_record)
            patience_counter = 0
        else:
            patience_counter += 1

        if early_stopping_patience and patience_counter >= early_stopping_patience:
            print(f"  -> early stopping triggered at epoch {epoch_num}")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    test_metrics = evaluate(
        model=model,
        loader=test_loader,
        device=device,
        criterion=criterion,
        representation=representation,
        split_name="test",
        epoch=max(best_epoch - 1, 0),
        num_epochs=num_epochs,
        show_progress=show_progress,
    )

    plot_loss_curve(history, best_epoch, loss_curve_path)
    save_confusion_matrix_figure(
        test_metrics["confusion_matrix"],
        cm_count_path,
        class_names=class_names,
        normalize=False,
        title="Confusion Matrix (Count)",
    )
    save_confusion_matrix_figure(
        test_metrics["confusion_matrix"],
        cm_norm_path,
        class_names=class_names,
        normalize=True,
        title="Confusion Matrix (Normalized)",
    )

    test_y_true = [int(v) for v in test_metrics.get("y_true", [])]
    test_y_pred = [int(v) for v in test_metrics.get("y_pred", [])]
    num_classes = int(config.get("dataset", {}).get("num_classes", 0))
    if num_classes <= 0 and len(test_y_true) > 0:
        num_classes = int(max(test_y_true) + 1)
    labels = list(range(num_classes)) if num_classes > 0 else sorted(set(test_y_true + test_y_pred))

    if class_names is not None and len(class_names) == len(labels):
        target_names = [str(v) for v in class_names]
    else:
        target_names = [str(v) for v in labels]

    if len(test_y_true) == 0:
        cls_report_payload = {
            "labels": labels,
            "target_names": target_names,
            "report": {},
        }
    else:
        cls_report_payload = {
            "labels": labels,
            "target_names": target_names,
            "report": classification_report(
                test_y_true,
                test_y_pred,
                labels=labels,
                target_names=target_names,
                output_dict=True,
                zero_division=0,
            ),
        }
    save_json(cls_report_payload, cls_report_path)

    pred_counter = Counter(test_y_pred)
    total_pred = max(len(test_y_pred), 1)
    pred_hist_payload = {
        "num_samples": int(len(test_y_pred)),
        "counts": {name: int(pred_counter.get(label, 0)) for label, name in zip(labels, target_names)},
        "ratios": {name: float(pred_counter.get(label, 0) / total_pred) for label, name in zip(labels, target_names)},
    }
    save_json(pred_hist_payload, pred_hist_path)

    summary = {
        "best_epoch": best_epoch,
        "best_val_acc": float(best_val_acc),
        "selection_metric": selection_metric,
        "best_selection_score": float(best_selection_score),
        "optimizer_mode": optimizer_mode,
        "switch_epoch": switch_epoch,
        "optimizer_stage_at_best_epoch": (
            best_epoch_record.get("optimizer_stage") if best_epoch_record is not None else None
        ),
        "optimizer_switched": bool(optimizer_switched),
        "best_epoch_metrics": best_epoch_record,
        "final_test_metrics": {
            "loss": float(test_metrics["loss"]),
            "acc": float(test_metrics["acc"]),
            "precision": float(test_metrics["precision"]),
            "recall": float(test_metrics["recall"]),
            "f1": float(test_metrics["f1"]),
            "env_metrics": test_metrics.get("env_metrics", {}),
        },
        "artifacts": {
            "loss_curve": loss_curve_path,
            "confusion_matrix_count_figure": cm_count_path,
            "confusion_matrix_normalized_figure": cm_norm_path,
            "classification_report_test": cls_report_path,
            "pred_class_hist_test": pred_hist_path,
        },
    }
    save_json(summary, summary_path)

    print(
        f"[Fold Done] best_epoch={best_epoch} "
        f"best_val_acc={best_val_acc:.4f} "
        f"best_{selection_metric}={best_selection_score:.4f} "
        f"test_acc={test_metrics['acc']:.4f} test_f1={test_metrics['f1']:.4f}"
    )
    return summary
