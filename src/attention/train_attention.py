"""注意力消融：固定Mixup＋cosine80，只比较CBAM通道／空间开关。"""

import argparse
import csv
import math
import os
from pathlib import Path
import random
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision

from augmentation import (
    AUGMENTATIONS, apply_batch_augmentation, derived_seed,
    make_train_transform, mixed_accuracy, mixed_cross_entropy,
)
from data import get_clean_train_loader, get_data_loaders, get_split_metadata
from attention_model import build_model, shared_weights_fingerprint, attention_weights_fingerprint
from metrics import classification_metrics
from protocol import (
    ROOT, SOURCE_FILES, read_plan, recipe_settings, sha256_file,
    source_fingerprint, weights_fingerprint, write_json,
)


def set_initial_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def epoch_loader(loader, shuffle):
    """DataLoader初始化后不能改persistent_workers，因此重建相同数据视图。"""
    return DataLoader(
        loader.dataset, batch_size=loader.batch_size, shuffle=shuffle,
        num_workers=loader.num_workers, pin_memory=loader.pin_memory,
        drop_last=loader.drop_last, worker_init_fn=loader.worker_init_fn,
        generator=loader.generator, persistent_workers=False,
    )


def make_scheduler(optimizer, schedule, epochs):
    if schedule == "constant":
        return None
    if schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    if schedule == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=4, threshold=0.001,
            threshold_mode="abs", cooldown=2, min_lr=1e-5,
        )
    raise ValueError(f"未知调度策略：{schedule}")


def step_scheduler(scheduler, schedule, validation_accuracy):
    """只能在当轮验证结束后调用；不会提前改变本轮训练使用的lr。"""
    if schedule == "constant":
        if scheduler is not None:
            raise ValueError("constant不应包含scheduler")
    elif schedule == "plateau":
        scheduler.step(validation_accuracy)
    elif schedule == "cosine":
        scheduler.step()
    else:
        raise ValueError(f"未知调度策略：{schedule}")


def train_one_epoch(model, loader, optimizer, device, augmentation, rng, generator, max_batches=None):
    model.train()
    total_loss, total_agreement, total_samples = 0.0, 0.0, 0
    mixed_batches = 0
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        # 在CPU批次上生成增强，独立随机源不依赖模型设备或optimizer。
        images, targets_a, targets_b, lam, triggered = apply_batch_augmentation(
            images, labels, augmentation, rng, generator,
        )
        images = images.to(device, non_blocking=device.type == "cuda")
        targets_a = targets_a.to(device, non_blocking=device.type == "cuda")
        targets_b = targets_b.to(device, non_blocking=device.type == "cuda")
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = mixed_cross_entropy(logits, targets_a, targets_b, lam)
        if not torch.isfinite(loss):
            raise RuntimeError("训练损失出现NaN或Inf")
        loss.backward()
        optimizer.step()
        count = len(labels)
        total_loss += loss.item() * count
        total_agreement += mixed_accuracy(logits, targets_a, targets_b, lam) * count
        total_samples += count
        mixed_batches += int(triggered)
    if not total_samples:
        raise ValueError("训练没有处理任何样本")
    return {"loss": total_loss / total_samples, "mixed_accuracy": total_agreement / total_samples,
            "samples": total_samples, "mixed_batches": mixed_batches}


@torch.inference_mode()
def evaluate(model, loader, device, max_batches=None):
    """真实硬标签、未平滑CE、固定预处理；检查参数／缓冲未改变。"""
    before = weights_fingerprint(model)
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, total_correct, total_samples = 0.0, 0, 0
    confusion = torch.zeros(10, 10, dtype=torch.int64)
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")
        logits = model(images)
        if logits.shape != (len(labels), 10):
            raise ValueError("本研究始终使用完整十分类输出")
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("验证损失出现NaN或Inf")
        total_loss += loss.item()
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        indices = 10 * labels.detach().cpu() + logits.argmax(dim=1).detach().cpu()
        confusion += torch.bincount(indices, minlength=100).reshape(10, 10)
        total_samples += len(labels)
    if not total_samples:
        raise ValueError("评估没有处理任何样本")
    if weights_fingerprint(model) != before:
        raise RuntimeError("评估期间参数或缓冲发生改变")
    metrics = classification_metrics(confusion.numpy())
    if metrics["correct"] != total_correct or metrics["samples"] != total_samples:
        raise RuntimeError("混淆矩阵与逐批计数不一致")
    return {**metrics, "loss": total_loss / total_samples}


def save_history(history, output):
    temporary = output / "history.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(output / "history.csv")


def save_curves(history, output):
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(3, 2, figsize=(12, 11))
    axes[0, 0].plot(epochs, [r["train_loss"] for r in history])
    axes[0, 0].set_title("Training objective (mixed labels where applied)")
    axes[0, 0].set_ylabel("Recipe-specific training loss")
    axes[0, 1].plot(epochs, [r["val_loss"] for r in history])
    axes[0, 1].set_title("Validation: common hard-label CE")
    axes[0, 1].set_ylabel("Cross entropy")
    axes[1, 0].plot(epochs, [100 * r["train_mixed_accuracy"] for r in history], label="Train weighted agreement")
    axes[1, 0].plot(epochs, [100 * r["val_accuracy"] for r in history], label="Validation accuracy")
    axes[1, 0].set_title("Training agreement is not clean accuracy")
    axes[1, 0].set_ylabel("Percent"); axes[1, 0].legend()
    axes[1, 1].step(epochs, [r["lr_used"] for r in history], where="post")
    axes[1, 1].set_yscale("log"); axes[1, 1].set_title("Learning rate used in each epoch")
    axes[1, 1].set_ylabel("Learning rate")
    axes[2, 0].plot(epochs, [100*r["val_cat_recall"] for r in history], label="cat")
    axes[2, 0].plot(epochs, [100*r["val_dog_recall"] for r in history], label="dog")
    axes[2, 0].set_title("Validation per-class recall"); axes[2, 0].set_ylabel("Recall (%)"); axes[2, 0].legend()
    axes[2, 1].plot(epochs, [100*r["val_cat_dog_confusion_rate"] for r in history])
    axes[2, 1].set_title("Cat/dog mutual confusion (lower is better)"); axes[2, 1].set_ylabel("Rate (%)")
    for axis in axes.flat:
        axis.set_xlabel("Epoch"); axis.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(output / "training_curves.png", dpi=160); plt.close(fig)


def snapshot_sources(output, plan_path):
    directory = output / "source"
    directory.mkdir()
    for name in SOURCE_FILES:
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    shutil.copy2(plan_path, directory / "plan.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("M00", "M10", "M01", "M11"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=ROOT / "experiments/plan.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.augmentation, args.schedule = "mixup", "cosine"
    if args.num_workers < 0 or args.cpu_threads <= 0:
        parser.error("num-workers须非负，cpu-threads须为正整数")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求CUDA，但当前环境不支持CUDA")
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.cpu_threads)
    plan, protocol_hash = read_plan(args.plan.resolve())
    settings = recipe_settings(args.group, args.seed, smoke=args.smoke, plan=plan)
    epochs = settings["epochs"]
    max_train_batches = settings.get("max_train_batches")
    max_val_batches = settings.get("max_val_batches")
    output = args.output_dir.resolve()
    if output.exists():
        # 队列预先建立目录并打开本次terminal.log；不允许复用已有训练资产。
        if not output.is_dir() or any(path.name != "terminal.log" or not path.is_file() for path in output.iterdir()):
            raise FileExistsError(f"拒绝覆盖已有运行材料：{output}")
    else:
        output.mkdir(parents=True, exist_ok=False)
    wall_start = time.perf_counter()
    device = torch.device(args.device)
    set_initial_seed(args.seed)
    # 模型初始化在创建任何数据加载器前完成并保存指纹。
    model = build_model(args.group, args.seed).to(device)
    initial_hash = weights_fingerprint(model)
    shared_initial_hash = shared_weights_fingerprint(model)
    attention_initial_hash = attention_weights_fingerprint(model)
    train_loader, val_loader, test_loader, classes = get_data_loaders(
        batch_size=settings["batch_size"], seed=args.seed, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", split_seed=settings["split_seed"],
        augment=True, split_path=ROOT / "experiments/cifar10_split_seed42.json",
        data_dir=args.data_dir.resolve(), include_test=False,
    )
    if test_loader is not None:
        raise RuntimeError("训练入口不应加载测试集")
    train_loader.dataset.dataset.transform = make_train_transform(args.augmentation)
    # 重新启动worker，令每个epoch派生的worker种子生效。
    train_loader = epoch_loader(train_loader, shuffle=True)
    val_loader = epoch_loader(val_loader, shuffle=False)
    split = get_split_metadata(train_loader)
    config = {**settings, "augmentation": args.augmentation, "schedule": args.schedule,
              "training_seed": args.seed, "seed": args.seed, "device": args.device,
              "requested_device": args.device, "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
              "num_workers": args.num_workers, "cpu_threads": args.cpu_threads,
              "source_sha256": source_fingerprint(), "protocol_sha256": protocol_hash,
              "initial_weights_sha256": initial_hash, "split_sha256": split["split_sha256"],
              "shared_initial_weights_sha256": shared_initial_hash, "attention_initial_weights_sha256": attention_initial_hash,
              "split_seed": settings["split_seed"], "split_path": split["split_path"],
              "normalize_mean": [.5] * 3, "normalize_std": [.5] * 3,
              "data_dir": str(args.data_dir.resolve()), "output_dir": str(output),
              "parameters": sum(p.numel() for p in model.parameters()),
              "train_samples": len(train_loader.dataset), "val_samples": len(val_loader.dataset),
              "checkpoint_rule": "max validation accuracy; earliest exact tie",
              "train_accuracy_semantics": "lambda-weighted agreement on augmented/mixed training inputs; not clean accuracy",
              "random_streams": "per-epoch independent image transform, loader order, mixing parameters and pairing",
              "early_stopping": False, "resume_supported": False}
    if config["parameters"] != settings["parameters"]:
        raise RuntimeError("模型参数量与预定注意力结构不匹配")
    write_json(output / "config.json", config)
    shutil.copy2(Path(split["split_path"]), output / "split_indices.json")
    snapshot_sources(output, args.plan.resolve())
    print(f"Device: {device}; GPU: {config['gpu_name']}; Output: {output}", flush=True)
    print(f"group={args.group} augmentation={args.augmentation} schedule={args.schedule} seed={args.seed} epochs={epochs}", flush=True)
    if config["debug_subset"]:
        print("DEBUG SUBSET: metrics are not formal experimental results.", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = make_scheduler(optimizer, args.schedule, epochs)
    history, best_accuracy, best_epoch = [], -1.0, 0
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        lr_used = optimizer.param_groups[0]["lr"]
        train_loader.generator.manual_seed(derived_seed(args.seed, epoch, "loader"))
        val_loader.generator.manual_seed(derived_seed(args.seed, epoch, "validation-loader"))
        rng = np.random.default_rng(derived_seed(args.seed, epoch, "batch-parameters"))
        generator = torch.Generator().manual_seed(derived_seed(args.seed, epoch, "batch-pairing"))
        # num_workers=0时图像增强消耗主进程CPU RNG；隔离它与模型状态。
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(derived_seed(args.seed, epoch, "image-transforms"))
            train_metrics = train_one_epoch(model, train_loader, optimizer, device, args.augmentation, rng, generator, max_train_batches)
        val_metrics = evaluate(model, val_loader, device, max_val_batches)
        if epoch == 1 and weights_fingerprint(model) == initial_hash:
            raise RuntimeError("训练后参数未改变")
        # 验证以后才推进调度器；lr_next属于下一轮，不是本轮lr。
        step_scheduler(scheduler, args.schedule, val_metrics["accuracy"])
        lr_next = optimizer.param_groups[0]["lr"]
        seconds = time.perf_counter() - started
        history.append({"epoch": epoch, "train_loss": train_metrics["loss"],
                        "train_mixed_accuracy": train_metrics["mixed_accuracy"], "train_accuracy": train_metrics["mixed_accuracy"],
                        "val_loss": val_metrics["loss"], "val_accuracy": val_metrics["accuracy"],
                        "train_samples": train_metrics["samples"], "val_samples": val_metrics["samples"],
                        "lr_used": lr_used, "lr": lr_used, "lr_next": lr_next, "seconds": seconds,
                        "mixed_batches": train_metrics["mixed_batches"]})
        for metric in ("cat_recall", "dog_recall", "cat_f1", "dog_f1", "cat_dog_mean_recall", "cat_dog_mean_f1", "cat_dog_confusion_rate", "cat_support", "dog_support", "cat_to_dog", "dog_to_cat"):
            history[-1]["val_" + metric] = val_metrics[metric]
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy, best_epoch = val_metrics["accuracy"], epoch
            checkpoint = {"model_state_dict": model.state_dict(), "epoch": epoch,
                          "val_accuracy": best_accuracy, "val_loss": val_metrics["loss"],
                          "classes": classes, "config": config}
            temporary = output / "best_model.pt.tmp"
            torch.save(checkpoint, temporary); temporary.replace(output / "best_model.pt")
        save_history(history, output)
        print(f"Epoch {epoch:02d}/{epochs} | train objective={train_metrics['loss']:.4f} "
              f"weighted agreement={train_metrics['mixed_accuracy']:.2%} | val CE={val_metrics['loss']:.4f} "
              f"acc={val_metrics['accuracy']:.2%} | lr={lr_used:.6g} next={lr_next:.6g} | {seconds:.1f}s", flush=True)
    if not config["debug_subset"] and any(r["train_samples"] != 45000 or r["val_samples"] != 5000 for r in history):
        raise RuntimeError("正式实验每轮必须完整处理45000/5000训练／验证样本")
    torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler else None, "epoch": epochs,
                "config": config, "resume_supported": False}, output / "last_checkpoint.pt")
    checkpoint = torch.load(output / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    selected_val = evaluate(model, val_loader, device, max_val_batches)
    if abs(selected_val["accuracy"] - checkpoint["val_accuracy"]) > 1e-12 or abs(selected_val["loss"] - checkpoint["val_loss"]) > 1e-5:
        raise RuntimeError("重新加载最佳权重后的验证指标不匹配")
    clean_loader = get_clean_train_loader(train_loader, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    clean_loader = epoch_loader(clean_loader, shuffle=False)
    clean_train = evaluate(model, clean_loader, device, max_train_batches)
    result = {"schema_version": 1, "status": "completed", "group": args.group, "augmentation": args.augmentation, "schedule": args.schedule,
              "training_seed": args.seed, "debug_subset": config["debug_subset"],
              "epochs_completed": len(history), "epochs_requested": epochs, "best_epoch": best_epoch,
              "val_accuracy": checkpoint["val_accuracy"], "val_loss": checkpoint["val_loss"],
              "verified_val_accuracy": selected_val["accuracy"], "verified_val_loss": selected_val["loss"],
              "clean_train_accuracy": clean_train["accuracy"], "clean_train_loss": clean_train["loss"],
              "clean_train_samples": clean_train["samples"], "train_samples": history[-1]["train_samples"],
              "val_samples": selected_val["samples"], "parameters": config["parameters"],
              "initial_weights_sha256": initial_hash, "source_sha256": config["source_sha256"],
              "shared_initial_weights_sha256": shared_initial_hash, "attention_initial_weights_sha256": attention_initial_hash,
              "protocol_sha256": protocol_hash, "split_sha256": config["split_sha256"],
              "checkpoint_sha256": sha256_file(output / "best_model.pt"),
              "training_validation_seconds": math.fsum(r["seconds"] for r in history),
              "end_to_end_seconds": time.perf_counter() - wall_start,
              "early_stopping": False, "resume_supported": False}
    for metric in ("cat_recall", "dog_recall", "cat_f1", "dog_f1", "cat_dog_mean_recall", "cat_dog_mean_f1", "cat_dog_confusion_rate", "cat_support", "dog_support", "cat_to_dog", "dog_to_cat"):
        result["selected_val_" + metric] = selected_val[metric]
    write_json(output / "selected_validation_metrics.json", selected_val)
    with (output / "selected_val_per_class.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected_val["per_class"][0]))
        writer.writeheader(); writer.writerows(selected_val["per_class"])
    save_curves(history, output)
    write_json(output / "result.json", result)
    print(f"Completed: best epoch={best_epoch}; validation accuracy={result['val_accuracy']:.2%}; "
          f"CE={result['val_loss']:.4f}; clean train accuracy={result['clean_train_accuracy']:.2%}", flush=True)


if __name__ == "__main__":
    main()
