"""实验3第四步：训练基础 CNN，记录曲线，并按验证准确率保存最佳模型。"""

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import matplotlib

# 云端终端没有图形桌面，直接把图保存成文件。
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torchvision

from data import get_clean_train_loader, get_data_loaders, get_split_metadata
from model import SimpleCNN


def set_seed(seed):
    """固定随机种子；不同设备或软件版本仍可能存在数值差异。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_one_epoch(model, loader, criterion, optimizer, device, max_batches=None):
    """遍历训练数据；每批执行前向计算、反向传播和参数更新。"""
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    non_blocking = device.type == "cuda"

    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)

        optimizer.zero_grad(set_to_none=True)  # 清除上一批的梯度。
        logits = model(images)                # 前向传播：得到10个类别分数。
        loss = criterion(logits, labels)       # 比较预测分数与真实类别。
        if not torch.isfinite(loss):
            raise RuntimeError("训练损失出现 NaN 或 Inf，停止并保留日志。")
        loss.backward()                       # 反向传播：计算各参数的梯度。
        optimizer.step()                      # 根据梯度更新参数。

        batch_size = labels.size(0)
        # loss 是本批的平均值，先乘样本数，避免最后一个小批次权重过大。
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("训练数据为空，无法计算指标。")
    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "samples": total_samples,
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device, max_batches=None):
    """验证时只计算指标，不记录梯度，也不更新参数。"""
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    non_blocking = device.type == "cuda"

    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)
        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("验证数据为空，无法计算指标。")
    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "samples": total_samples,
    }


def save_history(history, output_dir):
    """每轮保存一次表格和曲线，方便下载后写实验报告。"""
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for phase in ("train", "val"):
        axes[0].plot(epochs, [row[f"{phase}_loss"] for row in history], label=phase, marker=".")
        axes[1].plot(epochs, [100 * row[f"{phase}_accuracy"] for row in history], label=phase, marker=".")
    axes[0].set_title("Loss")
    axes[0].set_ylabel("Cross entropy")
    axes[1].set_title("Accuracy")
    axes[1].set_ylabel("Accuracy (%)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("必须为正整数")
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=positive_int, default=20)
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42, help="固定划分种子，与训练 --seed 独立")
    parser.add_argument("--split-file", type=Path, help="持久保存的训练/验证划分索引")
    parser.add_argument("--augment", action="store_true", help="仅训练集使用随机裁剪和翻转")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--group", default="standalone", help="核心实验组号，如 G111")
    parser.add_argument("--protocol-sha256", default="", help="队列传入的实验协议哈希")
    parser.add_argument("--protocol-file", type=Path, help="队列使用的计划文件，用于保存源码快照")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, help="本次运行的新目录；默认自动生成时间戳目录")
    parser.add_argument("--max-train-batches", type=positive_int, help="仅调试：限制每轮训练批次数")
    parser.add_argument("--max-val-batches", type=positive_int, help="仅调试：限制每轮验证批次数")
    args = parser.parse_args()
    if args.lr <= 0 or not np.isfinite(args.lr):
        parser.error("--lr 必须为有限的正数")
    if args.num_workers < 0:
        parser.error("--num-workers 不能小于0")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed 必须位于 [0, 2**32) 范围内")
    if not 0 <= args.split_seed < 2**32:
        parser.error("--split-seed 必须位于 [0, 2**32) 范围内")
    if not np.isfinite(args.dropout) or not 0 <= args.dropout < 1:
        parser.error("--dropout 必须位于 [0, 1) 范围内")
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay 必须为有限的非负数")
    return args



def write_json(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_fingerprint(project_dir):
    names = sorted(("train.py", "data.py", "model.py", "cifar_download.py"))
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8") + b"\0")
        digest.update((project_dir / name).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def initial_weights_fingerprint(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def main():
    args = parse_args()
    wall_started = time.perf_counter()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required but unavailable. Check the cloud GPU Python environment.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    set_seed(args.seed)
    project_dir = Path(__file__).resolve().parent
    protocol_file = (args.protocol_file or project_dir / "experiments" / "plan.json").resolve()
    protocol_hash = hashlib.sha256(protocol_file.read_bytes()).hexdigest() if protocol_file.is_file() else ""
    if args.protocol_sha256 and args.protocol_sha256 != protocol_hash:
        raise SystemExit("Protocol SHA256 mismatch. Use the unchanged plan supplied with this queue.")
    output_dir = (args.output_dir or project_dir / "outputs" / "baseline" /
                  datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if output_dir.exists():
        raise SystemExit(f"Output directory already exists; choose a new one: {output_dir}")
    output_dir.mkdir(parents=True)
    print(f"Device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
    print(f"Output: {output_dir}", flush=True)
    debug_subset = args.max_train_batches is not None or args.max_val_batches is not None
    if debug_subset:
        print("DEBUG SUBSET: these metrics are not formal experimental results.", flush=True)

    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({
        "output_dir": str(output_dir), "training_seed": args.seed,
        "requested_device": args.device, "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
        "debug_subset": debug_subset, "source_sha256": source_fingerprint(project_dir),
        "protocol_sha256": protocol_hash, "model": "SimpleCNN", "optimizer": "Adam",
        "loss": "CrossEntropyLoss", "train_samples": 45000, "val_samples": 5000,
        "normalize_mean": [0.5] * 3, "normalize_std": [0.5] * 3,
        "checkpoint_rule": "max validation accuracy; earliest exact tie",
    })
    write_json(output_dir / "config.json", config)
    snapshot = output_dir / "source"
    snapshot.mkdir()
    for name in ("train.py", "data.py", "model.py", "cifar_download.py", "run_core.py", "summarize_core.py"):
        if (project_dir / name).is_file():
            shutil.copy2(project_dir / name, snapshot / name)
    if protocol_file.is_file():
        shutil.copy2(protocol_file, snapshot / "plan.json")

    train_loader, val_loader, _unused_test_loader, classes = get_data_loaders(
        batch_size=args.batch_size, seed=args.seed, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", split_seed=args.split_seed,
        augment=args.augment, split_path=args.split_file, include_test=False,
    )
    split_metadata = get_split_metadata(train_loader)
    config.update(split_metadata)
    shutil.copy2(split_metadata["split_path"], output_dir / "split_indices.json")

    # Reset immediately before construction: loader setup cannot change initialization.
    set_seed(args.seed)
    model = SimpleCNN(num_classes=len(classes), dropout=args.dropout).to(device)
    config["initial_weights_sha256"] = initial_weights_fingerprint(model)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    config["parameters"] = parameters
    write_json(output_dir / "config.json", config)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f"Group={args.group} train_seed={args.seed} split_seed={args.split_seed} "
          f"augment={args.augment} dropout={args.dropout} weight_decay={args.weight_decay}", flush=True)
    print(f"Split SHA256: {config['split_sha256']}", flush=True)
    print(f"Training: {len(train_loader.dataset)}; validation: {len(val_loader.dataset)}; parameters: {parameters}", flush=True)
    history, best_accuracy, best_epoch = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, args.max_train_batches)
        val_metrics = evaluate(model, val_loader, criterion, device, args.max_val_batches)
        if not np.isfinite(val_metrics["loss"]):
            raise RuntimeError("Validation loss is not finite; this run is invalid.")
        elapsed = time.perf_counter() - started
        history.append({
            "epoch": epoch, "train_loss": train_metrics["loss"], "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"], "val_accuracy": val_metrics["accuracy"],
            "train_samples": train_metrics["samples"], "val_samples": val_metrics["samples"], "seconds": elapsed,
        })
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss={train_metrics['loss']:.4f} "
              f"acc={train_metrics['accuracy']:.2%} | val loss={val_metrics['loss']:.4f} "
              f"acc={val_metrics['accuracy']:.2%} | {elapsed:.1f}s", flush=True)
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy, best_epoch = val_metrics["accuracy"], epoch
            checkpoint = {
                "model_state_dict": model.state_dict(), "epoch": epoch,
                "val_accuracy": best_accuracy, "val_loss": val_metrics["loss"],
                "classes": classes, "config": config,
            }
            temporary = output_dir / "best_model.pt.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(output_dir / "best_model.pt")
            print(f"Saved best checkpoint: epoch {epoch}, validation accuracy {best_accuracy:.2%}", flush=True)
        save_history(history, output_dir)

    # Evaluate the SAME selected checkpoint in eval mode on fixed clean transforms.
    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    selected_val = evaluate(model, val_loader, criterion, device, args.max_val_batches)
    if abs(selected_val["accuracy"] - checkpoint["val_accuracy"]) > 1e-12:
        raise RuntimeError("Reloaded checkpoint accuracy does not match selection history.")
    if abs(selected_val["loss"] - checkpoint["val_loss"]) > 1e-5:
        raise RuntimeError("Reloaded checkpoint loss does not match selection history.")
    clean_loader = get_clean_train_loader(train_loader, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    clean_train = evaluate(model, clean_loader, criterion, device, args.max_train_batches)
    result = {
        "schema_version": 1, "status": "completed", "group": args.group,
        "training_seed": args.seed, "split_seed": args.split_seed,
        "split_sha256": config["split_sha256"], "protocol_sha256": protocol_hash,
        "source_sha256": config["source_sha256"], "initial_weights_sha256": config["initial_weights_sha256"],
        "debug_subset": debug_subset, "best_epoch": best_epoch,
        "val_accuracy": checkpoint["val_accuracy"], "val_loss": checkpoint["val_loss"],
        "verified_val_loss": selected_val["loss"],
        "clean_train_accuracy": clean_train["accuracy"], "clean_train_loss": clean_train["loss"],
        "train_samples": history[-1]["train_samples"], "val_samples": selected_val["samples"],
        "clean_train_samples": clean_train["samples"], "parameters": parameters,
        "epochs_completed": len(history), "epochs_requested": args.epochs,
        "training_validation_seconds": sum(row["seconds"] for row in history),
        "end_to_end_seconds": time.perf_counter() - wall_started,
    }
    write_json(output_dir / "result.json", result)
    print(f"Completed: best epoch={best_epoch}; validation accuracy={selected_val['accuracy']:.2%}; "
          f"validation CE={selected_val['loss']:.4f}; clean training accuracy={clean_train['accuracy']:.2%}", flush=True)
    print(f"Results saved to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
