"""????????????????????????????"""
import argparse
import json
import math
import csv
import os
from pathlib import Path
import statistics
import time
import traceback
import numpy as np
import torch
from torch.nn import functional as F
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import SimpleCNN
from protocol import ROOT, sha256_file, write_json, source_fingerprint, read_plan
from prepare_final_test import validate_frozen_model_set
from evaluation_utils import CLASSES, metrics_from_confusion, select_error_indices, sample_grid, markdown_table, render_html

def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("CSV需要至少一行记录")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def infer(model, loader, device):
    """只前向传播；sum CE后按样本数平均，确保最后小批次权重正确。"""
    model.to(device).eval()
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    targets, probabilities, predictions, saved_logits, losses = [], [], [], [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for batch, (images, labels) in enumerate(loader, start=1):
            logits = model(images.to(device))
            if logits.shape != (len(labels), 10) or not torch.isfinite(logits).all():
                raise ValueError("模型输出维度或有限性检查失败")
            losses.append(F.cross_entropy(logits, labels.to(device), reduction="sum").item())
            probabilities.append(logits.softmax(dim=1).cpu().numpy())
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            saved_logits.append(logits.cpu().numpy())
            targets.append(labels.numpy())
            if batch % 10 == 0 or batch == len(loader):
                print(f"  test batches {batch}/{len(loader)}", flush=True)
    seconds = time.perf_counter() - start
    model.cpu()
    if any(not torch.equal(before[k], v.cpu()) for k, v in model.state_dict().items()):
        raise RuntimeError("评估期间模型参数发生改变")
    labels, probs = np.concatenate(targets), np.concatenate(probabilities)
    if len(labels) != 10000 or probs.shape != (10000, 10) or not np.allclose(probs.sum(axis=1), 1, atol=1e-6):
        raise ValueError("测试必须完整覆盖10000张图片，且概率归一化")
    predictions = np.concatenate(predictions)
    cm = np.bincount(10 * labels + predictions, minlength=100).reshape(10, 10)
    metrics = metrics_from_confusion(cm, CLASSES)
    metrics.update({"cross_entropy": math.fsum(losses) / len(labels), "inference_seconds": seconds,
                    "parameters_unchanged": True})
    return metrics, labels, predictions, probs, cm, np.concatenate(saved_logits)

def save_predictions(directory, labels, predictions, probabilities, confusion, logits):
    np.savez_compressed(directory / "predictions.npz", targets=labels, predictions=predictions, probabilities=probabilities, logits=logits)
    write_csv(directory / "predictions.csv", ({"test_index": i, "true_id": int(y), "true_class": CLASSES[y],
              "predicted_id": int(p), "predicted_class": CLASSES[p], "correct": bool(y == p),
              "confidence": float(probabilities[i, p]), "true_class_probability": float(probabilities[i, y])}
              for i, (y, p) in enumerate(zip(labels, predictions))))
    write_csv(directory / "confusion_counts.csv", [{"true_class": name, **{label: int(confusion[i, j]) for j, label in enumerate(CLASSES)}} for i, name in enumerate(CLASSES)])
    normalized = confusion / confusion.sum(axis=1, keepdims=True)
    write_csv(directory / "confusion_row_normalized.csv", [{"true_class": name, **{label: float(normalized[i, j]) for j, label in enumerate(CLASSES)}} for i, name in enumerate(CLASSES)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=ROOT / "outputs/extension")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or args.cpu_threads < 1:
        parser.error("batch-size和cpu-threads须为正数")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.cpu_threads)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA不可用")
    study = args.study_root.resolve()
    frozen_path = study / "frozen_final_model_set.json"
    frozen = validate_frozen_model_set(json.loads(frozen_path.read_text(encoding="utf-8")))
    original_hash = frozen["model_set_sha256"]
    if frozen["study_source_sha256"] != source_fingerprint() or frozen["protocol_sha256"] != read_plan()[1]:
        raise ValueError("当前训练协议／源码与已冻结研究不一致")
    for stage in (1, 2):
        if sha256_file(study / f"selection_stage{stage}.json") != frozen[f"selection_stage{stage}_sha256"]:
            raise ValueError("阶段选择与最终冻结时不同")
    models = []
    for record in frozen["models"]:
        path = (study / record["checkpoint"]).resolve()
        if not path.is_relative_to(study) or sha256_file(path) != record["checkpoint_sha256"]:
            raise ValueError("检查点路径或哈希不正确")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        config_path = path.parent / "config.json"
        if sha256_file(config_path) != record["config_sha256"] or config != json.loads(config_path.read_text(encoding="utf-8")):
            raise ValueError("检查点配置与冻结配置证据不匹配")
        if checkpoint["classes"] != CLASSES or checkpoint["epoch"] != record["best_epoch"] or checkpoint["val_accuracy"] != record["validation_accuracy"] or checkpoint["val_loss"] != record["validation_loss"]:
            raise ValueError("检查点元数据与冻结清单不匹配")
        if (config["augmentation"], config["schedule"], config["training_seed"]) != (record["augmentation"], record["schedule"], record["training_seed"]) or config["debug_subset"]:
            raise ValueError("检查点配置与模型集合不匹配")
        model = SimpleCNN(dropout=0.0)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        models.append((record, model))
    expected_role_seeds = {(role, seed) for role in ("reference", "candidate") for seed in (42, 43, 44)}
    if {(role, r["training_seed"]) for r, _ in models for role in r["roles"]} != expected_role_seeds or len(models) not in (3, 6):
        raise ValueError("最终集合必须覆盖基准／候选各三个种子，重复模型只运行一次")
    output = args.output_dir.resolve() if args.output_dir else study / "final_test"
    output.mkdir(parents=True, exist_ok=False)
    data_root = args.data_dir.resolve()
    input_hashes = {name: sha256_file(data_root / "cifar-10-batches-py" / name) for name in ("test_batch", "batches.meta")}
    evaluation_protocol = {"model_set": frozen, "model_set_file_sha256": sha256_file(frozen_path), "test_file_sha256": input_hashes,
                           "device": args.device, "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
                           "batch_size": args.batch_size, "cpu_threads": args.cpu_threads, "script_sha256": sha256_file(Path(__file__)),
                           "preprocessing": "ToTensor then Normalize RGB mean/std 0.5; no augmentation",
                           "error_rule": "seed42 first16 errors by official index and highest16 softmax confidence, ties by index"}
    write_json(output / "evaluation_protocol.json", evaluation_protocol)
    write_json(output / "status.json", {"status": "frozen_before_test_inference", "completed_models": 0})
    completed = 0
    try:
        testset = datasets.CIFAR10(root=data_root, train=False, download=False,
                    transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize((.5,) * 3, (.5,) * 3)]))
        if len(testset) != 10000 or testset.classes != CLASSES:
            raise ValueError("测试集大小／类别不匹配")
        loader = DataLoader(testset, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0)
        rows, class_rows, stored = [], [], {}
        figures = output / "figures"; figures.mkdir()
        for record, model in models:
            a, s, seed = record["augmentation"], record["schedule"], record["training_seed"]
            print(f"Test {a}/{s}/seed{seed} ({completed+1}/{len(models)})", flush=True)
            metrics, labels, predictions, probs, confusion, logits = infer(model, loader, torch.device(args.device))
            if not np.array_equal(labels, testset.targets):
                raise ValueError("测试顺序错误")
            directory = output / "models" / a / s / f"seed{seed}"; directory.mkdir(parents=True)
            write_json(directory / "metrics.json", metrics)
            save_predictions(directory, labels, predictions, probs, confusion, logits)
            write_csv(directory / "per_class.csv", metrics["per_class"])
            for role in record["roles"]:
                rows.append({"role": role, "augmentation": a, "schedule": s, "seed": seed, "best_validation_epoch": record["best_epoch"],
                             "test_accuracy": metrics["accuracy"], "test_cross_entropy": metrics["cross_entropy"], "macro_f1": metrics["macro_f1"],
                             "correct": metrics["correct"], "samples": metrics["samples"], "checkpoint_sha256": record["checkpoint_sha256"]})
                class_rows.extend({"role": role, "seed": seed, **r} for r in metrics["per_class"])
                if seed == 42:
                    stored[role] = (labels, predictions, probs, confusion)
            completed += 1
            write_json(output / "status.json", {"status": "test_inference_running", "completed_models": completed})
            print(f"  test accuracy={metrics['accuracy']:.2%}, CE={metrics['cross_entropy']:.4f}", flush=True)
        groups = []
        for role in ("reference", "candidate"):
            selected = [r for r in rows if r["role"] == role]
            group = {"role": role, "augmentation": selected[0]["augmentation"], "schedule": selected[0]["schedule"], "n": 3}
            for metric in ("test_accuracy", "test_cross_entropy", "macro_f1"):
                group[metric + "_mean"] = statistics.mean(r[metric] for r in selected)
                group[metric + "_sd"] = statistics.stdev(r[metric] for r in selected)
            groups.append(group)
        paired = [{"seed": seed, "reference_accuracy": next(r["test_accuracy"] for r in rows if r["role"] == "reference" and r["seed"] == seed),
                   "candidate_accuracy": next(r["test_accuracy"] for r in rows if r["role"] == "candidate" and r["seed"] == seed)} for seed in (42, 43, 44)]
        for r in paired:
            r["gain_pp"] = 100 * (r["candidate_accuracy"] - r["reference_accuracy"])
        write_csv(output / "runs.csv", rows); write_csv(output / "groups.csv", groups)
        write_csv(output / "per_class.csv", class_rows); write_csv(output / "paired.csv", paired)
        for role, (labels, predictions, probs, cm) in stored.items():
            fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
            for ax, values, title in ((axes[0], cm, "Counts"), (axes[1], cm / 1000, "Row-normalized")):
                ax.imshow(values, cmap="Blues")
                for i in range(10):
                    for j in range(10):
                        text = str(values[i, j]) if title == "Counts" else f"{values[i,j]:.1%}"
                        ax.text(j, i, text, ha="center", va="center", fontsize=7, color="white" if values[i,j] > values.max() / 2 else "black")
                ax.set_xticks(range(10), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(10), CLASSES)
                ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
            fig.suptitle(f"{role} seed42"); fig.tight_layout(); fig.savefig(figures / f"confusion_{role}.png", dpi=170); plt.close(fig)
            for mode in ("first", "high_confidence"):
                indices = select_error_indices(labels, predictions, probs.max(axis=1), mode=mode)
                write_json(output / f"errors_{role}_{mode}_indices.json", indices)
                sample_grid(testset.data, labels, predictions, probs.max(axis=1), indices, figures / f"errors_{role}_{mode}.png", f"{role} seed42: {mode} errors")
        summary = {"status": "completed", "exploratory_after_original_core_test": True, "models_evaluated": completed, "groups": groups,
                   "paired": paired, "mean_gain_pp": statistics.mean(r["gain_pp"] for r in paired),
                   "sample_sd_gain_pp": statistics.stdev(r["gain_pp"] for r in paired), "submission_seed": 42, "model_set_sha256": original_hash}
        table = markdown_table(["角色", "增强", "调度", "三种子测试准确率均值±样本SD（%）", "测试CE均值"],
                    [[r["role"], r["augmentation"], r["schedule"], f"{100*r['test_accuracy_mean']:.2f} ± {100*r['test_accuracy_sd']:.2f}", f"{r['test_cross_entropy_mean']:.4f}"] for r in groups])
        run_table = markdown_table(["角色", "种子", "最佳验证轮次", "测试准确率（%）", "测试CE"],
                    [[r["role"], r["seed"], r["best_validation_epoch"], f"{100*r['test_accuracy']:.2f}", f"{r['test_cross_entropy']:.4f}"] for r in rows])
        md = f"# 扩展实验最终测试\n\n候选和基准在本次追加测试前冻结；原核心测试集此前已查看，因此本结果属于探索性扩展的追加评价。\n\n{table}\n\n{run_table}\n\n同种子平均提升{summary['mean_gain_pp']:+.2f}个百分点，样本SD为{summary['sample_sd_gain_pp']:.2f}个百分点。三种子仅衡量固定划分下训练波动。单模型仍预定seed42，不能按测试成绩重选种子。\n\n基准为本批80轮base/constant，与旧40轮G100的跨批比较仅作历史参考。每类accuracy等于recall；per_class.csv包括每种子每类Precision、Recall和F1。\n\n"
        for role in ("reference", "candidate"):
            md += f"![{role}混淆矩阵](figures/confusion_{role}.png)\n\n![{role}前16个错误](figures/errors_{role}_first.png)\n\n![{role}最高置信度错误](figures/errors_{role}_high_confidence.png)\n\n"
        md += "图中T为真实标签，P为预测标签，分数为Softmax最大值，并非经过校准的正确概率。逐张预测、10类logits和概率已保存；未进行测试驱动调参或重选。\n"
        write_json(output / "summary.json", summary)
        (output / "report.md").write_text(md, encoding="utf-8")
        (output / "report.html").write_text(render_html(md), encoding="utf-8")
        assert all(sha256_file(study / r["checkpoint"]) == r["checkpoint_sha256"] for r, _ in models)
        assert all(sha256_file(data_root / "cifar-10-batches-py" / name) == digest for name, digest in input_hashes.items())
        write_json(output / "status.json", {"status": "completed", "completed_models": completed})
        print(output / "report.html", flush=True)
    except BaseException as error:
        write_json(output / "status.json", {"status": "failed", "completed_models": completed, "error": str(error), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
