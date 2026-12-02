"""Final test of the frozen attention candidate and same-study M00 reference."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import time
import traceback
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from attention_model import build_model
from protocol import ROOT, GROUPS, SEEDS, read_plan, source_fingerprint, sha256_file, write_json
from prepare_final_test import validate_frozen_model_set, canonical_hash
from evaluation_utils import CLASSES, metrics_from_confusion, select_error_indices, sample_grid, markdown_table, render_html
from metrics import classification_metrics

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
    metrics = classification_metrics(cm)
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


def cat_dog_metrics(confusion):
    """以完整十分类预测计算猫狗指标；分母为两类真实样本数。"""
    result = classification_metrics(confusion)
    keys = ("cat_recall", "dog_recall", "cat_f1", "dog_f1", "cat_dog_mean_recall", "cat_dog_mean_f1",
            "cat_dog_confusion_rate", "cat_support", "dog_support", "cat_to_dog", "dog_to_cat")
    return {key: result[key] for key in keys}


def load_frozen_models(study):
    """验证全部12次选模证据及检查点，返回前不会实例化测试集。"""
    from run_attention import read_environment
    study = Path(study).resolve()
    frozen_path = study / "frozen_final_model_set.json"
    frozen = validate_frozen_model_set(json.loads(frozen_path.read_text(encoding="utf-8")))
    if frozen["study_source_sha256"] != source_fingerprint() or frozen["protocol_sha256"] != read_plan()[1]:
        raise ValueError("当前训练源码／协议与已冻结研究不同")
    environment = read_environment(study, frozen["study_source_sha256"], frozen["protocol_sha256"], smoke=False)
    if environment is None or canonical_hash(environment) != frozen["environment_sha256"]:
        raise ValueError("研究环境与冻结模型集合不一致")
    for evidence in frozen["selection_evidence"]:
        directory = (study / evidence["attempt"]).resolve()
        if not directory.is_relative_to(study):
            raise ValueError("证据路径越过研究目录")
        for filename, key in (("config.json", "config_sha256"), ("result.json", "result_sha256"), ("history.csv", "history_sha256"), ("best_model.pt", "checkpoint_sha256")):
            if sha256_file(directory / filename) != evidence[key]:
                raise ValueError("选模证据在冻结后发生改变：" + filename)
    models = []
    for record in frozen["models"]:
        path = (study / record["checkpoint"]).resolve()
        if not path.is_relative_to(study) or sha256_file(path) != record["checkpoint_sha256"]:
            raise ValueError("检查点路径或哈希无效")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config_path = path.parent / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if sha256_file(config_path) != record["config_sha256"] or checkpoint["config"] != config:
            raise ValueError("检查点配置与冻结证据不同")
        if checkpoint["classes"] != CLASSES or checkpoint["epoch"] != record["best_epoch"] or checkpoint["val_accuracy"] != record["validation_accuracy"] or checkpoint["val_loss"] != record["validation_loss"]:
            raise ValueError("检查点选中元数据不匹配")
        if (config.get("group"), config.get("training_seed")) != (record["group"], record["training_seed"]) or config.get("debug_subset") is not False:
            raise ValueError("检查点组别、种子或正式标记不匹配")
        if config.get("source_sha256") != frozen["study_source_sha256"] or config.get("protocol_sha256") != frozen["protocol_sha256"]:
            raise ValueError("检查点源码／协议与研究不符")
        model = build_model(record["group"], record["training_seed"])
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        models.append((record, model))
    return frozen_path, frozen, models


def make_report(output, frozen, rows, class_rows, stored, testset):
    groups = []
    metrics = ("test_accuracy", "test_cross_entropy", "macro_f1", "cat_recall", "dog_recall", "cat_f1", "dog_f1", "cat_dog_mean_recall", "cat_dog_mean_f1", "cat_dog_confusion_rate")
    for role in ("reference", "candidate"):
        selected = [r for r in rows if r["role"] == role]
        if len(selected) != 3 or {r["seed"] for r in selected} != set(SEEDS):
            raise ValueError("每个角色必须有完整三个种子的结果")
        group = {"role": role, "group": selected[0]["group"], "n": 3}
        for metric in metrics:
            group[metric + "_mean"] = statistics.mean(r[metric] for r in selected)
            group[metric + "_sd"] = statistics.stdev(r[metric] for r in selected)
        groups.append(group)
    paired = []
    for seed in SEEDS:
        reference = next(r for r in rows if r["role"] == "reference" and r["seed"] == seed)
        candidate = next(r for r in rows if r["role"] == "candidate" and r["seed"] == seed)
        paired.append({"seed": seed, "reference_accuracy": reference["test_accuracy"], "candidate_accuracy": candidate["test_accuracy"],
                       "gain_pp": 100 * (candidate["test_accuracy"] - reference["test_accuracy"]),
                       "cat_dog_mean_recall_gain_pp": 100 * (candidate["cat_dog_mean_recall"] - reference["cat_dog_mean_recall"]),
                       "cat_dog_confusion_reduction_pp": 100 * (reference["cat_dog_confusion_rate"] - candidate["cat_dog_confusion_rate"])})
    write_csv(output / "runs.csv", rows); write_csv(output / "groups.csv", groups)
    write_csv(output / "per_class.csv", class_rows); write_csv(output / "paired.csv", paired)
    figures = output / "figures"; figures.mkdir(exist_ok=True)
    for role, (labels, predictions, probs, cm) in stored.items():
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
        for ax, values, title in ((axes[0], cm, "Counts"), (axes[1], cm / cm.sum(axis=1, keepdims=True), "Row-normalized")):
            ax.imshow(values, cmap="Blues")
            for i in range(10):
                for j in range(10):
                    label = str(values[i,j]) if title == "Counts" else f"{values[i,j]:.1%}"
                    ax.text(j, i, label, ha="center", va="center", fontsize=7, color="white" if values[i,j] > values.max()/2 else "black")
            ax.set_xticks(range(10), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(10), CLASSES)
            ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
        fig.suptitle(f"{role}: {frozen[role]['group']} seed42"); fig.tight_layout(); fig.savefig(figures / f"confusion_{role}.png", dpi=170); plt.close(fig)
        for mode in ("first", "high_confidence"):
            indices = select_error_indices(labels, predictions, probs.max(axis=1), mode=mode)
            write_json(output / f"errors_{role}_{mode}_indices.json", indices)
            sample_grid(testset.data, labels, predictions, probs.max(axis=1), indices, figures / f"errors_{role}_{mode}.png", f"{role}: {frozen[role]['group']} seed42 {mode} errors")
    summary = {"status": "completed", "models_evaluated": len(frozen["models"]), "logical_role_results": len(rows),
               "groups": groups, "paired": paired, "mean_gain_pp": statistics.mean(r["gain_pp"] for r in paired),
               "sample_sd_gain_pp": statistics.stdev(r["gain_pp"] for r in paired), "submission_seed": 42,
               "model_set_sha256": frozen["model_set_sha256"], "exploratory_after_original_tests": True, "no_test_driven_retuning": True}
    write_json(output / "summary.json", summary)
    table = markdown_table(["角色", "组别", "测试准确率均值±样本SD（%）", "测试CE均值", "猫狗平均Recall（%）", "猫狗相互混淆率（%）"],
                          [[r["role"], r["group"], f"{100*r['test_accuracy_mean']:.2f} ± {100*r['test_accuracy_sd']:.2f}", f"{r['test_cross_entropy_mean']:.4f}",
                            f"{100*r['cat_dog_mean_recall_mean']:.2f}", f"{100*r['cat_dog_confusion_rate_mean']:.2f}"] for r in groups])
    per_run = markdown_table(["角色", "组别", "种子", "验证选中轮次", "测试准确率（%）", "cat Recall（%）", "dog Recall（%）", "猫狗混淆率（%）"],
                            [[r["role"],r["group"],r["seed"],r["best_validation_epoch"],f"{100*r['test_accuracy']:.2f}",f"{100*r['cat_recall']:.2f}",f"{100*r['dog_recall']:.2f}",f"{100*r['cat_dog_confusion_rate']:.2f}"] for r in rows])
    md = f"# 注意力实验最终测试\n\n全部12次正式实验完成后，仅按验证准确率均值、同检查点CE、参数量及预定组顺序冻结候选。猫狗指标是次指标，不用于事后改选。原测试集此前已查看，本轮属于探索性追加评价。\n\n{table}\n\n{per_run}\n\n同种子整体准确率平均提升{summary['mean_gain_pp']:+.2f}个百分点，样本SD {summary['sample_sd_gain_pp']:.2f}个百分点。共享同一固定划分的3个种子不构成统计显著性证明。若M00胜出，则相同三个检查点只推理一次，两个逻辑角色均据同一预测报告。单模型始终固定seed42。\n\n猫狗相互混淆率=(cat→dog+dog→cat)/(真实cat数+真实dog数)，预测仍是十分类。该比率下降也可能源于错误转移到其他类别，应联合Recall/F1和完整混淆矩阵判断。每类accuracy等于Recall，详见per_class.csv；完整10类logits、Softmax概率和逐张预测保留。\n\n"
    for role in ("reference", "candidate"):
        md += f"![{role}混淆矩阵](figures/confusion_{role}.png)\n\n![{role}按索引前16个错误](figures/errors_{role}_first.png)\n\n![{role}最高置信度错误](figures/errors_{role}_high_confidence.png)\n\n"
    md += "误分样例规则在推理前固定；置信度相同按索引排序。Softmax分数不等于经校准正确概率。该结果评价本次注意力模块与训练配方的整体作用，未设参数匹配的普通模块对照，因此不单凭分数或热图证明注意力机制的因果解释。\n"
    (output / "report.md").write_text(md, encoding="utf-8")
    (output / "report.html").write_text(render_html(md), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=ROOT / "outputs/attention")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.cpu_threads < 1 or args.batch_size < 1:
        parser.error("cpu-threads与batch-size必须为正数")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.cpu_threads); torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求CUDA但本环境不可用")
    study = args.study_root.resolve()
    frozen_path, frozen, models = load_frozen_models(study)
    output = args.output_dir.resolve() if args.output_dir else study / "final_test"
    output.mkdir(parents=True, exist_ok=False)
    data_root = args.data_dir.resolve()
    input_hashes = {n: sha256_file(data_root / "cifar-10-batches-py" / n) for n in ("test_batch", "batches.meta")}
    write_json(output / "evaluation_protocol.json", {"frozen_model_set": frozen, "model_set_file_sha256": sha256_file(frozen_path), "test_file_sha256": input_hashes,
               "device": args.device, "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__), "cpu_threads": args.cpu_threads,
               "batch_size": args.batch_size, "script_sha256": sha256_file(Path(__file__)), "preprocessing": "ToTensor then Normalize RGB mean/std 0.5; no augmentation",
               "error_rule": "seed42 first16 errors by official index and highest16 softmax confidence; ties by index"})
    completed = 0
    write_json(output / "status.json", {"status": "frozen_before_test_inference", "completed_models": completed})
    try:
        testset = datasets.CIFAR10(root=data_root, train=False, download=False, transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.5,)*3,(.5,)*3)]))
        if len(testset) != 10000 or testset.classes != CLASSES:
            raise ValueError("官方测试集大小／类别不匹配")
        loader = DataLoader(testset, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0)
        rows, class_rows, stored = [], [], {}
        for record, model in models:
            group, seed = record["group"], record["training_seed"]
            print(f"Test {group}/seed{seed} ({completed+1}/{len(models)})", flush=True)
            metric, labels, predictions, probs, cm, logits = infer(model, loader, torch.device(args.device))
            if not np.array_equal(labels, testset.targets) or not np.all(cm.sum(axis=1) == 1000):
                raise ValueError("测试顺序／每类样本数不正确")
            metric.update(cat_dog_metrics(cm))
            folder = output / "models" / group / f"seed{seed}"; folder.mkdir(parents=True)
            save_predictions(folder, labels, predictions, probs, cm, logits)
            write_json(folder / "metrics.json", metric); write_csv(folder / "per_class.csv", metric["per_class"])
            for role in record["roles"]:
                rows.append({"role": role, "group": group, "seed": seed, "best_validation_epoch": record["best_epoch"],
                             "test_accuracy": metric["accuracy"], "test_cross_entropy": metric["cross_entropy"], "macro_f1": metric["macro_f1"],
                             "correct": metric["correct"], "samples": metric["samples"], **cat_dog_metrics(cm), "checkpoint_sha256": record["checkpoint_sha256"]})
                class_rows.extend({"role":role,"group":group,"seed":seed,**r} for r in metric["per_class"])
                if seed == 42:
                    stored[role] = (labels,predictions,probs,cm)
            completed += 1
            write_json(output / "status.json", {"status":"test_inference_running","completed_models":completed})
            print(f"  test accuracy={metric['accuracy']:.2%}, CE={metric['cross_entropy']:.4f}, cat/dog confusion={metric['cat_dog_confusion_rate']:.2%}", flush=True)
        make_report(output,frozen,rows,class_rows,stored,testset)
        if any(sha256_file(study / r["checkpoint"]) != r["checkpoint_sha256"] for r,_ in models):
            raise ValueError("模型输入在评估中改变")
        if any(sha256_file(data_root / "cifar-10-batches-py" / n) != digest for n,digest in input_hashes.items()):
            raise ValueError("测试数据在评估中改变")
        write_json(output / "status.json", {"status":"completed","completed_models":completed})
        print(output / "report.html", flush=True)
    except BaseException as error:
        write_json(output / "status.json", {"status":"failed","completed_models":completed,"error":str(error),"traceback":traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
