"""复核提交的单个seed42模型；不训练、不参与模型或种子选择。"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.extension.model import SimpleCNN

ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="仅校验权重与模拟输入，不加载测试集")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0 or args.threads < 1:
        parser.error("batch-size和threads必须为正数，num-workers不能为负")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("当前CUDA不可用")
    torch.set_num_threads(args.threads)
    meta = json.loads((ROOT / "model/metadata.json").read_text(encoding="utf-8"))
    path = ROOT / meta["checkpoint"]
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha != meta["checkpoint_sha256"]:
        raise RuntimeError("权重SHA256与提交登记不匹配")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    model = SimpleCNN()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    if args.check_only:
        with torch.inference_mode():
            logits = model(torch.zeros(2, 3, 32, 32, device=device))
        if logits.shape != (2, 10) or not torch.isfinite(logits).all():
            raise RuntimeError("模拟前向输出无效")
        print(f"Weight SHA256 OK; strict load OK; forward shape={tuple(logits.shape)}; no test data accessed")
        return
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((.5,)*3, (.5,)*3)])
    dataset = datasets.CIFAR10(root=str(args.data_dir), train=False, download=args.download, transform=transform)
    if len(dataset) != 10000 or list(dataset.classes) != list(classes):
        raise RuntimeError("测试集规模或类别顺序与提交模型不一致")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda")
    labels, predictions, confidences = [], [], []
    loss_sum = 0.0
    with torch.inference_mode():
        for images, target in loader:
            images, target = images.to(device), target.to(device)
            logits = model(images)
            loss_sum += F.cross_entropy(logits, target, reduction="sum").item()
            probability, prediction = logits.softmax(1).max(1)
            labels.extend(target.cpu().tolist())
            predictions.extend(prediction.cpu().tolist())
            confidences.extend(probability.cpu().tolist())
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    confusion = np.bincount(labels * 10 + predictions, minlength=100).reshape(10, 10)
    per_class = []
    for i, name in enumerate(classes):
        tp = int(confusion[i, i]); support = int(confusion[i].sum()); predicted = int(confusion[:, i].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append(dict(class_id=i, class_name=name, support=support, precision=precision,
                              recall=recall, class_accuracy=recall, f1=f1))
    metrics = dict(samples=len(labels), accuracy=float(np.mean(labels == predictions)),
                   cross_entropy=loss_sum/len(labels), macro_f1=float(np.mean([r["f1"] for r in per_class])),
                   checkpoint_sha256=actual_sha, seed=42, per_class=per_class)
    output = args.output_dir or ROOT / "evaluation_output" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "metrics.json", metrics)
    np.savetxt(output / "confusion_counts.csv", confusion, fmt="%d", delimiter=",")
    with (output / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream); writer.writerow(["official_test_index", "true_label", "predicted_label", "confidence"])
        writer.writerows(zip(range(len(labels)), labels.tolist(), predictions.tolist(), confidences))
    print(f"Test samples={len(labels)}; accuracy={metrics['accuracy']:.2%}; CE={metrics['cross_entropy']:.4f}; Macro-F1={metrics['macro_f1']:.4f}")
    print(f"Output: {output.resolve()}")


if __name__ == "__main__":
    main()
