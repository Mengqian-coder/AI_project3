"""Optional validation-only attention explanations; never changes model selection or training."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

from attention_model import build_model
from data import _validate_split
from evaluation_utils import CLASSES
from protocol import (ROOT, GROUPS, SEEDS, PARAMETERS, SPLIT_SHA256, read_plan,
                      sha256_file, source_fingerprint, write_json)
from run_attention import collect_records, read_environment, validate_record_cohort


EXPLANATION_NOTES = [
    "Validation examples only: official CIFAR-10 training set, fixed validation split.",
    "Samples are selected by true labels and original training indices, never by predictions or heatmaps.",
    "Grad-CAM is class-specific: each model explains the same true-class logit, even if misclassified.",
    "Channel/spatial gates are input-dependent reweighting masks, not class-specific Grad-CAM.",
    "Grad-CAM and spatial gates have a native 16x16 grid; interpolation to 32x32 adds no pixel-level evidence.",
    "Grad-CAM is independently normalized per image/model; heatmaps are descriptive, not causal proof.",
    "These seed42 single-model illustrations do not establish an attention mechanism's statistical benefit.",
    "The non-M00 explanation comparator is separate from the overall validation-selected submission candidate.",
]


def select_validation_indices(val_indices, targets, per_class=4, class_ids=(3, 5)):
    """Choose fixed, label-balanced official training indices without looking at predictions."""
    if type(per_class) is not int or per_class < 1:
        raise ValueError("per_class must be a positive integer")
    indices = list(val_indices)
    if any(type(i) is not int or not 0 <= i < len(targets) for i in indices) or len(set(indices)) != len(indices):
        raise ValueError("Validation indices must be distinct, in-range integers")
    selected = []
    for class_id in class_ids:
        candidates = sorted(i for i in indices if int(targets[i]) == class_id)
        if len(candidates) < per_class:
            raise ValueError(f"Not enough fixed validation examples for class {class_id}")
        selected.extend(candidates[:per_class])
    return selected


def select_comparison_groups(records):
    """Use the preregistered aggregate ranking, with a separate non-M00 comparator."""
    expected = {(group, seed) for group in GROUPS for seed in SEEDS}
    if set(records) != expected:
        raise ValueError("Attention visualization requires all 12 compatible completed records")
    scores = []
    for group in GROUPS:
        results = [records[group, seed]["result"] for seed in SEEDS]
        accuracy = float(np.mean([r["val_accuracy"] for r in results]))
        loss = float(np.mean([r["val_loss"] for r in results]))
        if not np.isfinite([accuracy, loss]).all() or not 0 <= accuracy <= 1 or loss < 0:
            raise ValueError("Invalid validation metrics")
        if any(r["parameters"] != PARAMETERS[group] for r in results):
            raise ValueError("Group parameter count differs from the frozen protocol")
        scores.append({"group": group, "mean_validation_accuracy": accuracy,
                       "mean_validation_ce": loss, "parameters": PARAMETERS[group]})
    scores.sort(key=lambda row: (-row["mean_validation_accuracy"], row["mean_validation_ce"],
                                 row["parameters"], GROUPS.index(row["group"])))
    return {"overall_validation_candidate": scores[0]["group"],
            "explanation_baseline": "M00",
            "explanation_attention_comparator": next(row["group"] for row in scores if row["group"] != "M00"),
            "single_model_seed": 42, "validation_group_ranking": scores,
            "selection_scope": "Explanation only; does not modify a frozen final-test candidate or evaluate test data"}


def preflight_study(output_root, smoke=False):
    _, plan_hash = read_plan()
    source_hash = source_fingerprint()
    environment = read_environment(output_root, source_hash, plan_hash, smoke)
    if environment is None:
        raise ValueError("Missing frozen study_environment.json")
    records, statuses = collect_records(output_root, plan_hash, source_hash, smoke, environment)
    expected = {(group, seed) for group in GROUPS for seed in SEEDS}
    if set(records) != expected:
        missing = [f"{group}/seed{seed}: {statuses.get((group, seed), 'missing')}"
                   for group, seed in sorted(expected - set(records))]
        raise ValueError("Requires all 12 compatible records: " + "; ".join(missing))
    validate_record_cohort(records)
    if any(record["result"]["split_sha256"] != SPLIT_SHA256 for record in records.values()):
        raise ValueError("Study uses a different validation split")
    return records, select_comparison_groups(records), {
        "protocol_sha256": plan_hash, "source_sha256": source_hash, "training_environment": environment}


def load_validation_data(data_dir, split_path=ROOT / "experiments/cifar10_split_seed42.json"):
    split = _validate_split(json.loads(Path(split_path).read_text(encoding="utf-8")), 42)
    if split["split_sha256"] != SPLIT_SHA256:
        raise ValueError("Split differs from the frozen protocol")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((.5,) * 3, (.5,) * 3)])
    # Explicit train=True is essential: explanations never instantiate the official test set.
    dataset = datasets.CIFAR10(root=str(data_dir), train=True, download=False, transform=transform)
    if len(dataset) != 50000 or dataset.classes != CLASSES or len(dataset.targets) != 50000:
        raise ValueError("Unexpected official CIFAR-10 training set")
    indices = select_validation_indices(split["val_indices"], dataset.targets)
    return dataset, indices, split


def load_explanation_model(record, group):
    path = Path(record["directory"]) / "best_model.pt"
    expected_sha = record["result"]["checkpoint_sha256"]
    if sha256_file(path) != expected_sha:
        raise ValueError("Checkpoint changed after study validation")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    result = record["result"]
    if checkpoint["config"] != record["config"] or checkpoint["classes"] != CLASSES:
        raise ValueError("Checkpoint configuration/classes mismatch")
    if (checkpoint["epoch"] != result["best_epoch"] or checkpoint["val_accuracy"] != result["val_accuracy"]
            or checkpoint["val_loss"] != result["val_loss"]):
        raise ValueError("Checkpoint validation selection mismatch")
    model = build_model(group, 42)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, path, expected_sha


def gradcam_for_target(model, image, target):
    """Explain one true-class logit at the pre-attention ReLU; never update weights."""
    if image.shape != (3, 32, 32) or type(target) is not int or not 0 <= target < 10:
        raise ValueError("Expected one [3,32,32] image and a true class ID in [0,10)")
    was_training = model.training
    try:
        model.eval()
        device = next(model.parameters()).device
        with torch.enable_grad():
            inputs = image.detach().clone().unsqueeze(0).to(device).requires_grad_(True)
            outputs = model.forward_with_attention(inputs)
            features = outputs["features_pre_attention"]
            if features.shape != (1, 64, 16, 16):
                raise ValueError("Grad-CAM target layer must have shape [1,64,16,16]")
            features.retain_grad()
            logits = outputs["logits"]
            gradient = torch.autograd.grad(logits[0, target], features)[0]
            raw_cam = (gradient.mean(dim=(2, 3), keepdim=True) * features).sum(dim=1, keepdim=True).relu()
            low, high = raw_cam.amin(), raw_cam.amax()
            span = high - low
            cam = (raw_cam - low) / span.clamp_min(torch.finfo(raw_cam.dtype).eps)
            if span <= torch.finfo(raw_cam.dtype).eps:
                cam = torch.zeros_like(raw_cam)
            enlarged = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
            probabilities = logits.softmax(dim=1)
            prediction = int(probabilities.argmax(dim=1).item())
            weights = {}
            for name in ("channel_weights", "spatial_weights"):
                value = outputs[name]
                shape = (64,) if name == "channel_weights" else (16, 16)
                weights[name] = None if value is None else value.detach().cpu().numpy().reshape(shape)
            payload = {"gradcam_native": cam.detach().cpu().numpy()[0, 0],
                       "gradcam_display": enlarged.detach().cpu().numpy()[0, 0],
                       "target": target, "prediction": prediction,
                       "prediction_confidence": float(probabilities[0, prediction].detach().cpu()),
                       "true_class_probability": float(probabilities[0, target].detach().cpu()), **weights}
            arrays = [value for value in payload.values() if isinstance(value, np.ndarray)]
            if any(not np.isfinite(value).all() for value in arrays):
                raise ValueError("Non-finite explanation map")
            return payload
    finally:
        model.train(was_training)


def render_comparison(image, true_id, train_index, explanations, filename, smoke=False):
    rgb = (image.detach().cpu().permute(1, 2, 0).numpy() * .5 + .5).clip(0, 1)
    figure, axes = plt.subplots(2, 4, figsize=(15, 7.3), constrained_layout=True)
    for row, (group, explanation) in enumerate(explanations.items()):
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(f"{group}, seed42: true={CLASSES[true_id]}\npred={CLASSES[explanation['prediction']]} ({explanation['prediction_confidence']:.1%})")
        axes[row, 1].imshow(rgb)
        axes[row, 1].imshow(explanation["gradcam_display"], cmap="jet", alpha=.45, vmin=0, vmax=1)
        axes[row, 1].set_title(f"Grad-CAM for true class: {CLASSES[true_id]}\nnative 16x16, separately normalized")
        channel = explanation["channel_weights"]
        if channel is None:
            axes[row, 2].text(.5, .5, "Channel attention: Absent", ha="center", va="center", transform=axes[row, 2].transAxes)
            axes[row, 2].axis("off")
        else:
            axes[row, 2].bar(range(64), channel, width=1)
            axes[row, 2].set(xlim=(-1, 64), ylim=(0, 1), xlabel="Channel", ylabel="Gate weight", title="Channel attention: 64 weights")
        spatial = explanation["spatial_weights"]
        if spatial is None:
            axes[row, 3].text(.5, .5, "Spatial attention: Absent", ha="center", va="center", transform=axes[row, 3].transAxes)
        else:
            axes[row, 3].imshow(spatial, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            axes[row, 3].set_title("Spatial gate, native 16x16\ninput-dependent, not class-specific")
        for column in (0, 1, 3):
            axes[row, column].axis("off")
    prefix = "DEBUG / NOT FORMAL RESULTS | " if smoke else ""
    figure.suptitle(f"{prefix}Fixed validation example: official train index {train_index}\n"
                   "Same true-class target for both models; descriptive maps are not causal proof.", fontsize=13)
    figure.savefig(filename, dpi=140)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    output_root = (args.output_root or ROOT / "outputs" / ("attention_smoke" if args.smoke else "attention")).resolve()
    records, selection, evidence = preflight_study(output_root, args.smoke)
    dataset, indices, split = load_validation_data(args.data_dir)
    groups = ("M00", selection["explanation_attention_comparator"])
    models = {group: load_explanation_model(records[group, 42], group) for group in groups}
    output = (args.output_dir or output_root / "attention_visualization").resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows, raw_maps, artifacts = [], {}, []
    for index in indices:
        image, target = dataset[index]
        target = int(target)
        explanations = {group: gradcam_for_target(models[group][0], image, target) for group in groups}
        filename = f"val_train{index:05d}_{CLASSES[target]}.png"
        render_comparison(image, target, index, explanations, output / filename, args.smoke)
        artifacts.append(filename)
        for group, explanation in explanations.items():
            row = {"official_training_index": index, "split": "validation", "true_id": target,
                   "true_class": CLASSES[target], "display_group": group, "single_model_seed": 42,
                   "predicted_id": explanation["prediction"], "predicted_class": CLASSES[explanation["prediction"]],
                   "prediction_confidence": explanation["prediction_confidence"],
                   "true_class_probability": explanation["true_class_probability"],
                   "gradcam_target_id": target, "checkpoint_sha256": models[group][2], "figure": filename,
                   "channel_present": explanation["channel_weights"] is not None,
                   "spatial_present": explanation["spatial_weights"] is not None,
                   "overall_validation_candidate": selection["overall_validation_candidate"], "debug_subset": args.smoke}
            rows.append(row)
            for key in ("gradcam_native", "gradcam_display", "channel_weights", "spatial_weights"):
                if explanation[key] is not None:
                    raw_maps[f"train{index:05d}_{group}_{key}"] = explanation[key]
    for _, checkpoint_path, checkpoint_hash in models.values():
        if sha256_file(checkpoint_path) != checkpoint_hash:
            raise ValueError("Checkpoint changed while explanations were generated")
    np.savez_compressed(output / "raw_maps.npz", **raw_maps)
    with (output / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write_json(output / "manifest.json", {
        "status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(), "debug_subset": args.smoke,
        "purpose": "Validation-only descriptive explanations; no formal training or official test evaluation",
        "dataset": "CIFAR-10", "dataset_train": True, "download": False,
        "data_dir": str(args.data_dir.resolve()), "split_sha256": split["split_sha256"],
        "sampling_rule": "Cat ID3 then dog ID5; first four per class after sorting fixed validation official training indices",
        "official_training_indices": indices, "preprocessing": "ToTensor; RGB mean/std=(0.5,0.5,0.5); no augmentation",
        "explanation_device": "cpu", "torch_version": str(torch.__version__),
        "visualization_script_sha256": sha256_file(Path(__file__)), **evidence, **selection,
        "checkpoints": {group: {"path": str(values[1]), "sha256": values[2]} for group, values in models.items()},
        "notes": EXPLANATION_NOTES, "examples": rows,
        "artifacts_sha256": {name: sha256_file(output / name) for name in [*artifacts, "raw_maps.npz", "manifest.csv"]}})
    print(("DEBUG: " if args.smoke else "") + f"Saved 8 validation comparisons and manifests: {output}")


if __name__ == "__main__":
    main()
