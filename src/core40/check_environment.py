"""先检查与20轮实验的环境一致性，再实际执行CNN前向、反向和Adam更新。"""

import argparse
import json
from pathlib import Path
import sys


PROJECT_DIR = Path(__file__).resolve().parent
REFERENCE_KEYS = ("torch_version", "torchvision_version", "gpu_name", "num_workers")


def environment_differences(actual, reference):
    return {key: {"reference20": reference.get(key), "actual": actual.get(key)}
            for key in REFERENCE_KEYS if actual.get(key) != reference.get(key)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=PROJECT_DIR / "experiments/reference_20_environment.json")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--allow-environment-change", action="store_true")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "outputs/environment_check.json")
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("num-workers must be nonnegative")

    import torch
    import torchvision
    from model import SimpleCNN

    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Select the Python environment used for the completed 20-epoch experiments.")
    actual = {
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "gpu_name": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "num_workers": args.num_workers,
    }
    differences = environment_differences(actual, reference)
    print("Current environment:", json.dumps(actual, ensure_ascii=False), flush=True)
    if differences:
        print("Differences from completed 20-epoch experiments:", json.dumps(differences, ensure_ascii=False), flush=True)
        if not args.allow_environment_change:
            raise SystemExit("Environment differs. Prefer the same GPU/PyTorch as the 20-epoch runs. If changing intentionally, add --allow-environment-change; the budget comparison must then report this confound.")

    device = torch.device(args.device)
    torch.manual_seed(42)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(42)
        print("GPU capability:", torch.cuda.get_device_capability(0), flush=True)
        print("Compiled CUDA architectures:", torch.cuda.get_arch_list(), flush=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        model = SimpleCNN(dropout=0.3).to(device)
        model.train()
        images = torch.randn(4, 3, 32, 32, device=device)
        labels = torch.arange(4, device=device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = torch.nn.CrossEntropyLoss()(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite diagnostic loss")
        loss.backward()
        optimizer.step()
        if args.device == "cuda":
            torch.cuda.synchronize()
    except RuntimeError as error:
        raise SystemExit(f"Actual CNN GPU/CPU computation failed: {error}\nFor V100 (sm_70), a compatible CUDA 12.6 PyTorch build is needed; the 20-epoch reference instead used RTX 4080 SUPER with cu130. Check the actual hardware and wheel before training.") from error

    report = {
        "status": "passed", "device": args.device, "actual": actual,
        "reference20": reference, "environment_differences": differences,
        "same_recorded_environment": not differences,
        "budget_only_comparison_environment_eligible": args.device == "cuda" and not differences,
        "diagnostic": "SimpleCNN forward, cross entropy, backward and Adam step",
        "diagnostic_loss_not_a_training_result": loss.item(),
        "python_version": sys.version.split()[0], "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "note": "Environment metadata matching does not guarantee bitwise reproducibility. Run the queue smoke check for data workers; compare paired 20-epoch prefixes after training.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("CNN computation passed. Diagnostic output:", args.output, flush=True)


if __name__ == "__main__":
    main()
