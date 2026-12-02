"""无需下载数据，检查注意力网络在目标设备上的完整训练步骤。"""

import argparse
import platform
import sys
import time

import torch
import torchvision

from attention_model import build_model, shared_weights_fingerprint, attention_weights_fingerprint
from protocol import PARAMETERS, ROOT, write_json
from train_attention import set_initial_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads 必须大于0")
    torch.set_num_threads(args.cpu_threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA不可用，请检查云端镜像或驱动；本机仅验证代码可使用 --device cpu。")
    device = torch.device(args.device)
    set_initial_seed(42)
    model = build_model("M11", 42).to(device)
    assert sum(p.numel() for p in model.parameters()) == PARAMETERS["M11"]
    shared_before = shared_weights_fingerprint(model)
    attention_before = attention_weights_fingerprint(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    images = torch.randn(8, 3, 32, 32, device=device)
    labels = torch.arange(8, device=device) % 10
    started = time.perf_counter()
    for _ in range(2):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        assert tuple(logits.shape) == (8, 10)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("合成训练损失非有限值")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("合成训练梯度出现NaN/Inf")
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    assert shared_before != shared_weights_fingerprint(model), "共享层未更新"
    assert attention_before != attention_weights_fingerprint(model), "注意力层未更新"
    model.eval()
    with torch.inference_mode():
        values = model.forward_with_attention(images)
        assert tuple(values["features_pre_attention"].shape) == (8, 64, 16, 16)
        assert tuple(values["channel_weights"].shape) == (8, 64, 1, 1)
        assert tuple(values["spatial_weights"].shape) == (8, 1, 16, 16)
        assert torch.isfinite(values["logits"]).all()
    report = {
        "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "cuda_available": torch.cuda.is_available(),
        "device": str(device), "cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "cpu_threads": args.cpu_threads,
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "capability": list(torch.cuda.get_device_capability()) if device.type == "cuda" else None,
        "compiled_architectures": torch.cuda.get_arch_list() if device.type == "cuda" else [],
        "parameters": PARAMETERS["M11"], "synthetic_training_steps": 2,
        "shared_and_attention_weights_updated": True,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "strict_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "reproducibility_note": "与训练相同的随机种子和cuDNN设置；不保证跨GPU或软件版本逐位相同。",
        "elapsed_seconds": time.perf_counter() - started, "passed": True,
    }
    output = ROOT / "outputs" / f"environment_check_{device.type}.json"
    write_json(output, report)
    print(f"PyTorch: {torch.__version__}; Torchvision: {torchvision.__version__}")
    print(f"Device: {device}; GPU: {report['gpu']}")
    print("M11前向、反向、Adam更新和推理检查通过。未读取任何CIFAR-10样本。")
    print(f"检查记录: {output}")


if __name__ == "__main__":
    main()
