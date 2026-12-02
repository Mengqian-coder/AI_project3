"""只用模拟图片执行实际CNN更新，检查云GPU架构兼容性。"""
import argparse
import os
import sys
from pathlib import Path

from protocol import ROOT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/environment_check.json")
    args = parser.parse_args()
    if args.num_workers < 0 or args.cpu_threads < 1:
        parser.error("num-workers非负，cpu-threads为正数")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import torchvision
    from model import SimpleCNN
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("请求CUDA但当前环境不可用，请先切换云端GPU版PyTorch环境。")
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    model = SimpleCNN().to(device)
    before = next(model.parameters()).detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    try:
        logits = model(torch.randn(4, 3, 32, 32, device=device))
        loss = torch.nn.functional.cross_entropy(logits, torch.arange(4, device=device))
        loss.backward(); optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        assert torch.isfinite(loss) and not torch.equal(before, next(model.parameters()))
    except (RuntimeError, AssertionError) as error:
        raise SystemExit(f"CNN前向／反向／Adam实际计算未通过：{error}\n请核对实际GPU计算能力与PyTorch编译架构，不能仅凭CUDA:True启动正式任务。") from error
    report = {"status": "passed", "environment": {"gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__), "device": args.device,
              "num_workers": args.num_workers}, "python_version": sys.version, "cpu_threads": args.cpu_threads,
              "compiled_cuda_architectures": torch.cuda.get_arch_list() if device.type == "cuda" else [],
              "gpu_capability": list(torch.cuda.get_device_capability(0)) if device.type == "cuda" else None,
              "diagnostic": "synthetic input only; forward, backward and Adam update; no CIFAR/test access"}
    write_json(args.output, report)
    print(report, flush=True)
    print("环境计算检查通过。接着运行--smoke检查数据、增强与队列。", flush=True)


if __name__ == "__main__":
    main()
