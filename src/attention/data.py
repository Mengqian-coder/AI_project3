"""实验3第二步：加载、预处理、划分和查看 CIFAR-10 数据。"""

from copy import copy
import hashlib
import json
import os
from pathlib import Path
import random
import uuid

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torchvision.datasets as datasets
import torchvision.transforms as transforms

from cifar_download import ensure_cifar10


# 让数据始终保存在本脚本旁边的 data 文件夹中。
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"


def _transform(augment=False):
    """随机增强只用于训练视图；验证、测试和干净训练集使用固定预处理。"""
    operations = []
    if augment:
        operations.extend([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
        ])
    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    return transforms.Compose(operations)


def _check_seed(seed, name):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError(f"{name} 必须为 [0, 2**32) 范围内的整数")


def _split_hash(payload):
    """校验值覆盖种子、大小和每个索引，且不依赖 JSON 的缩进方式。"""
    content = {key: value for key, value in payload.items() if key != "split_sha256"}
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_split(payload, split_seed):
    expected = {
        "format_version": 1,
        "dataset": "CIFAR-10",
        "num_samples": 50000,
        "train_size": 45000,
        "val_size": 5000,
        "split_seed": split_seed,
    }
    if not isinstance(payload, dict) or any(
        type(payload.get(key)) is not type(value) or payload.get(key) != value
        for key, value in expected.items()
    ):
        raise ValueError("划分文件的格式、数据集、大小或 split_seed 与本次实验不一致")
    train_indices = payload.get("train_indices")
    val_indices = payload.get("val_indices")
    if not isinstance(train_indices, list) or not isinstance(val_indices, list):
        raise ValueError("划分文件必须包含 train_indices 和 val_indices 列表")
    if len(train_indices) != 45000 or len(val_indices) != 5000:
        raise ValueError("划分文件必须恰好包含 45000 个训练索引和 5000 个验证索引")
    combined = train_indices + val_indices
    if any(type(index) is not int for index in combined):
        raise ValueError("划分索引必须全部为整数")
    # 50000 个不同且完整覆盖的索引，同时保证训练与验证不重叠。
    if set(combined) != set(range(50000)):
        raise ValueError("划分索引存在重复、越界、遗漏或训练/验证重叠")
    if payload.get("split_sha256") != _split_hash(payload):
        raise ValueError("划分文件 SHA256 校验失败；请恢复原文件，不要覆盖已有实验划分")
    return payload


def load_or_create_split(split_seed=42, split_path=None):
    """创建一次并复用划分；顺序与旧版 random_split 的同种子结果一致。"""
    _check_seed(split_seed, "split_seed")
    path = Path(split_path) if split_path is not None else (
        PROJECT_DIR / "experiments" / f"cifar10_split_seed{split_seed}.json"
    )
    path = path.resolve()
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"无法读取已有划分文件: {path}") from error
        return _validate_split(payload, split_seed), path

    permutation = torch.randperm(
        50000, generator=torch.Generator().manual_seed(split_seed),
    ).tolist()
    payload = {
        "format_version": 1,
        "dataset": "CIFAR-10",
        "num_samples": 50000,
        "train_size": 45000,
        "val_size": 5000,
        "split_seed": split_seed,
        "train_indices": permutation[:45000],
        "val_indices": permutation[45000:],
    }
    payload["split_sha256"] = _split_hash(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # 原子发布完整文件；若另一进程先创建了目标，就校验它而不是覆盖。
        try:
            os.link(temporary, path)
        except FileExistsError:
            existing = json.loads(path.read_text(encoding="utf-8"))
            payload = _validate_split(existing, split_seed)
    finally:
        temporary.unlink(missing_ok=True)
    return payload, path


def seed_worker(worker_id):
    """给每个加载进程的 NumPy/Python 随机数设置独立、可复现的种子。"""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _loader(dataset, batch_size, shuffle, num_workers, pin_memory, seed):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=pin_memory, persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )


def get_data_loaders(batch_size=64, seed=42, num_workers=0, pin_memory=False, *,
                     split_seed=42, augment=False, split_path=None,
                     data_dir=DATA_DIR, include_test=True):
    """返回训练、验证、测试加载器和类别；seed 仅控制训练随机性。

    核心实验传 include_test=False，避免加载测试集。split_seed 单独固定，
    因而 seed=42/43/44 的实验始终使用相同的训练/验证图片。
    """
    _check_seed(seed, "seed")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size 必须为正整数")
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("num_workers 必须为非负整数")
    if type(augment) is not bool or type(include_test) is not bool:
        raise ValueError("augment 和 include_test 必须为布尔值")
    split, path = load_or_create_split(split_seed, split_path)
    data_dir = Path(data_dir).resolve()
    ensure_cifar10(data_dir)
    full_trainset = datasets.CIFAR10(
        root=data_dir, train=True, download=False, transform=None,
    )
    if len(full_trainset) != 50000:
        raise ValueError("官方 CIFAR-10 训练集应包含 50000 张图片")

    # 两个对象有不同的 transform，共享只读原始图片，避免重复占用内存。
    full_trainset.data.setflags(write=False)
    train_view, val_view = copy(full_trainset), copy(full_trainset)
    train_view.transform = _transform(augment)
    val_view.transform = _transform()
    trainset = Subset(train_view, tuple(split["train_indices"]))
    valset = Subset(val_view, tuple(split["val_indices"]))
    metadata = {
        "split_seed": split_seed,
        "split_sha256": split["split_sha256"],
        "split_path": str(path),
        "train_samples": 45000,
        "val_samples": 5000,
    }
    for subset in (trainset, valset):
        subset._split_metadata = metadata
        subset._training_seed = seed

    train_loader = _loader(
        trainset, batch_size, True, num_workers, pin_memory, seed,
    )
    val_loader = _loader(
        valset, batch_size, False, num_workers, pin_memory, seed + 1,
    )
    test_loader = None
    if include_test:
        testset = datasets.CIFAR10(
            root=data_dir, train=False, download=False, transform=_transform(),
        )
        test_loader = _loader(
            testset, batch_size, False, num_workers, pin_memory, seed + 2,
        )
    return train_loader, val_loader, test_loader, full_trainset.classes


def get_split_metadata(train_loader):
    """供训练配置和检查点记录划分来源与校验值。"""
    if not hasattr(train_loader.dataset, "_split_metadata"):
        raise ValueError("加载器没有持久化划分元数据，请使用 get_data_loaders 创建")
    return dict(train_loader.dataset._split_metadata)


def get_clean_train_loader(train_loader, num_workers=0, pin_memory=False):
    """使用相同训练索引和固定预处理，在 eval 模式评估训练集。"""
    metadata = get_split_metadata(train_loader)
    trainset = train_loader.dataset
    clean_view = copy(trainset.dataset)
    clean_view.transform = _transform()
    cleanset = Subset(clean_view, trainset.indices)
    cleanset._split_metadata = metadata
    cleanset._training_seed = trainset._training_seed
    return _loader(
        cleanset, train_loader.batch_size, False, num_workers, pin_memory,
        trainset._training_seed + 3,
    )


def save_sample_images(images, labels, classes):
    """保存一个批次中前16张图片及其真实类别，检查颜色和标签。"""
    # 反归一化：[-1, 1] -> [0, 1]，以便正确显示颜色。
    display_images = (images[:16] * 0.5 + 0.5).clamp(0, 1)
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for ax, image, label in zip(axes.flat, display_images, labels[:16]):
        # PyTorch 使用 [通道, 高, 宽]，imshow 使用 [高, 宽, 通道]。
        ax.imshow(image.permute(1, 2, 0).numpy())
        ax.set_title(classes[label.item()])
        ax.axis("off")
    fig.suptitle("CIFAR-10 training samples (true labels)")
    fig.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "cifar10_samples.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main():
    train_loader, val_loader, test_loader, classes = get_data_loaders()

    print("训练集数量:", len(train_loader.dataset))
    print("验证集数量:", len(val_loader.dataset))
    print("测试集数量:", len(test_loader.dataset))
    print("类别名称:", classes)

    # Dataset 一次给一张图；DataLoader 一次给一批图。
    image, label = train_loader.dataset[0]
    print("单张图片形状:", image.shape)
    print("单张图片标签:", label, "->", classes[label])

    images, labels = next(iter(train_loader))
    print("一批图片形状:", images.shape)
    print("一批标签形状:", labels.shape)
    print("图片数据类型:", images.dtype)
    print("标签数据类型:", labels.dtype)
    print(f"本批像素范围: [{images.min().item():.3f}, {images.max().item():.3f}]")
    print("样例图已保存:", save_sample_images(images, labels, classes))


if __name__ == "__main__":
    main()
