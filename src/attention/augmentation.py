"""扩展实验的图像／批次增强。验证与干净训练视图不调用本模块。"""

import hashlib
import math

import numpy as np
import torch
from torch.nn import functional as F
from torchvision import transforms


AUGMENTATIONS = ("base", "erasing", "mixup", "cutmix")


def derived_seed(seed, epoch, stream):
    """独立派生变换、shuffle和batch增强种子，不使用Python进程随机hash。"""
    payload = f"extension-v1:{seed}:{epoch}:{stream}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def make_train_transform(augmentation):
    if augmentation not in AUGMENTATIONS:
        raise ValueError(f"未知增强配方：{augmentation}")
    operations = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ]
    if augmentation == "erasing":
        # 已归一化空间中的0等于原图中灰色，且只施加于训练图像。
        operations.append(transforms.RandomErasing(
            p=0.25, scale=(0.02, 0.15), ratio=(0.5, 2.0), value=0,
        ))
    return transforms.Compose(operations)


def mixed_cross_entropy(logits, targets_a, targets_b, lam):
    """两个硬标签CE的加权和，等价于对应soft target的交叉熵。"""
    if not math.isfinite(float(lam)) or not 0 <= float(lam) <= 1:
        raise ValueError("混合系数必须为[0,1]内的有限数")
    return float(lam) * F.cross_entropy(logits, targets_a) + (1 - float(lam)) * F.cross_entropy(logits, targets_b)


def mixed_accuracy(logits, targets_a, targets_b, lam):
    """仅用于记录训练过程的加权标签一致率，不是干净图片准确率。"""
    predictions = logits.argmax(dim=1)
    score = float(lam) * (predictions == targets_a).float() + (1 - float(lam)) * (predictions == targets_b).float()
    return score.mean().item()


def cutmix_box(height, width, lam, rng):
    """返回裁剪到图像边界内的(x1,y1,x2,y2)，坐标上界不包含。"""
    if height <= 0 or width <= 0 or not 0 <= float(lam) <= 1:
        raise ValueError("无效图像尺寸或混合系数")
    ratio = math.sqrt(1.0 - float(lam))
    patch_width, patch_height = int(width * ratio), int(height * ratio)
    center_x, center_y = int(rng.integers(width)), int(rng.integers(height))
    x1 = max(0, center_x - patch_width // 2)
    x2 = min(width, center_x + patch_width - patch_width // 2)
    y1 = max(0, center_y - patch_height // 2)
    y2 = min(height, center_y + patch_height - patch_height // 2)
    return x1, y1, x2, y2


def apply_batch_augmentation(images, targets, augmentation, rng, generator):
    """不修改输入，返回(images, label_a, label_b, 实际lambda, 是否触发)。

    NumPy rng只控制触发、Beta和矩形位置；独立torch.Generator只控制配对。
    fork_rng保护调用者的全局torch状态，不影响模型初始化或下批图像变换。
    """
    if augmentation not in AUGMENTATIONS:
        raise ValueError(f"未知增强配方：{augmentation}")
    if augmentation in ("base", "erasing") or len(targets) < 2:
        return images, targets, targets, 1.0, False
    if float(rng.random()) >= 0.5:
        return images, targets, targets, 1.0, False
    alpha = 0.2 if augmentation == "mixup" else 1.0
    lam = float(rng.beta(alpha, alpha))
    with torch.random.fork_rng(devices=[]):
        indices = torch.randperm(len(targets), generator=generator).to(images.device)
        targets_b = targets[indices]
        if augmentation == "mixup":
            mixed = lam * images + (1 - lam) * images[indices]
        else:
            height, width = images.shape[-2:]
            x1, y1, x2, y2 = cutmix_box(height, width, lam, rng)
            mixed = images.clone()
            mixed[:, :, y1:y2, x1:x2] = images[indices, :, y1:y2, x1:x2]
            # 使用边界裁剪后实际粘贴面积，不使用Beta采样的原始lambda。
            lam = 1.0 - ((x2 - x1) * (y2 - y1)) / (height * width)
    return mixed, targets, targets_b, lam, True
