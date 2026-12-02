"""四组CBAM消融：共享原CNN初始化，在第二ReLU与第二池化之间重加权。"""

from contextlib import contextmanager
import hashlib

import torch
from torch import nn

from model import SimpleCNN


GROUPS = ("M00", "M10", "M01", "M11")
CHANNELS = 64
REDUCTION = 8
SPATIAL_KERNEL = 7


def _derived_seed(seed, stream):
    content = f"attention-v1:{seed}:{stream}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(content).digest()[:4], "big")


@contextmanager
def _cpu_initialization(seed):
    """仅临时设置CPU生成器，不改变调用者CPU／CUDA随机流。"""
    with torch.random.fork_rng(devices=[]):
        # torch.manual_seed同时影响CUDA；模块在CPU创建，只设置CPU默认生成器。
        torch.default_generator.manual_seed(seed)
        yield


class ChannelAttention(nn.Module):
    """CBAM通道分支：avg/max池化共用MLP，输出[N,C,1,1]权重。"""

    def __init__(self, channels=CHANNELS, reduction=REDUCTION):
        super().__init__()
        if type(channels) is not int or type(reduction) is not int or channels < 1 or reduction < 1:
            raise ValueError("channels和reduction必须为正整数")
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1, bias=True),
        )
        self.sigmoid = nn.Sigmoid()

    def attention_weights(self, features):
        return self.sigmoid(self.mlp(self.avg_pool(features)) + self.mlp(self.max_pool(features)))

    def forward_with_weights(self, features):
        weights = self.attention_weights(features)
        return features * weights, weights

    def forward(self, features):
        return self.forward_with_weights(features)[0]


class SpatialAttention(nn.Module):
    """CBAM空间分支：沿通道avg/max，输出[N,1,H,W]权重。"""

    def __init__(self, kernel_size=SPATIAL_KERNEL):
        super().__init__()
        if type(kernel_size) is not int or kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError("空间卷积核须为正奇数")
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def attention_weights(self, features):
        average = features.mean(dim=1, keepdim=True)
        maximum = features.amax(dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat((average, maximum), dim=1)))

    def forward_with_weights(self, features):
        weights = self.attention_weights(features)
        return features * weights, weights

    def forward(self, features):
        return self.forward_with_weights(features)[0]


class AttentionBlock(nn.Module):
    """同一通道／空间定义的2×2消融；双分支固定先通道后空间。"""

    def __init__(self, group, seed):
        super().__init__()
        if group not in GROUPS:
            raise ValueError(f"未知注意力组：{group}")
        self.use_channel = group[1] == "1"
        self.use_spatial = group[2] == "1"
        # 每个子模块单独初始化，是否启用另一个分支不会改变其初始值。
        with _cpu_initialization(_derived_seed(seed, "channel")):
            self.channel = ChannelAttention() if self.use_channel else nn.Identity()
        with _cpu_initialization(_derived_seed(seed, "spatial")):
            self.spatial = SpatialAttention() if self.use_spatial else nn.Identity()

    def forward_with_weights(self, features):
        if features.ndim != 4 or features.shape[1] != CHANNELS:
            raise ValueError("注意力块输入须为[N,64,H,W]")
        channel_weights = spatial_weights = None
        if self.use_channel:
            features, channel_weights = self.channel.forward_with_weights(features)
        if self.use_spatial:
            features, spatial_weights = self.spatial.forward_with_weights(features)
        return features, channel_weights, spatial_weights

    def forward(self, features):
        return self.forward_with_weights(features)[0]


class AttentionCNN(SimpleCNN):
    """原卷积和分类头不变；M00前向结果与同种子SimpleCNN精确相同。"""

    def __init__(self, group="M00", seed=42, num_classes=10):
        if group not in GROUPS:
            raise ValueError(f"未知注意力组：{group}")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("初始化种子须为[0,2**32)内的整数")
        # 先完整构建全部共享层，注意力不会消耗分类头初始化的随机数。
        with _cpu_initialization(seed):
            super().__init__(num_classes=num_classes, dropout=0.0)
        self.group = group
        self.initialization_seed = seed
        self.attention = AttentionBlock(group, seed)

    def forward_with_attention(self, images):
        """返回本次前向的特征和权重；不缓存tensor，调用者控制梯度上下文。"""
        features = images
        for index in range(5):
            features = self.features[index](features)
        before = features
        after, channel_weights, spatial_weights = self.attention.forward_with_weights(before)
        features = self.features[5](after)
        logits = self.classifier[0](features)
        logits = self.classifier[1](logits)
        logits = self.classifier[2](logits)
        logits = self.dropout(logits)
        logits = self.classifier[3](logits)
        return {"logits": logits, "features_pre_attention": before,
                "features_post_attention": after, "channel_weights": channel_weights,
                "spatial_weights": spatial_weights}

    def forward(self, images):
        return self.forward_with_attention(images)["logits"]


def build_model(group, seed):
    return AttentionCNN(group=group, seed=seed)


def _state_fingerprint(model, attention):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if name.startswith("attention.") != attention:
            continue
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def shared_weights_fingerprint(model):
    return _state_fingerprint(model, attention=False)


def attention_weights_fingerprint(model):
    """M00没有额外参数时返回SHA256空输入摘要。"""
    return _state_fingerprint(model, attention=True)
