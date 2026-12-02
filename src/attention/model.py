"""实验3第三步：适用于 CIFAR-10 的基础卷积神经网络。"""

import math

import torch
from torch import nn


class SimpleCNN(nn.Module):
    """输入 [N, 3, 32, 32]，输出 [N, num_classes] 的原始分类分数。"""

    def __init__(self, num_classes=10, dropout=0.0):
        super().__init__()
        if not isinstance(dropout, (int, float)) or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout 必须为 [0, 1) 范围内的有限数值")

        # 特征提取：卷积学习特征，ReLU 引入非线性，池化缩小空间尺寸。
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # [N, 3, 32, 32] -> [N, 32, 16, 16]

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # [N, 32, 16, 16] -> [N, 64, 8, 8]
        )

        # 分类：保留批次维度，把每张图的特征展开，再映射到类别分数。
        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),            # [N, 64, 8, 8] -> [N, 4096]
            nn.Linear(64 * 8 * 8, 128),        # [N, 4096] -> [N, 128]
            nn.ReLU(),
            nn.Linear(128, num_classes),       # [N, 128] -> [N, 10]
        )
        # 独立放置 Dropout，保留旧版 classifier.3 的权重名称，兼容基线检查点。
        self.dropout = nn.Dropout(p=dropout) if dropout else nn.Identity()
        # 后续使用 CrossEntropyLoss，直接提供原始分数，不在末尾加 Softmax。

    def forward(self, x):
        x = self.features(x)
        x = self.classifier[0](x)
        x = self.classifier[1](x)
        x = self.classifier[2](x)
        x = self.dropout(x)
        return self.classifier[3](x)


def main():
    """无需下载数据，先用4张模拟图片观察每一层的形状。"""
    torch.manual_seed(42)
    model = SimpleCNN()
    model.eval()
    images = torch.randn(4, 3, 32, 32)

    print("输入形状:", tuple(images.shape))
    # 为了教学逐层执行，观察中间结果；平时调用 model(images) 即可。
    with torch.no_grad():
        x = images
        for name, block in [("features", model.features), ("classifier", model.classifier)]:
            for index, layer in enumerate(block):
                x = layer(x)
                print(f"{name}.{index} {type(layer).__name__:12s} -> {tuple(x.shape)}")

        logits = model(images)
        print("model(images) 输出形状:", tuple(logits.shape))

    print("可训练参数量:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    print("当前模型尚未训练，本次运行仅检查网络结构。")


if __name__ == "__main__":
    main()
