# 人工智能实验3：CIFAR-10 图像分类

基于SimpleCNN，比较正则化、训练预算、学习率调度、数据增强及注意力机制。固定训练/验证划分为45000/5000，训练种子为42、43、44，按验证准确率选择模型。

## 文件结构

|目录|内容|
|---|---|
|`src/core20`、`src/core40`|20轮、40轮核心对照实验，各24次训练|
|`src/extension`|调度、增强与交叉复核，24次80轮训练|
|`src/attention`|注意力消融，12次80轮训练及Grad-CAM|
|`results/`|正式训练记录、统计表、测试指标与关键图|
|`model/`|最终模型与元数据|
|`report/`|实验报告|

最终模型为Mixup+余弦衰减、seed42，测试准确率 **80.05%**；同配置三种子均值为 **80.60%±0.60个百分点**。注意力实验仅报告验证结果。详细分析见实验报告。

## 安装与评估

```bash
python -m pip install -r requirements.txt
python evaluate.py --check-only
python evaluate.py --data-dir ./data --device cpu --download
```

数据已放在 `data/cifar-10-batches-py/` 时可去掉 `--download`。结果保存到 `evaluation_output/`，包含整体/每类指标、混淆矩阵和逐张预测。

## 训练复现

从仓库根目录进入对应阶段，执行下表命令：

|工作目录|命令|
|---|---|
|`src/core20` 或 `src/core40`|`python run_core.py --device cuda --num-workers 2`|
|`src/extension`|`python run_stages.py --stage all --device cuda --num-workers 2`|
|`src/attention`|`python run_attention.py --device cuda --num-workers 2`|

各队列可加 `--smoke` 做小批次检查，参数见 `--help`。固定计划与划分位于各阶段 `experiments/`，新结果写入对应 `outputs/`。仓库仅保留最终模型，其他模型需重新训练。
