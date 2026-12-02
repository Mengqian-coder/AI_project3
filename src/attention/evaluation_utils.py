"""?????????????????????????????"""
import html
import statistics
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

def metrics_from_confusion(confusion, classes):
    """行是真实类别，列是预测类别；每类accuracy等于该类recall。"""
    cm = np.asarray(confusion)
    if cm.shape != (len(classes), len(classes)) or not np.issubdtype(cm.dtype, np.integer) or np.any(cm < 0):
        raise ValueError("混淆矩阵必须是与类别数匹配的非负整数方阵")
    total = int(cm.sum())
    if total == 0:
        raise ValueError("混淆矩阵没有样本")
    rows = []
    for index, name in enumerate(classes):
        support, predicted, tp = int(cm[index].sum()), int(cm[:, index].sum()), int(cm[index, index])
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"class_id": index, "class_name": name, "support": support, "true_positive": tp,
                     "predicted_count": predicted, "precision": precision, "recall": recall,
                     "class_accuracy": recall, "f1": f1})
    return {"samples": total, "correct": int(cm.trace()), "accuracy": float(cm.trace() / total),
            "macro_precision": statistics.mean(r["precision"] for r in rows),
            "macro_recall": statistics.mean(r["recall"] for r in rows),
            "macro_f1": statistics.mean(r["f1"] for r in rows),
            "weighted_f1": sum(r["f1"] * r["support"] for r in rows) / total, "per_class": rows}

def select_error_indices(targets, predictions, confidences, limit=16, mode="first"):
    targets, predictions, confidences = map(np.asarray, (targets, predictions, confidences))
    if targets.ndim != 1 or predictions.shape != targets.shape or confidences.shape != targets.shape:
        raise ValueError("标签、预测和置信度应为相同长度的一维数组")
    if mode not in ("first", "high_confidence") or type(limit) is not int or limit < 0:
        raise ValueError("未知样例规则或无效数量")
    errors = np.flatnonzero(targets != predictions).tolist()
    if mode == "high_confidence":
        errors.sort(key=lambda i: (-float(confidences[i]), i))
    return errors[:limit]

def sample_grid(raw_images, labels, predictions, confidences, indices, path, title):
    fig, axes = plt.subplots(4, 4, figsize=(11, 11))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, indices):
        ax.imshow(raw_images[i], interpolation="nearest")
        ax.set_title(f"#{i}  T: {CLASSES[labels[i]]}\nP: {CLASSES[predictions[i]]} ({confidences[i]:.1%})", fontsize=9)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(path, dpi=140)
    plt.close(fig)

def markdown_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])

def render_html(markdown):
    lines, output, i = markdown.splitlines(), [], 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([x.strip() for x in lines[i].strip("|").split("|")]); i += 1
            output.append('<div class="table"><table><thead><tr>' + ''.join('<th>' + html.escape(x) + '</th>' for x in rows[0]) + '</tr></thead><tbody>')
            for row in rows[2:]:
                output.append('<tr>' + ''.join('<td>' + html.escape(x) + '</td>' for x in row) + '</tr>')
            output.append('</tbody></table></div>'); continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            output.append(f'<h{level}>' + html.escape(line[level:].strip()) + f'</h{level}>')
        elif line.startswith("!["):
            caption, src = line[2:].split("](", 1)
            output.append('<figure><img src="' + html.escape(src[:-1], quote=True) + '" alt="' + html.escape(caption, quote=True) + '"><figcaption>' + html.escape(caption) + '</figcaption></figure>')
        elif line:
            output.append('<p>' + html.escape(line) + '</p>')
        i += 1
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>CIFAR-10 最终测试</title><style>body{font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif;max-width:1120px;margin:32px auto;padding:0 24px;color:#17212b}h1,h2{line-height:1.4}h2{margin-top:32px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px 12px;border-bottom:1px solid #d9e1e8;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#eef3f8}.table{overflow:auto}img{max-width:100%;height:auto}figure{margin:25px 0}figcaption{color:#52606d;font-size:14px}p{overflow-wrap:anywhere}@media print{figure{break-inside:avoid}}</style><body>' + '\n'.join(output) + '</body></html>'
