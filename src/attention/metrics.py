"""统一十分类及猫狗指标；不把只在猫狗输出间重算的二分类成绩混入。"""
import numpy as np
from evaluation_utils import CLASSES, metrics_from_confusion


def classification_metrics(confusion):
    matrix = np.asarray(confusion)
    result = metrics_from_confusion(matrix, CLASSES)
    cat = result["per_class"][3]; dog = result["per_class"][5]
    support = cat["support"] + dog["support"]
    result.update({"cat_recall": cat["recall"], "dog_recall": dog["recall"], "cat_f1": cat["f1"], "dog_f1": dog["f1"],
                   "cat_dog_mean_recall": (cat["recall"] + dog["recall"]) / 2,
                   "cat_dog_mean_f1": (cat["f1"] + dog["f1"]) / 2,
                   "cat_dog_confusion_rate": float(matrix[3,5] + matrix[5,3]) / support if support else 0.0,
                   "cat_support": cat["support"], "dog_support": dog["support"],
                   "cat_to_dog": int(matrix[3,5]), "dog_to_cat": int(matrix[5,3]), "confusion_matrix": matrix.tolist()})
    return result
