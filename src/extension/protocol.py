"""扩展研究的固定协议和公共工具：不导入、访问或选择测试集。"""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE_FILES = ("protocol.py", "model.py", "data.py", "cifar_download.py", "augmentation.py",
                "train_extension.py", "run_stages.py", "summarize_stages.py")
SEEDS = (42, 43, 44)
AUGMENTATIONS = ("base", "erasing", "mixup", "cutmix")
SCHEDULES = ("constant", "cosine", "plateau")
SPLIT_SHA256 = "874e5ec6821a118b3be1e0c6767c5ba0a0ff21573bd0e3afcd8eaf491a93a1eb"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprint(directory=ROOT):
    digest = hashlib.sha256()
    for name in sorted(SOURCE_FILES):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update((Path(directory) / name).read_bytes() + b"\0")
    return digest.hexdigest()


def weights_fingerprint(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_plan(path=None):
    path = Path(path) if path else ROOT / "experiments/plan.json"
    raw = path.read_bytes()
    plan = json.loads(raw.decode("utf-8"))
    if plan.get("schema_version") != 1 or plan.get("study_id") != "cifar10_extension_schedules_augmentation_v1":
        raise ValueError("未知扩展研究协议")
    expected_training = {"epochs": 80, "batch_size": 128, "lr": .001, "optimizer": "Adam", "dropout": 0.0,
                         "weight_decay": 0.0, "early_stopping": False, "label_smoothing": 0.0,
                         "checkpoint_rule": "max validation accuracy; earliest exact tie"}
    if plan.get("training") != expected_training:
        raise ValueError("本实验固定80轮、batch128、Adam lr0.001、D/W=0且不早停；改协议须新建研究版本")
    if plan.get("seeds") != list(SEEDS) or plan.get("schedules") != list(SCHEDULES) or plan.get("augmentations") != list(AUGMENTATIONS):
        raise ValueError("种子或候选集合与固定实验设计不符")
    if plan.get("dataset", {}).get("split_sha256") != SPLIT_SHA256 or plan["dataset"].get("split_seed") != 42:
        raise ValueError("训练／验证划分不匹配")
    expected_aug = {
        "base": {"crop_size": 32, "padding": 4, "flip_probability": .5},
        "erasing": {"p": .25, "scale": [.02, .15], "ratio": [.5, 2.0], "value": 0.0},
        "mixup": {"p": .5, "alpha": .2}, "cutmix": {"p": .5, "alpha": 1.0},
    }
    expected_schedule = {
        "constant": {}, "cosine": {"T_max": 80, "eta_min": 1e-5},
        "plateau": {"mode": "max", "factor": .5, "patience": 4, "threshold": .001,
                    "threshold_mode": "abs", "cooldown": 2, "min_lr": 1e-5},
    }
    if plan.get("augmentation_parameters") != expected_aug or plan.get("scheduler_parameters") != expected_schedule:
        raise ValueError("增强或调度超参数与本版本协议不符")
    selection = plan.get("selection", {})
    if selection.get("primary") != "mean best validation accuracy over all three seeds" or selection.get("tie_break") != ["lower mean validation CE at same selected checkpoints", "predefined candidate order"]:
        raise ValueError("选择规则被修改")
    if selection.get("schedule_order") != list(SCHEDULES) or selection.get("added_augmentation_order") != list(AUGMENTATIONS[1:]) or selection.get("choose_best_added_even_if_below_base") is not True:
        raise ValueError("候选优先顺序与完整交叉复核规则被修改")
    if plan.get("total_unique_training_runs") != 24 or [s.get("new_runs") for s in plan.get("stages", [])] != [9, 9, 6]:
        raise ValueError("本协议要求三阶段9+9+6次唯一训练")
    return plan, hashlib.sha256(raw).hexdigest()


def recipe_settings(augmentation, schedule, seed, smoke=False, *, plan=None):
    if augmentation not in AUGMENTATIONS or schedule not in SCHEDULES or seed not in SEEDS:
        raise ValueError("未知增强、调度或训练种子")
    if type(smoke) is not bool:
        raise ValueError("smoke必须是布尔值")
    plan = plan or read_plan()[0]
    scheduler = dict(plan["scheduler_parameters"][schedule])
    if smoke and schedule == "cosine":
        scheduler["T_max"] = 2
    return {"augmentation": augmentation, "schedule": schedule, "training_seed": seed, "seed": seed,
            "split_seed": 42, "epochs": 2 if smoke else 80, "batch_size": 16 if smoke else 128,
            "lr": .001, "dropout": 0.0, "weight_decay": 0.0,
            "debug_subset": smoke, "max_train_batches": 2 if smoke else None,
            "max_val_batches": 2 if smoke else None, "split_sha256": SPLIT_SHA256,
            "augmentation_config": {"kind": augmentation, "base": dict(plan["augmentation_parameters"]["base"]),
                                    **dict(plan["augmentation_parameters"].get(augmentation, {}))},
            "scheduler_config": {"kind": schedule, **scheduler}}


def selection_key(records, candidate_order):
    """records是候选->三条result；不会读取任何测试指标。"""
    import statistics
    if not candidate_order or any(len(records.get(candidate, [])) != 3 for candidate in candidate_order):
        raise ValueError("只有全部三个预定种子完成后才允许选择")
    scored = []
    for index, candidate in enumerate(candidate_order):
        rows = records[candidate]
        if {r["training_seed"] for r in rows} != set(SEEDS):
            raise ValueError("种子缺失或重复")
        acc = statistics.mean(r["val_accuracy"] for r in rows)
        loss = statistics.mean(r["val_loss"] for r in rows)
        if not math.isfinite(acc) or not math.isfinite(loss):
            raise ValueError("无效指标")
        scored.append((-acc, loss, index, candidate))
    return min(scored)[-1]
