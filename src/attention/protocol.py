"""固定注意力消融协议；所有选择仅使用验证集。"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GROUPS = ("M00", "M10", "M01", "M11")
SEEDS = (42, 43, 44)
PARAMETERS = {"M00": 545098, "M10": 546194, "M01": 545196, "M11": 546292}
SPLIT_SHA256 = "874e5ec6821a118b3be1e0c6767c5ba0a0ff21573bd0e3afcd8eaf491a93a1eb"
SOURCE_FILES = ("protocol.py", "model.py", "attention_model.py", "data.py", "cifar_download.py", "augmentation.py",
                "metrics.py", "evaluation_utils.py", "train_attention.py", "run_attention.py", "summarize_attention.py")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprint(directory=ROOT):
    digest = hashlib.sha256()
    for name in sorted(SOURCE_FILES):
        digest.update(name.encode("utf-8") + b"\0" + (Path(directory) / name).read_bytes() + b"\0")
    return digest.hexdigest()


def weights_fingerprint(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8") + b"\0" + tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_plan(path=None):
    raw = (Path(path) if path else ROOT / "experiments/plan.json").read_bytes()
    plan = json.loads(raw.decode("utf-8"))
    if plan.get("schema_version") != 1 or plan.get("study_id") != "cifar10_cbam_ablation_v1":
        raise ValueError("未知注意力消融协议")
    expected = {"epochs": 80, "batch_size": 128, "lr": .001, "optimizer": "Adam", "dropout": 0.0, "weight_decay": 0.0,
                "early_stopping": False, "augmentation": "mixup", "mixup_p": .5, "mixup_alpha": .2,
                "schedule": "cosine", "eta_min": 1e-5, "label_smoothing": 0.0,
                "checkpoint_rule": "max validation accuracy; earliest exact tie"}
    attention = {"channels": 64, "reduction": 8, "spatial_kernel": 7, "channel_mlp_bias": True,
                 "spatial_conv_bias": False, "order": "channel_then_spatial", "insertion": "features index4 ReLU output before index5 pool", "feature_size": [64,16,16]}
    if plan.get("training") != expected or plan.get("attention") != attention:
        raise ValueError("预算、训练配方或注意力结构被修改；请另建研究版本")
    if plan.get("groups") != list(GROUPS) or plan.get("seeds") != list(SEEDS) or plan.get("parameters") != PARAMETERS:
        raise ValueError("候选集合、种子或参数量与本协议不同")
    if plan.get("total_unique_training_runs") != 12 or plan.get("dataset", {}).get("split_sha256") != SPLIT_SHA256 or plan["dataset"].get("split_seed") != 42:
        raise ValueError("任务规模或固定划分被修改")
    selection = plan.get("selection", {})
    if selection.get("primary") != "mean best validation accuracy over all three seeds" or selection.get("tie_break") != ["lower mean plain validation CE at selected checkpoints", "fewer parameters", "predefined group order"] or selection.get("submission_seed") != 42:
        raise ValueError("预定验证选择规则被修改")
    return plan, hashlib.sha256(raw).hexdigest()


def recipe_settings(group, seed, smoke=False, *, plan=None):
    if group not in GROUPS or seed not in SEEDS or type(smoke) is not bool:
        raise ValueError("未知组别／种子或无效smoke标记")
    plan = plan or read_plan()[0]
    return {"group": group, "training_seed": seed, "seed": seed, "split_seed": 42, "split_sha256": SPLIT_SHA256,
            "epochs": 2 if smoke else 80, "batch_size": 16 if smoke else 128, "lr": .001, "dropout": 0.0,
            "weight_decay": 0.0, "augmentation": "mixup", "schedule": "cosine", "early_stopping": False,
            "debug_subset": smoke, "max_train_batches": 2 if smoke else None, "max_val_batches": 2 if smoke else None,
            "parameters": PARAMETERS[group], "attention_config": {"channel": group[1] == "1", "spatial": group[2] == "1", **plan["attention"]},
            "augmentation_config": {"base": "RandomCrop(32,padding=4)+HorizontalFlip(p=0.5)", "kind": "mixup", "p": .5, "alpha": .2},
            "scheduler_config": {"kind": "cosine", "T_max": 2 if smoke else 80, "eta_min": 1e-5}}
