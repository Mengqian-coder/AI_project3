"""阶段1—3正式完成后，仅依据验证记录冻结最后的测试模型集合。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from protocol import ROOT, AUGMENTATIONS, SCHEDULES, SEEDS, read_plan, source_fingerprint, sha256_file, write_json, selection_key


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_frozen_model_set(frozen):
    content = {k: v for k, v in frozen.items() if k not in ("model_set_sha256", "frozen_at_utc")}
    if frozen.get("debug_subset") is not False or canonical_hash(content) != frozen.get("model_set_sha256"):
        raise ValueError("冻结清单正文／哈希无效或包含调试结果")
    if frozen.get("seeds") != list(SEEDS) or frozen.get("submission_seed") != 42 or frozen.get("test_samples_per_model") != 10000:
        raise ValueError("最终评估种子或样本数被改变")
    reference = frozen.get("reference", {})
    candidate = frozen.get("candidate", {})
    if reference != {"augmentation": "base", "schedule": "constant"}:
        raise ValueError("基准必须为同批base/constant")
    if candidate.get("augmentation") not in AUGMENTATIONS or candidate.get("schedule") not in SCHEDULES:
        raise ValueError("未知候选配置")
    reference_pair = (reference["augmentation"], reference["schedule"])
    candidate_pair = (candidate["augmentation"], candidate["schedule"])
    expected = {(a, s, seed) for a, s in {reference_pair, candidate_pair} for seed in SEEDS}
    observed = set()
    for record in frozen.get("models", []):
        key = (record["augmentation"], record["schedule"], record["training_seed"])
        if key in observed or key not in expected:
            raise ValueError("模型集合含重复、额外或错误的检查点")
        observed.add(key)
        roles = [role for role, pair in (("reference", reference_pair), ("candidate", candidate_pair)) if key[:2] == pair]
        if record.get("roles") != roles:
            raise ValueError("模型角色与冻结配置不一致")
    if observed != expected:
        raise ValueError("缺少预定模型")
    return frozen


def freeze_final(study_root):
    from run_stages import collect_records, load_selection, stage_tasks, validate_record_cohort, read_environment
    root = Path(study_root).resolve()
    plan, plan_hash = read_plan()
    source_hash = source_fingerprint()
    environment_record = json.loads((root / "study_environment.json").read_text(encoding="utf-8"))
    if environment_record.get("debug_subset"):
        raise ValueError("调试研究不允许冻结正式测试模型")
    environment = read_environment(root, source_hash, plan_hash, smoke=False)
    records, statuses = collect_records(root, plan_hash, source_hash, smoke=False, environment=environment)
    validate_record_cohort(records)
    first = load_selection(root, 1, records, source_hash, plan_hash, environment, smoke=False)
    second = load_selection(root, 2, records, source_hash, plan_hash, environment, smoke=False)
    if first is None or second is None:
        raise ValueError("阶段1和阶段2选择必须先完整冻结")
    required = set(stage_tasks(1)) | set(stage_tasks(2, schedule=first["selected_schedule"])) | set(stage_tasks(3, schedule=first["selected_schedule"], augmentation=second["selected_augmentation"]))
    if len(required) != 24 or set(records) != required:
        raise ValueError(f"阶段1—3尚未恰好完成24次有效正式实验：有效{len(records)}，所需{len(required)}；{statuses}")
    order = [(a, s) for a in AUGMENTATIONS for s in SCHEDULES if (a, s, 42) in records]
    grouped = {f"{a}/{s}": [records[a, s, seed]["result"] for seed in SEEDS] for a, s in order}
    winner = selection_key(grouped, list(grouped))
    augmentation, schedule = winner.split("/")
    reference = ("base", "constant")
    pairs = [reference] + ([(augmentation, schedule)] if (augmentation, schedule) != reference else [])
    models = []
    for a, s in pairs:
        roles = [role for role, pair in (("reference", reference), ("candidate", (augmentation, schedule))) if pair == (a, s)]
        for seed in SEEDS:
            rec = records[a, s, seed]
            path = Path(rec["directory"]) / "best_model.pt"
            models.append({"roles": roles, "augmentation": a, "schedule": s, "training_seed": seed,
                           "checkpoint": path.relative_to(root).as_posix(), "checkpoint_sha256": sha256_file(path),
                           "best_epoch": rec["result"]["best_epoch"], "validation_accuracy": rec["result"]["val_accuracy"],
                           "validation_loss": rec["result"]["val_loss"], "config_sha256": sha256_file(Path(rec["directory"]) / "config.json")})
    payload = {"schema_version": 1, "debug_subset": False, "study_source_sha256": source_hash,
               "protocol_sha256": plan_hash, "environment_sha256": environment_record["environment_sha256"],
               "selection_stage1_sha256": sha256_file(root / "selection_stage1.json"),
               "selection_stage2_sha256": sha256_file(root / "selection_stage2.json"),
               "reference": {"augmentation": "base", "schedule": "constant"},
               "candidate": {"augmentation": augmentation, "schedule": schedule}, "models": models,
               "submission_seed": 42, "seeds": list(SEEDS), "test_samples_per_model": 10000,
               "selection_rule": plan["selection"], "exploratory_after_original_core_test": True,
               "no_test_driven_retuning": True, "test_set_evaluated": False,
               "report_metrics": plan["final_test"]["metrics"]}
    payload["model_set_sha256"] = canonical_hash(payload)
    target = root / "frozen_final_model_set.json"
    if target.exists():
        existing = json.loads(target.read_text(encoding="utf-8"))
        validate_frozen_model_set(existing)
        if existing.get("model_set_sha256") != payload["model_set_sha256"]:
            raise ValueError("已冻结的最终模型集合与当前证据不符；禁止静默换模")
        return target, existing
    payload["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
    validate_frozen_model_set(payload)
    write_json(target, payload)
    return target, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=ROOT / "outputs/extension")
    args = parser.parse_args()
    path, payload = freeze_final(args.study_root)
    print(f"最终测试集合已冻结，独立检查点{len(payload['models'])}个，候选{payload['candidate']}。")
    print(path)
    print("本命令没有加载测试图片或执行测试推理。随后显式运行evaluate_extension.py。")


if __name__ == "__main__":
    main()
