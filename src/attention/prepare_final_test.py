"""仅依据完整12次验证结果冻结注意力研究的最终测试模型，不读测试集。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from protocol import ROOT, GROUPS, SEEDS, read_plan, source_fingerprint, sha256_file, write_json


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def validate_frozen_model_set(frozen):
    content = {k: v for k, v in frozen.items() if k not in ("model_set_sha256", "frozen_at_utc")}
    if frozen.get("schema_version") != 1 or frozen.get("debug_subset") is not False or canonical_hash(content) != frozen.get("model_set_sha256"):
        raise ValueError("冻结清单正文／哈希无效或包含调试结果")
    if frozen.get("seeds") != list(SEEDS) or frozen.get("submission_seed") != 42 or frozen.get("test_samples_per_model") != 10000:
        raise ValueError("最终评估种子或样本数被改变")
    if frozen.get("reference") != {"group": "M00"} or frozen.get("candidate", {}).get("group") not in GROUPS:
        raise ValueError("未知基准或候选组")
    candidate = frozen["candidate"]["group"]
    expected = {(group, seed) for group in {"M00", candidate} for seed in SEEDS}
    observed = set()
    for record in frozen.get("models", []):
        key = (record["group"], record["training_seed"])
        if key in observed or key not in expected:
            raise ValueError("模型集合含重复、额外或错误的检查点")
        observed.add(key)
        roles = [role for role, group in (("reference", "M00"), ("candidate", candidate)) if key[0] == group]
        if record.get("roles") != roles:
            raise ValueError("模型角色与冻结配置不一致")
    if observed != expected:
        raise ValueError("缺少预定模型")
    evidence = frozen.get("selection_evidence", [])
    if {(r["group"], r["training_seed"]) for r in evidence} != {(g, s) for g in GROUPS for s in SEEDS} or len(evidence) != 12:
        raise ValueError("最终选择必须绑定全部12次正式实验的证据")
    return frozen


def freeze_final(study_root):
    from run_attention import collect_records, validate_record_cohort, read_environment
    root = Path(study_root).resolve()
    _, plan_hash = read_plan()
    source_hash = source_fingerprint()
    environment = read_environment(root, source_hash, plan_hash, smoke=False)
    if environment is None:
        raise ValueError("缺少正式研究环境")
    records, statuses = collect_records(root, plan_hash, source_hash, smoke=False, environment=environment)
    validate_record_cohort(records)
    required = {(g, s) for g in GROUPS for s in SEEDS}
    if set(records) != required:
        raise ValueError(f"需要全部12次有效正式训练，当前有效{len(records)}；不会用不完整种子选模：{statuses}")
    import statistics
    statistics_rows = []
    for group in GROUPS:
        rows = [records[group, seed]["result"] for seed in SEEDS]
        params = {r["parameters"] for r in rows}
        if len(params) != 1:
            raise ValueError("同组参数量不一致")
        statistics_rows.append({"group": group, "n": 3, "val_accuracy_mean": statistics.mean(r["val_accuracy"] for r in rows),
                                "val_accuracy_sd": statistics.stdev(r["val_accuracy"] for r in rows),
                                "val_loss_mean": statistics.mean(r["val_loss"] for r in rows), "parameters": params.pop()})
    winner = min(statistics_rows, key=lambda r: (-r["val_accuracy_mean"], r["val_loss_mean"], r["parameters"], GROUPS.index(r["group"])))
    evidence = []
    for group, seed in sorted(required):
        rec = records[group, seed]
        directory = Path(rec["directory"]).resolve()
        if not directory.is_relative_to(root):
            raise ValueError("记录不在本研究目录内")
        evidence.append({"group": group, "training_seed": seed, "attempt": directory.relative_to(root).as_posix(),
                         "config_sha256": sha256_file(directory / "config.json"), "result_sha256": sha256_file(directory / "result.json"),
                         "history_sha256": sha256_file(directory / "history.csv"), "checkpoint_sha256": sha256_file(directory / "best_model.pt")})
    groups = ["M00"] + ([winner["group"]] if winner["group"] != "M00" else [])
    models = []
    for group in groups:
        roles = [role for role, g in (("reference", "M00"), ("candidate", winner["group"])) if g == group]
        for seed in SEEDS:
            rec = records[group, seed]
            checkpoint = Path(rec["directory"]) / "best_model.pt"
            models.append({"roles": roles, "group": group, "training_seed": seed,
                           "checkpoint": checkpoint.resolve().relative_to(root).as_posix(), "checkpoint_sha256": sha256_file(checkpoint),
                           "config_sha256": sha256_file(Path(rec["directory"]) / "config.json"),
                           "best_epoch": rec["result"]["best_epoch"], "validation_accuracy": rec["result"]["val_accuracy"], "validation_loss": rec["result"]["val_loss"]})
    payload = {"schema_version": 1, "debug_subset": False, "study_source_sha256": source_hash, "protocol_sha256": plan_hash,
               "environment_sha256": canonical_hash(environment), "reference": {"group": "M00"}, "candidate": {"group": winner["group"]},
               "candidate_statistics": statistics_rows, "models": models, "selection_evidence": evidence,
               "submission_seed": 42, "seeds": list(SEEDS), "test_samples_per_model": 10000,
               "selection_rule": "max mean best validation accuracy; exact tie lower same-checkpoint mean CE; fewer parameters; M00/M10/M01/M11 order",
               "cat_dog_metrics_are_secondary": True, "exploratory_after_original_tests": True, "no_test_driven_retuning": True,
               "test_set_evaluated": False}
    payload["model_set_sha256"] = canonical_hash(payload)
    target = root / "frozen_final_model_set.json"
    if target.exists():
        existing = validate_frozen_model_set(json.loads(target.read_text(encoding="utf-8")))
        if existing["model_set_sha256"] != payload["model_set_sha256"]:
            raise ValueError("已冻结模型集合与当前证据不同，禁止静默换模")
        return target, existing
    payload["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
    validate_frozen_model_set(payload)
    write_json(target, payload)
    return target, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=ROOT / "outputs/attention")
    args = parser.parse_args()
    path, payload = freeze_final(args.study_root)
    print(f"已冻结M00与候选{payload['candidate']['group']}，独立检查点{len(payload['models'])}个。")
    print(path)
    print("本命令没有加载测试图片。接着显式执行evaluate_attention.py。")


if __name__ == "__main__":
    main()
