"""分阶段执行扩展实验；冻结验证集选择，保留失败尝试，禁止混入调试结果。"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import traceback

from protocol import ROOT, SOURCE_FILES, read_plan, recipe_settings, sha256_file, source_fingerprint, write_json

SCHEDULES = ("constant", "cosine", "plateau")
AUGMENTATIONS = ("base", "erasing", "mixup", "cutmix")
SEEDS = (42, 43, 44)
ENVIRONMENT_KEYS = ("gpu_name", "torch_version", "torchvision_version", "device", "num_workers")


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)
    return a == b


def stage_tasks(stage, schedule=None, augmentation=None):
    """每阶段的完整证据集合；重复单元只引用同一次训练。"""
    if stage == 1:
        return [("base", s, seed) for seed in SEEDS for s in SCHEDULES]
    if schedule not in SCHEDULES:
        raise ValueError("阶段2/3需要已冻结的学习率调度选择")
    if stage == 2:
        return [(a, schedule, seed) for seed in SEEDS for a in AUGMENTATIONS]
    if stage == 3 and augmentation in AUGMENTATIONS[1:]:
        return [(a, s, seed) for seed in SEEDS for s in SCHEDULES for a in ("base", augmentation)]
    raise ValueError("阶段3需要已冻结的新增强选择")


def task_directory(output_root, task):
    augmentation, schedule, seed = task
    return Path(output_root) / augmentation / schedule / f"seed{seed}"


def attempt_directories(task_dir):
    return sorted((p for p in Path(task_dir).glob("attempt_*") if p.is_dir() and re.fullmatch(r"attempt_\d+", p.name)), key=lambda p: int(p.name.split("_")[1]))


def validate_attempt(directory, task, plan_hash, source_hash, smoke=False, environment=None):
    directory = Path(directory)
    expected = recipe_settings(*task, smoke=smoke)
    try:
        required = ("config.json", "result.json", "history.csv", "best_model.pt", "last_checkpoint.pt", "split_indices.json", "source/plan.json")
        if any(not (directory / name).is_file() or not (directory / name).stat().st_size for name in required):
            return None, "incomplete"
        if (directory / "failure.json").exists():
            return None, "failed_attempt"
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        if not (directory / "training_curves.png").is_file() or not (directory / "training_curves.png").stat().st_size:
            return None, "missing_training_curves"
        if result.get("status") != "completed":
            return None, "not_completed"
        if result.get("checkpoint_sha256") != sha256_file(directory / "best_model.pt"):
            return None, "checkpoint_hash_mismatch"
        for key, value in expected.items():
            if not same(config.get(key), value):
                return None, "incompatible_config:" + key
        for payload in (config, result):
            for key, value in (("source_sha256", source_hash), ("protocol_sha256", plan_hash), ("augmentation", task[0]), ("schedule", task[1]), ("training_seed", task[2]), ("debug_subset", smoke)):
                if not same(payload.get(key), value):
                    return None, "incompatible_metadata:" + key
        if environment is not None and any(config.get(k) != environment.get(k) for k in ENVIRONMENT_KEYS):
            return None, "incompatible_environment"
        if source_fingerprint(directory / "source") != source_hash or sha256_file(directory / "source/plan.json") != plan_hash:
            return None, "source_or_plan_snapshot_mismatch"
        split = json.loads((directory / "split_indices.json").read_text(encoding="utf-8"))
        split_hash = split.pop("split_sha256", None)
        if not isinstance(split_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", split_hash) or canonical_hash(split) != split_hash:
            return None, "invalid_split_snapshot"
        if config.get("split_sha256") != split_hash or result.get("split_sha256") != split_hash:
            return None, "split_hash_mismatch"
        if len(split.get("train_indices", [])) != 45000 or len(split.get("val_indices", [])) != 5000 or set(split["train_indices"] + split["val_indices"]) != set(range(50000)):
            return None, "invalid_split_indices"
        epochs = expected["epochs"]
        if result.get("epochs_completed") != epochs or result.get("epochs_requested") != epochs:
            return None, "incomplete_epochs"
        with (directory / "history.csv").open(encoding="utf-8-sig", newline="") as stream:
            history = list(csv.DictReader(stream))
        if len(history) != epochs or [int(row["epoch"]) for row in history] != list(range(1, epochs + 1)):
            return None, "incomplete_history"
        for row in history:
            for key in ("train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr"):
                row[key] = float(row[key])
                if not math.isfinite(row[key]) or row[key] < 0 or ("accuracy" in key and row[key] > 1):
                    return None, "invalid_history_metric:" + key
            row["epoch"] = int(row["epoch"])
            for key, size in (("train_samples", 45000), ("val_samples", 5000)):
                count = int(row[key])
                if count != size and not smoke:
                    return None, "incomplete_samples"
                if smoke and not 0 < count <= expected["batch_size"] * 2:
                    return None, "invalid_debug_samples"
        best = max(history, key=lambda row: row["val_accuracy"])
        if result.get("best_epoch") != best["epoch"] or not same(result.get("val_accuracy"), best["val_accuracy"]) or not same(result.get("val_loss"), best["val_loss"]):
            return None, "best_checkpoint_selection_mismatch"
        if not same(result.get("verified_val_accuracy"), result["val_accuracy"]) or not math.isclose(float(result.get("verified_val_loss", -1)), result["val_loss"], rel_tol=1e-8, abs_tol=1e-5):
            return None, "reloaded_checkpoint_metric_mismatch"
        for key in ("val_accuracy", "val_loss", "clean_train_accuracy", "clean_train_loss"):
            value = result.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or ("accuracy" in key and value > 1):
                return None, "invalid_result_metric:" + key
        if not smoke and any(result.get(key) != size for key, size in (("train_samples", 45000), ("val_samples", 5000), ("clean_train_samples", 45000))):
            return None, "incomplete_result_samples"
        return {"task": task, "config": config, "result": result, "history": history, "directory": directory}, "completed"
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        return None, "invalid_files:" + type(error).__name__


def find_completed(task_dir, task, plan_hash, source_hash, smoke=False, environment=None):
    status = "missing"
    for directory in reversed(attempt_directories(task_dir)):
        record, reason = validate_attempt(directory, task, plan_hash, source_hash, smoke, environment)
        if record is not None:
            return record, "completed"
        if status == "missing":
            status = reason
    return None, status


def collect_records(output_root, plan_hash, source_hash, smoke=False, environment=None):
    records, statuses = {}, {}
    for augmentation in AUGMENTATIONS:
        for schedule in SCHEDULES:
            for seed in SEEDS:
                task = (augmentation, schedule, seed)
                record, status = find_completed(task_directory(output_root, task), task, plan_hash, source_hash, smoke, environment)
                statuses[task] = status
                if record is not None:
                    records[task] = record
    return records, statuses


def validate_record_cohort(records):
    """三种子配对比较还要求同划分、同一种子有相同基础模型初始化。"""
    if len({r["result"]["split_sha256"] for r in records.values()}) > 1:
        raise ValueError("完成记录使用了不同训练／验证划分")
    for seed in SEEDS:
        initial = {r["result"].get("initial_weights_sha256") for t, r in records.items() if t[2] == seed}
        if any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h) for h in initial) or len(initial) > 1:
            raise ValueError(f"seed{seed}记录缺少相同基础模型初始化的证据")


def read_environment(output_root, source_hash=None, plan_hash=None, smoke=False):
    path = Path(output_root) / "study_environment.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    environment = payload["environment"]
    if set(environment) != set(ENVIRONMENT_KEYS) or canonical_hash(environment) != payload.get("environment_sha256"):
        raise ValueError("研究环境冻结文件的结构或哈希不正确")
    if source_hash is not None and payload.get("source_sha256") != source_hash:
        raise ValueError("当前源码与冻结研究不同；使用新输出目录")
    if plan_hash is not None and payload.get("protocol_sha256") != plan_hash:
        raise ValueError("当前计划与冻结研究不同；使用新输出目录")
    if payload.get("debug_subset") is not smoke:
        raise ValueError("调试与正式研究禁止共用输出目录")
    return environment


def choose_candidate(records, tasks, kind):
    missing = [task for task in tasks if task not in records]
    if missing:
        raise ValueError(f"阶段证据不完整，缺少{len(missing)}个任务；不会用少量种子解锁选择")
    candidates = SCHEDULES if kind == "schedule" else AUGMENTATIONS[1:]
    statistics_rows = []
    for candidate in candidates:
        selected = [records[t]["result"] for t in tasks if (t[1] if kind == "schedule" else t[0]) == candidate]
        if len(selected) != 3:
            raise ValueError("每个候选必须包含三个预定种子")
        values = [r["val_accuracy"] for r in selected]
        statistics_rows.append({"candidate": candidate, "n": 3, "val_accuracy_mean": statistics.mean(values), "val_accuracy_sd": statistics.stdev(values), "val_loss_mean": statistics.mean(r["val_loss"] for r in selected)})
    ordered = sorted(statistics_rows, key=lambda r: (-r["val_accuracy_mean"], r["val_loss_mean"], candidates.index(r["candidate"])))
    return ordered[0]["candidate"], statistics_rows


def evidence_for(output_root, tasks, records):
    evidence = []
    for task in sorted(tasks):
        record = records[task]
        directory = record["directory"]
        evidence.append({"augmentation": task[0], "schedule": task[1], "training_seed": task[2], "attempt": directory.resolve().relative_to(Path(output_root).resolve()).as_posix(),
                         "config_sha256": sha256_file(directory / "config.json"), "result_sha256": sha256_file(directory / "result.json"), "history_sha256": sha256_file(directory / "history.csv"),
                         "checkpoint_sha256": sha256_file(directory / "best_model.pt"), "split_sha256": record["result"]["split_sha256"],
                         "initial_weights_sha256": record["result"]["initial_weights_sha256"]})
    return evidence


def selection_payload(output_root, stage, records, source_hash, plan_hash, environment, smoke=False):
    validate_record_cohort(records)
    previous = None
    if stage == 1:
        tasks, kind = stage_tasks(1), "schedule"
    elif stage == 2:
        previous = load_selection(output_root, 1, records, source_hash, plan_hash, environment, smoke)
        if previous is None:
            raise ValueError("阶段1选择尚未冻结")
        tasks, kind = stage_tasks(2, previous["selected_schedule"]), "augmentation"
    else:
        raise ValueError("只有阶段1/2有选择冻结文件")
    selected, stats = choose_candidate(records, tasks, kind)
    evidence = evidence_for(output_root, tasks, records)
    payload = {"schema_version": 1, "stage": stage, "debug_subset": smoke, "selection_kind": kind,
               "selected_schedule": selected if stage == 1 else previous["selected_schedule"], "selected_augmentation": selected if stage == 2 else None,
               "candidate_statistics": stats, "required_seeds": list(SEEDS), "rule": "max three-seed mean best validation accuracy; exact tie min mean unsmoothed CE; fixed candidate order",
               "source_sha256": source_hash, "protocol_sha256": plan_hash, "environment_sha256": canonical_hash(environment),
               "evidence": evidence, "inputs_sha256": canonical_hash(evidence), "selection_stage1_sha256": previous["selection_sha256"] if previous else None,
               "interpretation": "debug pipeline choice, never a formal recommendation" if smoke else "validation-selected exploratory extension; not a test-driven choice"}
    if stage == 2:
        means = {a: statistics.mean(records[a, previous["selected_schedule"], s]["result"]["val_accuracy"] for s in SEEDS) for a in ("base", selected)}
        payload["selected_gain_vs_base_pp"] = 100 * (means[selected] - means["base"])
        payload["selection_includes_only_added_augmentations"] = True
    payload["selection_sha256"] = canonical_hash(payload)
    return payload


def load_selection(output_root, stage, records, source_hash, plan_hash, environment, smoke=False):
    path = Path(output_root) / f"selection_stage{stage}.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = selection_payload(output_root, stage, records, source_hash, plan_hash, environment, smoke)
    if payload != expected:
        raise ValueError(f"阶段{stage}冻结选择与当前证据不一致；保留原文件，不会静默重新选胜者")
    return payload


def freeze_selection(output_root, stage, records, source_hash, plan_hash, environment, smoke=False):
    existing = load_selection(output_root, stage, records, source_hash, plan_hash, environment, smoke)
    if existing is not None:
        return existing
    payload = selection_payload(output_root, stage, records, source_hash, plan_hash, environment, smoke)
    path = Path(output_root) / f"selection_stage{stage}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write("\n")
    return payload


def probe_environment(device, num_workers):
    code = "import json,torch,torchvision; d=" + repr(device) + "; assert d!='cuda' or torch.cuda.is_available(),'CUDA unavailable'; print(json.dumps(dict(gpu_name=torch.cuda.get_device_name(0) if d=='cuda' else None,torch_version=str(torch.__version__),torchvision_version=str(torchvision.__version__),device=d,num_workers=" + str(num_workers) + ")))"
    return json.loads(subprocess.check_output([sys.executable, "-c", code], text=True, encoding="utf-8", errors="replace"))


def append_event(output_root, event):
    with (Path(output_root) / "queue_events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **event}, ensure_ascii=False) + "\n")


def launch(args, task, output_root):
    task_dir = task_directory(output_root, task)
    attempts = attempt_directories(task_dir)
    number = max((int(p.name.split("_")[1]) for p in attempts), default=0) + 1
    attempt = task_dir / f"attempt_{number:03d}"
    attempt.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-u", str(ROOT / "train_extension.py"), "--augmentation", task[0], "--schedule", task[1], "--seed", str(task[2]),
               "--output-dir", str(attempt), "--plan", str(args.plan), "--data-dir", str(args.data_dir), "--device", args.device,
               "--num-workers", str(args.num_workers), "--cpu-threads", str(args.cpu_threads)]
    if args.smoke: command.append("--smoke")
    process = None
    append_event(output_root, {"event": "started", "task": task, "attempt": str(attempt), "command": command})
    try:
        environment = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        with (attempt / "terminal.log").open("x", encoding="utf-8") as log:
            log.write(json.dumps(command, ensure_ascii=False) + "\n"); log.flush()
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for line in process.stdout:
                print(line, end="", flush=True); log.write(line); log.flush()
            if process.wait() != 0:
                raise RuntimeError(f"训练子进程退出码{process.returncode}")
        return attempt
    except BaseException as error:
        if process is not None and process.poll() is None:
            process.terminate(); process.wait()
        write_json(attempt / "failure.json", {"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed", "error": str(error), "traceback": traceback.format_exc(), "command": command})
        append_event(output_root, {"event": "failed", "task": task, "attempt": str(attempt), "error": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "1", "2", "3"), default="all")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--plan", type=Path, default=ROOT / "experiments/plan.json")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.num_workers < 0 or args.cpu_threads <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("num-workers须非负，cpu-threads/limit须为正整数")
    args.plan = args.plan.resolve(); args.data_dir = args.data_dir.resolve()
    plan, plan_hash = read_plan(args.plan)
    source_hash = source_fingerprint()
    output_root = args.output_root.resolve() if args.output_root else ROOT / "outputs" / ("extension_smoke" if args.smoke else "extension")
    environment = read_environment(output_root, source_hash, plan_hash, args.smoke)
    records, statuses = collect_records(output_root, plan_hash, source_hash, args.smoke, environment)
    # 已冻结阶段的证据若被修改，先阻断，不能先补跑再静默改变选择。
    load_selection(output_root, 1, records, source_hash, plan_hash, environment or {}, args.smoke)
    load_selection(output_root, 2, records, source_hash, plan_hash, environment or {}, args.smoke)
    requested = (1, 2, 3) if args.stage == "all" else (int(args.stage),)
    if args.dry_run:
        first = load_selection(output_root, 1, records, source_hash, plan_hash, environment or {}, args.smoke)
        second = load_selection(output_root, 2, records, source_hash, plan_hash, environment or {}, args.smoke)
        for stage in requested:
            if stage > 1 and first is None or stage == 3 and second is None:
                print(f"Stage {stage}: locked; waiting for preceding complete three-seed evidence and frozen selection")
                continue
            tasks = stage_tasks(stage, first["selected_schedule"] if first else None, second["selected_augmentation"] if second else None)
            print(f"Stage {stage}: " + json.dumps([{"task": t, "status": statuses[t]} for t in tasks], ensure_ascii=False))
        print("Dry run: no output files written; total unique formal study size after selection=24")
        return
    actual_environment = probe_environment(args.device, args.num_workers)
    if environment is not None and environment != actual_environment:
        raise ValueError("设备、版本或workers与研究环境不一致；使用新输出根目录")
    output_root.mkdir(parents=True, exist_ok=True)
    if environment is None:
        if records or any(output_root.glob("*/*/seed*/attempt_*/config.json")):
            raise ValueError("输出目录含记录却没有冻结环境；请检查来源，不会自动混组")
        environment = actual_environment
        with (output_root / "study_environment.json").open("x", encoding="utf-8") as stream:
            json.dump({"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(), "environment": environment, "environment_sha256": canonical_hash(environment), "source_sha256": source_hash, "protocol_sha256": plan_hash, "debug_subset": args.smoke}, stream, ensure_ascii=False, indent=2); stream.write("\n")
    launched = 0
    try:
        for stage in requested:
            records, statuses = collect_records(output_root, plan_hash, source_hash, args.smoke, environment)
            first = freeze_selection(output_root, 1, records, source_hash, plan_hash, environment, args.smoke) if stage > 1 else None
            second = freeze_selection(output_root, 2, records, source_hash, plan_hash, environment, args.smoke) if stage > 2 else None
            tasks = stage_tasks(stage, first["selected_schedule"] if first else None, second["selected_augmentation"] if second else None)
            for task in tasks:
                if task in records:
                    print("Skip compatible completed: " + str(task), flush=True); continue
                if args.limit is not None and launched >= args.limit:
                    print("Reached task limit; partial evidence cannot unlock a selection", flush=True); return
                print(f"Stage {stage}: starting {task}", flush=True)
                attempt = launch(args, task, output_root); launched += 1
                record, status = validate_attempt(attempt, task, plan_hash, source_hash, args.smoke, environment)
                if record is None:
                    write_json(attempt / "failure.json", {"status": "failed", "error": "Post-training validation: " + status})
                    raise ValueError("训练结束但证据校验失败：" + status)
                records[task] = record
                append_event(output_root, {"event": "completed", "task": task, "attempt": str(attempt)})
            if stage in (1, 2):
                frozen = freeze_selection(output_root, stage, records, source_hash, plan_hash, environment, args.smoke)
                print("Frozen selection: " + json.dumps({"stage": stage, "schedule": frozen["selected_schedule"], "augmentation": frozen["selected_augmentation"], "debug_subset": args.smoke}, ensure_ascii=False), flush=True)
    finally:
        from summarize_stages import summarize
        summarize(output_root, args.plan, smoke=args.smoke, no_plots=args.no_plots)


if __name__ == "__main__":
    main()
