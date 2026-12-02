"""执行12次注意力消融；完整证据、共享初始化与环境一致后才允许排名。"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import traceback

from protocol import ROOT, GROUPS, SEEDS, read_plan, recipe_settings, sha256_file, source_fingerprint, write_json

ENVIRONMENT_KEYS = ("gpu_name", "torch_version", "torchvision_version", "device", "num_workers")
CATDOG_METRICS = ("cat_recall", "dog_recall", "cat_f1", "dog_f1", "cat_dog_mean_recall", "cat_dog_mean_f1", "cat_dog_confusion_rate")


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def same(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isfinite(left) and math.isfinite(right) and math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12)
    return left == right


def tasks():
    """每个种子内预先打乱四组，顺序独立于训练随机源。"""
    rng = random.Random(20261126)
    ordered = []
    for seed in SEEDS:
        groups = list(GROUPS); rng.shuffle(groups)
        ordered.extend((group, seed) for group in groups)
    return ordered


def task_directory(output_root, task):
    return Path(output_root) / task[0] / f"seed{task[1]}"


def attempt_directories(task_dir):
    return sorted((p for p in Path(task_dir).glob("attempt_*") if p.is_dir() and re.fullmatch(r"attempt_\d+", p.name)), key=lambda p: int(p.name.split("_")[1]))


def validate_selected_metrics(directory, result):
    """从完整十分类混淆矩阵复算辅助指标，防止只把猫狗互分当作二分类。"""
    metrics = json.loads((directory / "selected_validation_metrics.json").read_text(encoding="utf-8"))
    matrix = metrics["confusion_matrix"]
    if len(matrix) != 10 or any(len(row) != 10 or any(type(v) is not int or v < 0 for v in row) for row in matrix):
        raise ValueError("invalid selected validation confusion matrix")
    samples = sum(sum(row) for row in matrix)
    if samples != result["val_samples"] or samples != metrics["samples"] or not samples:
        raise ValueError("selected validation sample mismatch")
    correct = sum(matrix[i][i] for i in range(10))
    if metrics["correct"] != correct or not same(metrics["accuracy"], correct / samples) or not same(result["verified_val_accuracy"], correct / samples):
        raise ValueError("selected validation accuracy mismatch")
    if not same(metrics["loss"], result["verified_val_loss"]):
        raise ValueError("selected validation CE mismatch")
    per_class = []
    for i in range(10):
        support = sum(matrix[i]); predicted = sum(row[i] for row in matrix); tp = matrix[i][i]
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        values = {"class_id": i, "support": support, "true_positive": tp, "predicted_count": predicted,
                  "precision": precision, "recall": recall, "class_accuracy": recall, "f1": f1}
        per_class.append(values)
    if len(metrics["per_class"]) != 10 or any(not same(metrics["per_class"][i].get(k), v) for i, row in enumerate(per_class) for k, v in row.items()):
        raise ValueError("selected validation per-class mismatch")
    with (directory / "selected_val_per_class.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    if len(csv_rows) != 10 or any(not same(float(csv_rows[i][k]), v) for i, row in enumerate(per_class) for k, v in row.items()):
        raise ValueError("selected validation per-class CSV mismatch")
    cat, dog = per_class[3], per_class[5]
    support = cat["support"] + dog["support"]
    expected = {"cat_recall": cat["recall"], "dog_recall": dog["recall"], "cat_f1": cat["f1"], "dog_f1": dog["f1"],
                "cat_dog_mean_recall": (cat["recall"] + dog["recall"]) / 2,
                "cat_dog_mean_f1": (cat["f1"] + dog["f1"]) / 2,
                "cat_dog_confusion_rate": (matrix[3][5] + matrix[5][3]) / support if support else 0.0,
                "cat_support": cat["support"], "dog_support": dog["support"], "cat_to_dog": matrix[3][5], "dog_to_cat": matrix[5][3]}
    if any(not same(metrics.get(k), v) or not same(result.get("selected_val_" + k), v) for k, v in expected.items()):
        raise ValueError("selected validation cat/dog mismatch")


def validate_attempt(directory, task, plan_hash, source_hash, smoke=False, environment=None):
    directory = Path(directory)
    expected = recipe_settings(*task, smoke=smoke)
    try:
        assets = ("config.json", "result.json", "history.csv", "best_model.pt", "last_checkpoint.pt", "training_curves.png", "split_indices.json", "source/plan.json", "selected_validation_metrics.json", "selected_val_per_class.csv")
        if any(not (directory / name).is_file() or not (directory / name).stat().st_size for name in assets):
            return None, "incomplete"
        if (directory / "failure.json").exists():
            return None, "failed_attempt"
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        if result.get("status") != "completed":
            return None, "not_completed"
        if result.get("checkpoint_sha256") != sha256_file(directory / "best_model.pt"):
            return None, "checkpoint_hash_mismatch"
        for key, value in expected.items():
            if not same(config.get(key), value):
                return None, "incompatible_config:" + key
        for payload in (config, result):
            for key, value in (("source_sha256", source_hash), ("protocol_sha256", plan_hash), ("group", task[0]), ("training_seed", task[1]), ("debug_subset", smoke)):
                if not same(payload.get(key), value):
                    return None, "incompatible_metadata:" + key
        for key in ("initial_weights_sha256", "shared_initial_weights_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", str(result.get(key, ""))) or result.get(key) != config.get(key):
                return None, "invalid_initialization:" + key
        if environment is not None and any(config.get(k) != environment.get(k) for k in ENVIRONMENT_KEYS):
            return None, "incompatible_environment"
        if source_fingerprint(directory / "source") != source_hash or sha256_file(directory / "source/plan.json") != plan_hash:
            return None, "source_or_plan_snapshot_mismatch"
        split = json.loads((directory / "split_indices.json").read_text(encoding="utf-8"))
        split_hash = split.pop("split_sha256", None)
        if not isinstance(split_hash, str) or canonical_hash(split) != split_hash or split_hash != expected["split_sha256"]:
            return None, "invalid_split_snapshot"
        if config.get("split_sha256") != split_hash or result.get("split_sha256") != split_hash:
            return None, "split_hash_mismatch"
        combined = split.get("train_indices", []) + split.get("val_indices", [])
        if len(split.get("train_indices", [])) != 45000 or len(split.get("val_indices", [])) != 5000 or any(type(i) is not int for i in combined) or set(combined) != set(range(50000)):
            return None, "invalid_split_indices"
        epochs = expected["epochs"]
        if result.get("epochs_completed") != epochs or result.get("epochs_requested") != epochs:
            return None, "incomplete_epochs"
        with (directory / "history.csv").open(encoding="utf-8-sig", newline="") as stream:
            history = list(csv.DictReader(stream))
        if len(history) != epochs or [int(r["epoch"]) for r in history] != list(range(1, epochs + 1)):
            return None, "incomplete_history"
        for row in history:
            row["epoch"] = int(row["epoch"])
            for key in ("train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr", *["val_" + m for m in CATDOG_METRICS]):
                row[key] = float(row[key])
                if not math.isfinite(row[key]) or row[key] < 0:
                    return None, "invalid_history_metric:" + key
                if key not in ("train_loss", "val_loss", "lr") and row[key] > 1:
                    return None, "invalid_history_ratio:" + key
            for key, size in (("train_samples", 45000), ("val_samples", 5000)):
                count = int(row[key])
                if (not smoke and count != size) or (smoke and not 0 < count <= expected["batch_size"] * 2):
                    return None, "incomplete_sample_counts"
        best = max(history, key=lambda r: r["val_accuracy"])
        if result.get("best_epoch") != best["epoch"] or not same(result.get("val_accuracy"), best["val_accuracy"]) or not same(result.get("val_loss"), best["val_loss"]):
            return None, "best_checkpoint_selection_mismatch"
        if not same(result.get("verified_val_accuracy"), result["val_accuracy"]) or not math.isclose(float(result.get("verified_val_loss", -1)), result["val_loss"], rel_tol=1e-8, abs_tol=1e-5):
            return None, "reloaded_checkpoint_metric_mismatch"
        for metric in CATDOG_METRICS:
            if not same(result.get("selected_val_" + metric), best["val_" + metric]):
                return None, "selected_catdog_metric_mismatch:" + metric
        for key in ("val_accuracy", "val_loss", "clean_train_accuracy", "clean_train_loss", "training_validation_seconds", "end_to_end_seconds"):
            value = result.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or ("accuracy" in key and value > 1):
                return None, "invalid_result_metric:" + key
        if not smoke and any(result.get(key) != n for key, n in (("train_samples", 45000), ("val_samples", 5000), ("clean_train_samples", 45000))):
            return None, "incomplete_result_samples"
        if type(result.get("parameters")) is not int or result["parameters"] <= 0 or result["parameters"] != config.get("parameters"):
            return None, "invalid_parameters"
        validate_selected_metrics(directory, result)
        return {"task": task, "config": config, "result": result, "history": history, "directory": directory}, "completed"
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        return None, "invalid_files:" + type(error).__name__


def find_completed(task_dir, task, plan_hash, source_hash, smoke=False, environment=None):
    reason = "missing"
    for directory in reversed(attempt_directories(task_dir)):
        record, current = validate_attempt(directory, task, plan_hash, source_hash, smoke, environment)
        if record:
            return record, "completed"
        if reason == "missing": reason = current
    return None, reason


def collect_records(output_root, plan_hash, source_hash, smoke=False, environment=None):
    records, statuses = {}, {}
    for group in GROUPS:
        for seed in SEEDS:
            task = group, seed
            record, status = find_completed(task_directory(output_root, task), task, plan_hash, source_hash, smoke, environment)
            statuses[task] = status
            if record: records[task] = record
    return records, statuses


def validate_record_cohort(records):
    if len({r["result"]["split_sha256"] for r in records.values()}) > 1:
        raise ValueError("记录混用了数据划分")
    for seed in SEEDS:
        hashes = {r["result"].get("shared_initial_weights_sha256") for t, r in records.items() if t[1] == seed}
        if any(not re.fullmatch(r"[0-9a-f]{64}", str(h)) for h in hashes) or len(hashes) > 1:
            raise ValueError(f"seed{seed}共享卷积／分类头初始化不一致")
        # 若训练器提供分支初始哈希，通道／空间共有分支也必须配对。
        for branch, groups in (("channel", ("M10", "M11")), ("spatial", ("M01", "M11"))):
            values = [records[g, seed]["result"].get(branch + "_initial_weights_sha256") for g in groups if (g, seed) in records]
            if any(v is not None for v in values) and (any(not re.fullmatch(r"[0-9a-f]{64}", str(v)) for v in values) or len(set(values)) > 1):
                raise ValueError(f"seed{seed}{branch}分支初始化不一致")


def read_environment(output_root, source_hash=None, plan_hash=None, smoke=False):
    path = Path(output_root) / "study_environment.json"
    if not path.exists(): return None
    payload = json.loads(path.read_text(encoding="utf-8")); environment = payload["environment"]
    if set(environment) != set(ENVIRONMENT_KEYS) or canonical_hash(environment) != payload.get("environment_sha256"):
        raise ValueError("环境冻结文件结构或哈希不正确")
    if source_hash is not None and payload.get("source_sha256") != source_hash:
        raise ValueError("源码与冻结研究不一致；应使用新输出目录")
    if plan_hash is not None and payload.get("protocol_sha256") != plan_hash:
        raise ValueError("协议与冻结研究不一致；应使用新输出目录")
    if payload.get("debug_subset") is not smoke:
        raise ValueError("调试与正式输出不能混用")
    return environment


def probe_environment(device, num_workers):
    code = "import json,torch,torchvision; d=" + repr(device) + "; assert d!='cuda' or torch.cuda.is_available(),'CUDA unavailable'; print(json.dumps(dict(gpu_name=torch.cuda.get_device_name(0) if d=='cuda' else None,torch_version=str(torch.__version__),torchvision_version=str(torchvision.__version__),device=d,num_workers=" + str(num_workers) + ")))"
    return json.loads(subprocess.check_output([sys.executable, "-c", code], text=True, encoding="utf-8", errors="replace"))


def append_event(output_root, event):
    with (Path(output_root) / "queue_events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **event}, ensure_ascii=False) + "\n")


def launch(args, task, output_root):
    task_dir = task_directory(output_root, task)
    number = max((int(p.name.split("_")[1]) for p in attempt_directories(task_dir)), default=0) + 1
    attempt = task_dir / f"attempt_{number:03d}"
    attempt.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-u", str(ROOT / "train_attention.py"), "--group", task[0], "--seed", str(task[1]),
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
            if process.wait(): raise RuntimeError(f"训练子进程退出码{process.returncode}")
        return attempt
    except BaseException as error:
        if process is not None and process.poll() is None:
            process.terminate(); process.wait()
        write_json(attempt / "failure.json", {"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed", "error": str(error), "traceback": traceback.format_exc(), "command": command})
        append_event(output_root, {"event": "failed", "task": task, "attempt": str(attempt), "error": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--plan", type=Path, default=ROOT / "experiments/plan.json")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-plots", action="store_true", help="仅跳过汇总图，保留每次训练曲线")
    args = parser.parse_args()
    if args.num_workers < 0 or args.cpu_threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("num-workers非负，cpu-threads/limit必须为正整数")
    args.plan = args.plan.resolve(); args.data_dir = args.data_dir.resolve()
    _, plan_hash = read_plan(args.plan); source_hash = source_fingerprint()
    root = args.output_root.resolve() if args.output_root else ROOT / "outputs" / ("attention_smoke" if args.smoke else "attention")
    environment = read_environment(root, source_hash, plan_hash, args.smoke)
    records, statuses = collect_records(root, plan_hash, source_hash, args.smoke, environment)
    validate_record_cohort(records)
    if args.dry_run:
        print(json.dumps([{"task": t, "status": statuses[t]} for t in tasks()], ensure_ascii=False))
        print("Dry run: 12 fixed tasks; no output files written")
        return
    actual = probe_environment(args.device, args.num_workers)
    if environment is not None and actual != environment:
        raise ValueError("设备、软件或workers改变；应使用新研究输出目录")
    root.mkdir(parents=True, exist_ok=True)
    if environment is None:
        if records or any(root.glob("*/seed*/attempt_*/config.json")):
            raise ValueError("存在训练记录但缺少有效冻结环境，禁止自动混用")
        environment = actual
        with (root / "study_environment.json").open("x", encoding="utf-8") as stream:
            json.dump({"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(), "environment": environment,
                       "environment_sha256": canonical_hash(environment), "source_sha256": source_hash, "protocol_sha256": plan_hash,
                       "debug_subset": args.smoke}, stream, ensure_ascii=False, indent=2); stream.write("\n")
    launched = 0
    try:
        for task in tasks():
            if task in records:
                print("Skip compatible completed: " + str(task), flush=True); continue
            if args.limit is not None and launched >= args.limit:
                print("Reached task limit; partial study cannot produce formal ranking", flush=True); break
            print(f"Starting {task} ({len(records)+1}/12)", flush=True)
            attempt = launch(args, task, root); launched += 1
            record, status = validate_attempt(attempt, task, plan_hash, source_hash, args.smoke, environment)
            if record is None:
                write_json(attempt / "failure.json", {"status": "failed", "error": "Post-training evidence validation: " + status})
                raise ValueError("训练完成但证据校验失败：" + status)
            records[task] = record; validate_record_cohort(records)
            append_event(root, {"event": "completed", "task": task, "attempt": str(attempt)})
    finally:
        from summarize_attention import summarize
        summarize(root, args.plan, smoke=args.smoke, no_plots=args.no_plots)


if __name__ == "__main__":
    main()
