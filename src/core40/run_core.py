"""按固定计划顺序执行核心实验；重启队列时跳过已校验完成的任务。"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_FILES = ("cifar_download.py", "data.py", "model.py", "train.py")
REQUIRED_ASSETS = ("config.json", "history.csv", "training_curves.png", "best_model.pt", "result.json")


def current_source_sha256(project_dir=PROJECT_DIR):
    digest = hashlib.sha256()
    for name in sorted(SOURCE_FILES):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update((Path(project_dir) / name).read_bytes() + b"\0")
    return digest.hexdigest()


def load_plan(path):
    raw = Path(path).read_bytes()
    plan = json.loads(raw)
    groups, seeds, runs = plan["groups"], plan["execution"]["training_seeds"], plan["scheduled_runs"]
    if len(groups) != 8 or len(seeds) != 3 or len(set(seeds)) != 3 or len(runs) != 24:
        raise ValueError("核心计划必须包含8组、3个不同训练种子和24个任务。")
    combinations = set(itertools.product((0, 1), repeat=3))
    if {(g["A"], g["D"], g["W"]) for g in groups} != combinations:
        raise ValueError("计划没有覆盖三个因素的全部8种组合。")
    by_id = {g["id"]: g for g in groups}
    if len(by_id) != 8 or any(g["id"] != f"G{g['A']}{g['D']}{g['W']}" for g in groups):
        raise ValueError("组编号必须与A/D/W开关对应，例如G101。")
    if plan["dataset"]["split_seed"] != 42:
        raise ValueError("本轮核心实验的数据划分种子必须固定为42。")
    required_training = {"epochs": 40, "batch_size": 128, "optimizer": "Adam", "learning_rate": 0.001, "hidden_features": 128, "scheduler": None, "early_stopping": False}
    if any(plan["training"].get(key) != value for key, value in required_training.items()):
        raise ValueError("本发布包的核心训练协议必须为40轮、batch128、Adam、lr0.001、隐藏128，不使用调度器或早停。")
    for factor, off, on in (("D", 0.0, 0.3), ("W", 0.0, 1e-4)):
        if plan["factors"][factor]["off"] != off or plan["factors"][factor]["on"] != on:
            raise ValueError(f"因素{factor}的强度与核心协议不一致。")
    expected_pairs = set(itertools.product(by_id, seeds))
    if {(r["group"], r["training_seed"]) for r in runs} != expected_pairs:
        raise ValueError("任务缺失、重复，或使用了未定义的训练种子。")
    if [r["order"] for r in runs] != list(range(1, 25)):
        raise ValueError("任务执行顺序必须连续且唯一。")
    for run in runs:
        g = by_id[run["group"]]
        expected = (bool(g["A"]), 0.3 if g["D"] else 0.0, 1e-4 if g["W"] else 0.0)
        actual = (run["augment"], run["dropout"], run["weight_decay"])
        if run["split_seed"] != 42 or actual != expected:
            raise ValueError(f"任务参数与核心协议不一致: {run['group']}")
    return plan, hashlib.sha256(raw).hexdigest()


def expected_settings(plan, run, smoke=False, batch_size=16, num_workers=None, device=None):
    settings = {
        "group": run["group"], "training_seed": run["training_seed"], "split_seed": run["split_seed"],
        "augment": run["augment"], "dropout": run["dropout"], "weight_decay": run["weight_decay"],
        "epochs": 1 if smoke else plan["training"]["epochs"],
        "batch_size": batch_size if smoke else plan["training"]["batch_size"],
        "lr": plan["training"]["learning_rate"], "debug_subset": smoke,
        "max_train_batches": 2 if smoke else None, "max_val_batches": 2 if smoke else None,
    }
    if num_workers is not None:
        settings["num_workers"] = num_workers
    if device is not None:
        settings["requested_device"] = device
    if plan["dataset"].get("split_sha256"):
        settings["split_sha256"] = plan["dataset"]["split_sha256"]
    return settings


def _same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)
    return a == b


def validate_attempt(directory, expected, protocol_hash, source_hash):
    """只认可文件、配置、样本数与检查点选模记录一致的已完成实验。"""
    directory = Path(directory)
    try:
        if any(not (directory / name).is_file() or (directory / name).stat().st_size == 0 for name in REQUIRED_ASSETS):
            return None, "incomplete"
        result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if result.get("status") != "completed":
            return None, "failed"
        for key, value in expected.items():
            actual = config.get(key, config.get("seed") if key == "training_seed" else None)
            if not _same(actual, value):
                return None, f"incompatible_config:{key}"
        for data in (config, result):
            if data.get("protocol_sha256") != protocol_hash or data.get("source_sha256") != source_hash:
                return None, "incompatible_fingerprint"
            for key in ("group", "training_seed", "split_seed", "debug_subset"):
                if not _same(data.get(key), expected[key]):
                    return None, f"incompatible_result:{key}"
        split_hash = result.get("split_sha256", "")
        if not re.fullmatch(r"[0-9a-f]{64}", split_hash) or split_hash != config.get("split_sha256"):
            return None, "incompatible_split_hash"
        epochs = expected["epochs"]
        if result.get("epochs_completed") != epochs or result.get("epochs_requested") != epochs:
            return None, "incomplete_epochs"
        for key in ("val_accuracy", "val_loss", "clean_train_accuracy", "clean_train_loss", "training_validation_seconds", "end_to_end_seconds"):
            value = result.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                return None, f"invalid_metric:{key}"
        if result["val_accuracy"] > 1 or result["clean_train_accuracy"] > 1:
            return None, "invalid_accuracy_scale"
        with (directory / "history.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != epochs or [int(r["epoch"]) for r in rows] != list(range(1, epochs + 1)):
            return None, "incomplete_history"
        best = max(rows, key=lambda row: float(row["val_accuracy"]))
        if int(best["epoch"]) != result["best_epoch"] or not _same(float(best["val_accuracy"]), result["val_accuracy"]) or not _same(float(best["val_loss"]), result["val_loss"]):
            return None, "checkpoint_selection_mismatch"
        if not expected["debug_subset"]:
            if any(int(row["train_samples"]) != 45000 or int(row["val_samples"]) != 5000 for row in rows):
                return None, "incomplete_sample_counts"
            for key, count in (("train_samples", 45000), ("val_samples", 5000), ("clean_train_samples", 45000)):
                if result.get(key) != count:
                    return None, f"incomplete_samples:{key}"
        result["_attempt_dir"] = str(directory)
        result["_config"] = config
        return result, "completed"
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        return None, f"invalid_files:{type(error).__name__}"


def attempt_directories(task_dir):
    return sorted(
        (p for p in Path(task_dir).glob("attempt_*") if p.is_dir() and re.fullmatch(r"attempt_\d+", p.name)),
        key=lambda p: int(p.name.split("_")[1]),
    )


def find_completed(task_dir, expected, protocol_hash, source_hash):
    attempts = attempt_directories(task_dir)
    reason = "missing"
    for attempt in reversed(attempts):
        result, current_reason = validate_attempt(attempt, expected, protocol_hash, source_hash)
        if result is not None:
            return result, "completed"
        if current_reason == "incomplete" and (attempt / "failure.json").is_file():
            try:
                failure = json.loads((attempt / "failure.json").read_text(encoding="utf-8"))
                if failure.get("status") in ("failed", "interrupted"):
                    current_reason = failure["status"]
            except (OSError, ValueError):
                pass
        if reason == "missing":
            reason = current_reason
    return None, reason


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_command(plan, run, expected, output_dir, split_file, protocol_hash, device, num_workers, protocol_file=None):
    command = [
        sys.executable, "-u", str(PROJECT_DIR / "train.py"),
        "--seed", str(run["training_seed"]), "--split-seed", str(run["split_seed"]),
        "--split-file", str(split_file), "--group", run["group"],
        "--dropout", str(run["dropout"]), "--weight-decay", str(run["weight_decay"]),
        "--epochs", str(expected["epochs"]), "--batch-size", str(expected["batch_size"]),
        "--lr", str(expected["lr"]), "--device", device, "--num-workers", str(num_workers),
        "--protocol-sha256", protocol_hash,
        "--protocol-file", str(protocol_file or PROJECT_DIR / "experiments" / "plan.json"),
        "--output-dir", str(output_dir),
    ]
    if run["augment"]:
        command.append("--augment")
    if expected["debug_subset"]:
        command.extend(["--max-train-batches", "2", "--max-val-batches", "2"])
    return command


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PROJECT_DIR / "experiments" / "plan.json")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="仅检查流程：1轮、每阶段2批次；独立调试目录")
    parser.add_argument("--batch-size", type=int, help="仅用于--smoke，默认16；正式实验由计划固定")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rerun", action="store_true", help="即使已有兼容完成结果，也创建新的尝试目录")
    parser.add_argument("--no-plots", action="store_true", help="汇总时只写表格和JSON")
    args = parser.parse_args()
    if not args.smoke and args.batch_size is not None:
        parser.error("--batch-size仅可与--smoke一起使用；正式实验固定为128")
    args.batch_size = args.batch_size if args.batch_size is not None else 16
    if args.num_workers < 0 or args.batch_size <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("num-workers必须非负，batch-size和limit必须为正整数")
    return args


def main():
    args = parse_args()
    plan, protocol_hash = load_plan(args.plan)
    source_hash = current_source_sha256()
    root = (args.output_root or PROJECT_DIR / "outputs" / ("core40_smoke" if args.smoke else "core40")).resolve()
    known_groups = {g["id"] for g in plan["groups"]}
    if args.groups and not set(args.groups) <= known_groups:
        raise SystemExit("--groups包含未知组编号")
    if args.seeds and not set(args.seeds) <= set(plan["execution"]["training_seeds"]):
        raise SystemExit("--seeds必须来自计划中的训练种子")
    runs = [r for r in plan["scheduled_runs"] if (not args.groups or r["group"] in args.groups) and (not args.seeds or r["training_seed"] in args.seeds)]
    if args.limit is not None:
        runs = runs[:args.limit]
    if args.smoke:
        print("调试队列：所得准确率不可作为正式实验结果。", flush=True)
    print(f"本次选择 {len(runs)}/24 个任务，结果目录: {root}", flush=True)
    split_file = PROJECT_DIR / "experiments" / f"cifar10_split_seed{plan['dataset']['split_seed']}.json"
    statuses = []
    if not args.dry_run:
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / "protocol.json", plan)
    failed = False
    for run in runs:
        expected = expected_settings(plan, run, args.smoke, args.batch_size, args.num_workers, args.device)
        task_dir = root / run["group"] / f"seed{run['training_seed']}"
        previous, _ = find_completed(task_dir, expected, protocol_hash, source_hash)
        if previous and not args.rerun:
            print(f"跳过已完成: {run['group']} seed{run['training_seed']}", flush=True)
            statuses.append({"group": run["group"], "training_seed": run["training_seed"], "status": "skipped_completed", "directory": previous["_attempt_dir"]})
            continue
        attempts = attempt_directories(task_dir)
        number = int(attempts[-1].name.split("_")[1]) + 1 if attempts else 1
        attempt = task_dir / f"attempt_{number:03d}"
        command = build_command(plan, run, expected, attempt, split_file, protocol_hash, args.device, args.num_workers, args.plan.resolve())
        if args.dry_run:
            print(subprocess.list2cmdline(command))
            continue
        if current_source_sha256() != source_hash:
            raise SystemExit("队列运行期间源码发生变化；请停止修改后重新启动队列。")
        task_dir.mkdir(parents=True, exist_ok=True)
        log_path = task_dir / f"attempt_{number:03d}.log"
        status = {"group": run["group"], "training_seed": run["training_seed"], "status": "running", "directory": str(attempt)}
        statuses.append(status)
        write_json(root / "queue_status.json", {"protocol_sha256": protocol_hash, "source_sha256": source_hash, "runs": statuses})
        print(f"开始 {run['group']} seed{run['training_seed']} ({len(statuses)}/{len(runs)})", flush=True)
        environment = os.environ.copy()
        environment.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONUTF8="1")
        interrupted = False
        with log_path.open("w", encoding="utf-8") as log:
            log.write(subprocess.list2cmdline(command) + "\n")
            log.flush()
            process = subprocess.Popen(command, cwd=PROJECT_DIR, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                returncode = process.wait()
            except KeyboardInterrupt:
                interrupted = True
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                returncode = process.returncode
            finally:
                process.stdout.close()
        attempt.mkdir(parents=True, exist_ok=True)
        shutil.copy2(log_path, attempt / "terminal.log")
        result, reason = validate_attempt(attempt, expected, protocol_hash, source_hash)
        status.update(returncode=returncode, status="completed" if returncode == 0 and result else "interrupted" if interrupted else "failed", validation=reason)
        if status["status"] != "completed":
            write_json(attempt / "failure.json", status)
            failed = True
        write_json(root / "queue_status.json", {"protocol_sha256": protocol_hash, "source_sha256": source_hash, "runs": statuses})
        if failed:
            print("队列已停止，保留全部日志。重新执行同一命令会跳过兼容完成任务，并从头重跑未完成任务。", flush=True)
            break
    if not args.dry_run:
        write_json(root / "queue_status.json", {"protocol_sha256": protocol_hash, "source_sha256": source_hash, "runs": statuses})
        summary_command = [sys.executable, str(PROJECT_DIR / "summarize_core.py"), "--plan", str(args.plan.resolve()), "--output-root", str(root)]
        if args.smoke:
            summary_command.extend(["--allow-debug", "--smoke-batch-size", str(args.batch_size)])
        if args.no_plots:
            summary_command.append("--no-plots")
        summary_result = subprocess.run(summary_command, cwd=PROJECT_DIR, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        if summary_result.returncode:
            raise SystemExit(summary_result.returncode)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
