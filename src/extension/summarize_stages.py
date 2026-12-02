"""只汇总训练／验证证据；分阶段选择后的交互明确属于条件探索结果。"""

import argparse
import csv
import itertools
import json
from pathlib import Path
import statistics

from protocol import ROOT, read_plan, sha256_file, source_fingerprint, write_json
from run_stages import (AUGMENTATIONS, SCHEDULES, SEEDS, canonical_hash, collect_records,
                        load_selection, read_environment, stage_tasks, validate_record_cohort)


def mean_sd(values):
    return (statistics.mean(values) if values else None, statistics.stdev(values) if len(values) > 1 else None)


def write_csv(path, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys or ["status"])
        writer.writeheader(); writer.writerows(rows)


def planned_tasks(first=None, second=None):
    tasks = set(stage_tasks(1))
    if first:
        tasks.update(stage_tasks(2, first["selected_schedule"]))
    if first and second:
        tasks.update(stage_tasks(3, first["selected_schedule"], second["selected_augmentation"]))
    return sorted(tasks)


def interaction_rows(records, augmentation):
    rows = []
    for left, right in itertools.combinations(SCHEDULES, 2):
        values = []
        for seed in SEEDS:
            required = [(a, schedule, seed) for a in ("base", augmentation) for schedule in (left, right)]
            complete = all(t in records for t in required)
            value = None
            if complete:
                # 新增强相对base的收益，在两个调度之间再作差；单位百分点。
                value = 100 * ((records[augmentation, right, seed]["result"]["val_accuracy"] - records["base", right, seed]["result"]["val_accuracy"])
                               - (records[augmentation, left, seed]["result"]["val_accuracy"] - records["base", left, seed]["result"]["val_accuracy"]))
                values.append(value)
            rows.append({"augmentation": augmentation, "contrast": right + "_minus_" + left, "scope": "per_seed", "seed": seed, "n": int(complete), "complete": complete,
                         "value_pp": value, "mean_pp": None, "sd_pp": None, "interpretation": "conditional exploration after stages 1/2 selection"})
        mean, sd = mean_sd(values)
        rows.append({"augmentation": augmentation, "contrast": right + "_minus_" + left, "scope": "aggregate", "seed": None, "n": len(values), "complete": len(values) == 3,
                     "value_pp": None, "mean_pp": mean, "sd_pp": sd, "interpretation": "conditional exploration after stages 1/2 selection"})
    return rows


def build_summary(output_root, plan_path=None, smoke=False):
    _, plan_hash = read_plan(plan_path)
    source_hash = source_fingerprint()
    errors = []
    try:
        environment = read_environment(output_root, source_hash, plan_hash, smoke)
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as error:
        environment = None; errors.append(str(error))
    records, statuses = collect_records(output_root, plan_hash, source_hash, smoke, environment)
    try:
        validate_record_cohort(records)
    except ValueError as error:
        errors.append(str(error))
    if records and environment is None:
        errors.append("缺少有效冻结研究环境，禁止排名与交互解释")
    first = second = None
    if not errors:
        try:
            first = load_selection(output_root, 1, records, source_hash, plan_hash, environment or {}, smoke)
            if first:
                second = load_selection(output_root, 2, records, source_hash, plan_hash, environment or {}, smoke)
        except (ValueError, KeyError, OSError, json.JSONDecodeError) as error:
            errors.append(str(error))
    tasks = planned_tasks(first, second)
    # 若目录中额外放入未计划运行，仍保留审计，但不把它们当作原24次的一部分。
    unexpected = set(records) - set(tasks)
    if unexpected:
        errors.append("存在未被已冻结阶段设计安排的完成任务：" + str(sorted(unexpected)))
    rows, budgets = [], []
    for task in tasks:
        augmentation, schedule, seed = task
        row = {"augmentation": augmentation, "schedule": schedule, "seed": seed, "status": statuses[task], "debug_subset": smoke}
        record = records.get(task)
        if record:
            result, history = record["result"], record["history"]
            for metric in ("best_epoch", "val_accuracy", "val_loss", "clean_train_accuracy", "clean_train_loss", "parameters", "epochs_completed", "training_validation_seconds", "end_to_end_seconds"):
                row[metric] = result.get(metric)
            row.update({"last_val_accuracy": history[-1]["val_accuracy"], "last_val_loss": history[-1]["val_loss"], "last_lr": history[-1]["lr"],
                        "attempt": record["directory"].resolve().relative_to(Path(output_root).resolve()).as_posix(), "checkpoint_sha256": sha256_file(record["directory"] / "best_model.pt")})
            row["clean_train_val_gap_pp"] = 100 * (result["clean_train_accuracy"] - result["val_accuracy"])
            baseline = records.get(("base", schedule, seed))
            if baseline and not errors:
                row["gain_vs_base_same_schedule_pp"] = 100 * (result["val_accuracy"] - baseline["result"]["val_accuracy"])
            for budget in (20, 40, 60, 80):
                prefix = history[:budget]
                if len(prefix) == budget:
                    best = max(prefix, key=lambda r: r["val_accuracy"])
                    row[f"prefix{budget}_val_accuracy"] = best["val_accuracy"]
                    row[f"prefix{budget}_best_epoch"] = best["epoch"]
                    budgets.append({"augmentation": augmentation, "schedule": schedule, "seed": seed, "observed_prefix_epochs": budget,
                                    "best_val_accuracy": best["val_accuracy"], "best_epoch": best["epoch"], "val_ce_same_selected_epoch": best["val_loss"],
                                    "last_val_accuracy": prefix[-1]["val_accuracy"], "last_val_loss": prefix[-1]["val_loss"],
                                    "budget_interpretation": "prefix of predeclared 80-epoch cosine trajectory; NOT independent short-cycle cosine" if schedule == "cosine" else "prefix of same predeclared full trajectory", "debug_subset": smoke})
        rows.append(row)
    cells = sorted({(a, s) for a, s, _ in tasks}, key=lambda t: (AUGMENTATIONS.index(t[0]), SCHEDULES.index(t[1])))
    groups = []
    for augmentation, schedule in cells:
        selected = [r for r in rows if r["augmentation"] == augmentation and r["schedule"] == schedule and r["status"] == "completed"]
        group = {"augmentation": augmentation, "schedule": schedule, "n": len(selected), "complete": len(selected) == 3, "debug_subset": smoke}
        for metric in ("val_accuracy", "val_loss", "clean_train_accuracy", "clean_train_loss", "clean_train_val_gap_pp", "last_val_accuracy", "last_val_loss", "last_lr", "best_epoch", "end_to_end_seconds", "gain_vs_base_same_schedule_pp"):
            group[metric + "_mean"], group[metric + "_sd"] = mean_sd([r[metric] for r in selected if r.get(metric) is not None])
        groups.append(group)
    complete = not errors and environment is not None and first is not None and second is not None and len(tasks) == 24 and len(records) == 24 and all(t in records for t in tasks)
    # 不可把被stage2筛选出来的增强解释成预注册覆盖全部候选的完整交互矩阵。
    interactions = interaction_rows(records, second["selected_augmentation"]) if second and not errors else []
    ranked = sorted(groups, key=lambda r: (-r["val_accuracy_mean"], r["val_loss_mean"], AUGMENTATIONS.index(r["augmentation"]), SCHEDULES.index(r["schedule"]))) if complete and not smoke else []
    candidate = None
    if ranked:
        best = ranked[0]
        record = records[best["augmentation"], best["schedule"], 42]
        candidate = {"status": "validation_selected_not_tested", "augmentation": best["augmentation"], "schedule": best["schedule"], "submission_seed": 42,
                     "checkpoint": (record["directory"] / "best_model.pt").resolve().relative_to(Path(output_root).resolve()).as_posix(),
                     "checkpoint_sha256": sha256_file(record["directory"] / "best_model.pt"), "best_epoch": record["result"]["best_epoch"], "validation_accuracy": record["result"]["val_accuracy"],
                     "group_val_accuracy_mean": best["val_accuracy_mean"], "group_val_accuracy_sd": best["val_accuracy_sd"],
                     "source_sha256": source_hash, "protocol_sha256": plan_hash, "environment_sha256": canonical_hash(environment),
                     "selection_stage1_sha256": first["selection_sha256"], "selection_stage2_sha256": second["selection_sha256"],
                     "test_set_evaluated": False, "selection_scope": "all eight observed configurations, including stage2 nonwinning augmentations; not unobserved cells"}
    return {"schema_version": 1, "mode": "debug_not_for_reporting" if smoke else "formal_exploratory_extension", "debug_subset": smoke,
            "protocol_sha256": plan_hash, "source_sha256": source_hash, "environment": environment, "validation_errors": errors,
            "total_expected_unique_runs": 24, "currently_unlocked_runs": len(tasks), "completed_runs": len(records), "complete": complete, "ranking_ready": bool(ranked),
            "stage1_selection": first, "stage2_selection": second, "runs": rows, "groups": groups, "budget_prefixes": budgets, "interactions": interactions,
            "ranked_configurations": [{"augmentation": g["augmentation"], "schedule": g["schedule"]} for g in ranked], "final_candidate": candidate,
            "notes": ["No test data or test metrics loaded.", "Three training seeds share one saved split; sample SD is not a significance claim.",
                      "Budget prefixes share a trajectory; cosine80 prefixes are not independently trained cosine20/40/60 schedules.",
                      "Stage3 interactions are conditional exploratory contrasts after validation-based selection.",
                      "Mixed-label training accuracy is weighted agreement for diagnostics; use clean_train_accuracy for generalization comparisons."]}


def plot_summary(summary, output_dir, output_root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    completed = [g for g in summary["groups"] if g["n"]]
    if not completed:
        return
    prefix = "DEBUG / " if summary["debug_subset"] else ""
    labels = [g["augmentation"] + " / " + g["schedule"] for g in completed]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.errorbar(range(len(labels)), [100*g["val_accuracy_mean"] for g in completed], yerr=[100*(g["val_accuracy_sd"] or 0) for g in completed], fmt="o", capsize=4)
    ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right"); ax.set_ylabel("Best validation accuracy (%)")
    ax.set_title(prefix + "Observed configurations: mean and sample SD across available seeds")
    ax.grid(axis="y", alpha=.2); fig.tight_layout(); fig.savefig(output_dir / "group_comparison.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    for group, label in zip(completed, labels):
        histories = []
        for seed in SEEDS:
            directory = Path(output_root) / next((r["attempt"] for r in summary["runs"] if r["augmentation"] == group["augmentation"] and r["schedule"] == group["schedule"] and r["seed"] == seed and r["status"] == "completed"), "__missing__")
            if (directory / "history.csv").exists():
                with (directory / "history.csv").open(encoding="utf-8-sig", newline="") as stream:
                    histories.append(list(csv.DictReader(stream)))
        if not histories:
            continue
        x = np.arange(1, len(histories[0])+1)
        values = np.asarray([[float(r["val_accuracy"]) * 100 for r in h] for h in histories])
        axes[0].plot(x, values.mean(axis=0), label=label)
        if len(histories) > 1: axes[0].fill_between(x, values.mean(axis=0)-values.std(axis=0, ddof=1), values.mean(axis=0)+values.std(axis=0, ddof=1), alpha=.08)
        lr = np.asarray([[float(r["lr"]) for r in h] for h in histories])
        axes[1].plot(x, lr.mean(axis=0), label=label)
    axes[0].set_ylabel("Validation accuracy (%)"); axes[0].set_title(prefix + "Validation trajectories (shared 80-epoch design)"); axes[0].legend(fontsize=8, ncol=2)
    axes[1].set_ylabel("Learning rate used in epoch"); axes[1].set_yscale("log"); axes[1].set_xlabel("Epoch")
    for ax in axes: ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output_dir / "validation_and_learning_rate.png", dpi=160); plt.close(fig)
    if summary["budget_prefixes"]:
        fig, ax = plt.subplots(figsize=(10, 5))
        for group, label in zip(completed, labels):
            rows = [r for r in summary["budget_prefixes"] if r["augmentation"] == group["augmentation"] and r["schedule"] == group["schedule"]]
            x = sorted({r["observed_prefix_epochs"] for r in rows})
            y = [statistics.mean(r["best_val_accuracy"] for r in rows if r["observed_prefix_epochs"] == budget)*100 for budget in x]
            ax.plot(x, y, marker="o", label=label)
        ax.set_xlabel("Observed prefix of declared 80-epoch trajectory"); ax.set_ylabel("Mean best validation accuracy (%)")
        ax.set_title("Cosine prefixes are not independent short-cycle cosine schedules"); ax.legend(fontsize=8, ncol=2); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(output_dir / "budget_prefixes.png", dpi=160); plt.close(fig)


def summarize(output_root, plan_path=None, smoke=False, no_plots=False):
    output_root = Path(output_root)
    summary = build_summary(output_root, plan_path, smoke)
    directory = output_root / "summary"; directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "summary.json", summary)
    for name, rows in (("runs", summary["runs"]), ("groups", summary["groups"]), ("budget_prefixes", summary["budget_prefixes"]), ("interactions", summary["interactions"])):
        write_csv(directory / (name + ".csv"), rows)
    candidate_path = directory / "final_candidate.json"
    if summary["final_candidate"]:
        write_json(candidate_path, summary["final_candidate"])
    elif candidate_path.exists():
        # 保留旧文件原样但明确输出状态无效，避免目录仍有旧推荐而被误读。
        write_json(directory / "candidate_status.json", {"status": "not_currently_valid", "reason": "incomplete/debug/incompatible evidence; do not use any stale final_candidate.json"})
    if not no_plots:
        plot_summary(summary, directory, output_root)
    print(f"Summary: {summary['completed_runs']}/24 compatible runs; complete={summary['complete']}; formal ranking={summary['ranking_ready']}; {directory}", flush=True)
    if summary["validation_errors"]:
        print("Validation errors: " + "; ".join(summary["validation_errors"]), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--plan", type=Path, default=ROOT / "experiments/plan.json")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    output = args.output_root or ROOT / "outputs" / ("extension_smoke" if args.smoke else "extension")
    summarize(output, args.plan, args.smoke, args.no_plots)


if __name__ == "__main__":
    main()
