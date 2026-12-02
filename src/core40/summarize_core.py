"""汇总核心实验的有效完成结果；缺失结果保留为空，不当作零分。"""

import argparse
import csv
import json
from pathlib import Path
import statistics

from run_core import PROJECT_DIR, current_source_sha256, expected_settings, find_completed, load_plan, write_json


# 每项都是同一个训练种子上的差分，结果单位为百分点。
INTERACTIONS = {
    "AD_W0": {"G110": 1, "G100": -1, "G010": -1, "G000": 1},
    "AD_W1": {"G111": 1, "G101": -1, "G011": -1, "G001": 1},
    "AW_D0": {"G101": 1, "G100": -1, "G001": -1, "G000": 1},
    "AW_D1": {"G111": 1, "G110": -1, "G011": -1, "G010": 1},
    "DW_A0": {"G011": 1, "G010": -1, "G001": -1, "G000": 1},
    "DW_A1": {"G111": 1, "G110": -1, "G101": -1, "G100": 1},
    "ADW": {"G111": 1, "G101": -1, "G011": -1, "G001": 1, "G110": -1, "G100": 1, "G010": 1, "G000": -1},
}


def mean_sd(values):
    return (statistics.mean(values) if values else None, statistics.stdev(values) if len(values) >= 2 else None)


def collect_results(plan, output_root, protocol_hash, source_hash, allow_debug=False, smoke_batch_size=16):
    rows, accepted = [], {}
    for run in plan["scheduled_runs"]:
        expected = expected_settings(plan, run, smoke=allow_debug, batch_size=smoke_batch_size)
        directory = Path(output_root) / run["group"] / f"seed{run['training_seed']}"
        result, status = find_completed(directory, expected, protocol_hash, source_hash)
        row = {"group": run["group"], "training_seed": run["training_seed"], "status": status, "debug_subset": allow_debug}
        if result is not None:
            accepted[(run["group"], run["training_seed"])] = result
            for key in ("best_epoch", "val_accuracy", "val_loss", "clean_train_accuracy", "clean_train_loss", "parameters", "epochs_completed", "train_samples", "val_samples", "clean_train_samples", "training_validation_seconds", "end_to_end_seconds", "split_sha256"):
                row[key] = result.get(key)
            row["attempt_dir"] = result["_attempt_dir"]
        rows.append(row)

    errors = []
    if len({r["split_sha256"] for r in accepted.values()}) > 1:
        errors.append("Completed runs contain different data split hashes; comparisons are disabled.")
    environment_keys = ("torch_version", "torchvision_version", "device", "gpu_name", "num_workers")
    environments = {tuple(r["_config"].get(key) for key in environment_keys) for r in accepted.values()}
    if len(environments) > 1:
        errors.append("Completed runs use different versions/devices/worker counts; comparisons are disabled.")
    comparable = not errors
    seeds = plan["execution"]["training_seeds"]
    for row in rows:
        baseline = accepted.get(("G000", row["training_seed"]))
        if row["status"] == "completed" and baseline is not None and comparable:
            row["delta_vs_baseline_pp"] = 100 * (row["val_accuracy"] - baseline["val_accuracy"])

    groups = []
    for group in plan["groups"]:
        records = [r for r in rows if r["group"] == group["id"] and r["status"] == "completed"]
        summary = {"group": group["id"], "A": group["A"], "D": group["D"], "W": group["W"], "n": len(records), "expected_n": len(seeds), "complete": len(records) == len(seeds), "comparable": comparable, "debug_subset": allow_debug}
        for metric in ("val_accuracy", "val_loss", "clean_train_accuracy", "clean_train_loss", "parameters", "best_epoch", "end_to_end_seconds"):
            average, deviation = mean_sd([r[metric] for r in records if r.get(metric) is not None])
            summary[f"{metric}_mean"] = average
            summary[f"{metric}_sd"] = deviation
        differences = [r["delta_vs_baseline_pp"] for r in records if r.get("delta_vs_baseline_pp") is not None]
        summary["paired_delta_n"] = len(differences)
        summary["paired_delta_mean_pp"], summary["paired_delta_sd_pp"] = mean_sd(differences)
        groups.append(summary)

    interaction_rows = []
    for name, coefficients in INTERACTIONS.items():
        observed = []
        for seed in seeds:
            missing = [g for g in coefficients if (g, seed) not in accepted]
            value = None
            if comparable and not missing:
                value = 100 * sum(coefficient * accepted[(g, seed)]["val_accuracy"] for g, coefficient in coefficients.items())
                observed.append(value)
            interaction_rows.append({"interaction": name, "scope": "per_seed", "training_seed": seed, "n": 1 if value is not None else 0, "complete": value is not None, "value_pp": value, "mean_pp": None, "sd_pp": None, "missing_groups": ",".join(missing), "debug_subset": allow_debug})
        average, deviation = mean_sd(observed)
        interaction_rows.append({"interaction": name, "scope": "aggregate", "training_seed": None, "n": len(observed), "complete": len(observed) == len(seeds), "value_pp": None, "mean_pp": average, "sd_pp": deviation, "missing_groups": None, "debug_subset": allow_debug})

    complete = len(accepted) == 24 and comparable
    # 调试结果只验证流水线，不生成最终配置推荐。
    ranked = sorted(groups, key=lambda g: (-g["val_accuracy_mean"], g["val_loss_mean"], g["parameters_mean"])) if complete and not allow_debug else []
    return {
        "protocol_sha256": protocol_hash, "source_sha256": source_hash,
        "mode": "debug_not_for_reporting" if allow_debug else "formal",
        "expected_runs": 24, "completed_runs": len(accepted), "matrix_complete": complete,
        "ranking_ready": bool(ranked), "validation_errors": errors,
        "notes": [
            "Accuracy columns are fractions; delta and interaction columns are percentage points.",
            "SD uses sample standard deviation (ddof=1); it is unavailable for fewer than two seeds.",
            "Partial means describe available seeds only; missing values are never replaced by zero.",
            "Interactions use matching training seeds and one shared split, not independent test-set evidence.",
            "No test-set metrics were loaded or computed."
        ],
        "runs": rows, "groups": groups, "interactions": interaction_rows,
        "ranked_groups": [r["group"] for r in ranked],
    }


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(summary, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    debug = summary["mode"] != "formal"
    title_prefix = "DEBUG: not formal results — " if debug else ""
    groups = summary["groups"]
    if any(g["val_accuracy_mean"] is not None for g in groups):
        fig, ax = plt.subplots(figsize=(10, 5))
        for index, group in enumerate(groups):
            value, sd = group["val_accuracy_mean"], group["val_accuracy_sd"]
            if value is not None:
                ax.errorbar(index, value * 100, yerr=sd * 100 if sd is not None else None, fmt="o", capsize=4, color="tab:orange" if debug else "tab:blue")
                ax.annotate(f"{value*100:.2f}%\nn={group['n']}", (index, value*100), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(range(len(groups)), [g["group"] for g in groups])
        ax.set_ylim(0, 105)
        ax.set_ylabel("Best validation accuracy (%)")
        ax.set_title(title_prefix + "Mean accuracy; sample SD when n >= 2")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(directory / "group_accuracy.png", dpi=150)
        plt.close(fig)

    aggregates = [r for r in summary["interactions"] if r["scope"] == "aggregate"]
    if any(r["mean_pp"] is not None for r in aggregates):
        fig, ax = plt.subplots(figsize=(10, 5))
        for index, row in enumerate(aggregates):
            if row["mean_pp"] is not None:
                ax.errorbar(index, row["mean_pp"], yerr=row["sd_pp"], fmt="o", capsize=4, color="tab:orange" if debug else "tab:blue")
                ax.annotate(f"n={row['n']}", (index, row["mean_pp"]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
        ax.axhline(0, color="grey", linewidth=1)
        ax.set_xticks(range(len(aggregates)), [r["interaction"] for r in aggregates])
        ax.set_ylabel("Interaction (percentage points)")
        ax.set_title(title_prefix + "Paired interaction contrasts; sample SD when n >= 2")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(directory / "interactions.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PROJECT_DIR / "experiments" / "plan.json")
    parser.add_argument("--output-root", type=Path, default=PROJECT_DIR / "outputs" / "core40")
    parser.add_argument("--allow-debug", action="store_true", help="仅汇总调试队列，并明确标记为非正式结果")
    parser.add_argument("--smoke-batch-size", type=int, default=16)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.smoke_batch_size <= 0:
        parser.error("smoke-batch-size必须为正整数")
    plan, protocol_hash = load_plan(args.plan)
    summary = collect_results(plan, args.output_root, protocol_hash, current_source_sha256(), args.allow_debug, args.smoke_batch_size)
    destination = args.output_root.resolve() / "summary"
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "runs.csv", summary["runs"])
    write_csv(destination / "groups.csv", summary["groups"])
    write_csv(destination / "interactions.csv", summary["interactions"])
    write_json(destination / "summary.json", summary)
    # 汇总可能从完整变为不兼容/部分完成，先清理本脚本上次生成的图，避免旧图误导。
    for name in ("group_accuracy.png", "interactions.png"):
        (destination / name).unlink(missing_ok=True)
    if not args.no_plots and not summary["validation_errors"]:
        plot_summary(summary, destination)
    print(f"已汇总 {summary['completed_runs']}/24 次有效完成实验；结果: {destination}")
    if args.allow_debug:
        print("调试结果不可用于正式报告；不生成最终配置排名。")
    elif not summary["ranking_ready"]:
        print("正式矩阵尚未全部完成或存在一致性问题；暂不生成最终配置排名。")
    for error in summary["validation_errors"]:
        print("一致性检查:", error)
    if summary["ranking_ready"]:
        print("按三种子验证准确率均值排序:", ", ".join(summary["ranked_groups"]))


if __name__ == "__main__":
    main()
