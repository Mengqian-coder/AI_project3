"""复算四组注意力消融，只按验证准确率选模，猫狗指标为辅助研究指标。"""
import argparse
import csv
import json
from pathlib import Path
import statistics

from protocol import ROOT, GROUPS, SEEDS, read_plan, sha256_file, source_fingerprint, write_json
from run_attention import CATDOG_METRICS, canonical_hash, collect_records, read_environment, validate_record_cohort


def mean_sd(values):
    return (statistics.mean(values) if values else None, statistics.stdev(values) if len(values) > 1 else None)


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or ["status"])
        writer.writeheader(); writer.writerows(rows)


def interaction_rows(records):
    rows = []
    metrics = [("val_accuracy", "val_accuracy", 1.0)]
    metrics += [("selected_val_" + name, name, 1.0) for name in CATDOG_METRICS if name != "cat_dog_confusion_rate"]
    metrics.append(("selected_val_cat_dog_confusion_rate", "cat_dog_confusion_reduction", -1.0))
    for source, label, sign in metrics:
        values = []
        for seed in SEEDS:
            complete = all((group, seed) in records for group in GROUPS)
            value = None
            if complete:
                raw = {g: records[g, seed]["result"][source] for g in GROUPS}
                value = 100 * sign * (raw["M11"] - raw["M10"] - raw["M01"] + raw["M00"])
                values.append(value)
            rows.append({"metric": label, "scope": "per_seed", "seed": seed, "n": int(complete), "complete": complete,
                         "value_pp": value, "mean_pp": None, "sd_pp": None,
                         "definition": "M11-M10-M01+M00; confusion uses negative rate so positive means superadditive reduction"})
        mean, sd = mean_sd(values)
        rows.append({"metric": label, "scope": "aggregate", "seed": None, "n": len(values), "complete": len(values) == 3,
                     "value_pp": None, "mean_pp": mean, "sd_pp": sd,
                     "definition": "M11-M10-M01+M00; confusion uses negative rate so positive means superadditive reduction"})
    return rows


def rank_groups(groups):
    if len(groups) != 4 or any(g["n"] != 3 for g in groups):
        raise ValueError("必须四组各三个种子完整后才能排名")
    return sorted(groups, key=lambda g: (-g["val_accuracy_mean"], g["val_loss_mean"], g["parameters"], GROUPS.index(g["group"])))


def build_summary(output_root, plan_path=None, smoke=False):
    _, plan_hash = read_plan(plan_path); source_hash = source_fingerprint()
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
        errors.append("缺少有效冻结环境，禁止正式排名与交互解释")
    rows, budgets = [], []
    for group in GROUPS:
        for seed in SEEDS:
            task = group, seed
            row = {"group": group, "seed": seed, "status": statuses[task], "debug_subset": smoke}
            record = records.get(task)
            if record:
                result, history = record["result"], record["history"]
                for metric in ("best_epoch", "val_accuracy", "val_loss", "clean_train_accuracy", "clean_train_loss", "parameters", "epochs_completed", "training_validation_seconds", "end_to_end_seconds", *["selected_val_" + m for m in CATDOG_METRICS]):
                    row[metric] = result.get(metric)
                row.update({"last_val_accuracy": history[-1]["val_accuracy"], "last_val_loss": history[-1]["val_loss"], "last_lr": history[-1]["lr"],
                            "attempt": record["directory"].resolve().relative_to(Path(output_root).resolve()).as_posix(),
                            "checkpoint_sha256": sha256_file(record["directory"] / "best_model.pt"),
                            "shared_initial_weights_sha256": result["shared_initial_weights_sha256"]})
                row["clean_train_val_gap_pp"] = 100*(result["clean_train_accuracy"]-result["val_accuracy"])
                baseline = records.get(("M00", seed))
                if baseline and not errors:
                    row["gain_vs_M00_pp"] = 100*(result["val_accuracy"]-baseline["result"]["val_accuracy"])
                    row["catdog_confusion_reduction_vs_M00_pp"] = 100*(baseline["result"]["selected_val_cat_dog_confusion_rate"]-result["selected_val_cat_dog_confusion_rate"])
                for budget in (20, 40, 60, 80):
                    if len(history) >= budget:
                        prefix = history[:budget]; best = max(prefix, key=lambda r: r["val_accuracy"])
                        budgets.append({"group": group, "seed": seed, "observed_prefix_epochs": budget, "best_epoch": best["epoch"],
                                        "best_val_accuracy": best["val_accuracy"], "val_ce_same_selected_epoch": best["val_loss"],
                                        "cat_dog_mean_recall_same_selected_epoch": best["val_cat_dog_mean_recall"],
                                        "cat_dog_confusion_rate_same_selected_epoch": best["val_cat_dog_confusion_rate"],
                                        "last_val_accuracy": prefix[-1]["val_accuracy"],
                                        "budget_interpretation": "prefix of T_max=80 cosine schedule, not independent short-cycle cosine training"})
            rows.append(row)
    groups = []
    for group in GROUPS:
        selected = [r for r in rows if r["group"] == group and r["status"] == "completed"]
        sizes = {r["parameters"] for r in selected}
        if len(sizes) > 1: errors.append(group + "参数量在种子间不一致")
        item = {"group": group, "n": len(selected), "complete": len(selected) == 3, "debug_subset": smoke,
                "parameters": next(iter(sizes)) if sizes else None}
        for metric in ("val_accuracy", "val_loss", "clean_train_accuracy", "clean_train_loss", "clean_train_val_gap_pp", "last_val_accuracy", "last_val_loss", "best_epoch", "end_to_end_seconds", "gain_vs_M00_pp", "catdog_confusion_reduction_vs_M00_pp", *["selected_val_" + m for m in CATDOG_METRICS]):
            item[metric + "_mean"], item[metric + "_sd"] = mean_sd([r[metric] for r in selected if r.get(metric) is not None])
        groups.append(item)
    complete = not errors and environment is not None and len(records) == 12 and all((g, s) in records for g in GROUPS for s in SEEDS)
    ranked = rank_groups(groups) if complete and not smoke else []
    candidate = None
    if ranked:
        best = ranked[0]; record = records[best["group"], 42]
        candidate = {"status": "validation_selected_not_tested", "group": best["group"], "submission_seed": 42,
                     "checkpoint": (record["directory"] / "best_model.pt").resolve().relative_to(Path(output_root).resolve()).as_posix(),
                     "checkpoint_sha256": sha256_file(record["directory"] / "best_model.pt"), "best_epoch": record["result"]["best_epoch"],
                     "validation_accuracy": record["result"]["val_accuracy"], "group_val_accuracy_mean": best["val_accuracy_mean"],
                     "group_val_accuracy_sd": best["val_accuracy_sd"], "parameters": best["parameters"],
                     "source_sha256": source_hash, "protocol_sha256": plan_hash, "environment_sha256": canonical_hash(environment),
                     "test_set_evaluated": False, "selection_rule": "mean best validation accuracy, exact tie CE, parameter count, group order; cat/dog metrics secondary"}
    return {"schema_version": 1, "mode": "debug_not_for_reporting" if smoke else "formal_exploratory_attention",
            "debug_subset": smoke, "source_sha256": source_hash, "protocol_sha256": plan_hash, "environment": environment,
            "validation_errors": errors, "total_expected_unique_runs": 12, "completed_runs": len(records), "complete": complete,
            "ranking_ready": bool(ranked), "runs": rows, "groups": groups, "budget_prefixes": budgets,
            "interactions": interaction_rows(records) if not errors else [], "ranked_groups": [g["group"] for g in ranked], "final_candidate": candidate,
            "notes": ["No test images or test scores loaded.", "Same seeds require equal SHARED layer initialization, not equal complete model hash.",
                      "Cat/dog mutual-confusion reduction may hide errors shifted to other classes; read full confusion and recall/F1.",
                      "Sample SD describes training seed variation on a fixed split, not statistical significance.",
                      "Attention ablations lack a parameter-matched nonattention control; do not attribute effects solely to attention semantics."]}


def plot_summary(summary, output_dir, output_root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    selected = [g for g in summary["groups"] if g["n"]]
    if not selected: return
    prefix = "DEBUG / " if summary["debug_subset"] else ""
    x = np.arange(len(selected)); labels = [g["group"] for g in selected]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, title in ((axes[0], "val_accuracy", "Best overall validation accuracy"),
                              (axes[1], "selected_val_cat_dog_mean_recall", "Cat/dog mean recall at SAME checkpoint")):
        ax.errorbar(x, [100*g[metric + "_mean"] for g in selected], yerr=[100*(g[metric + "_sd"] or 0) for g in selected], fmt="o", capsize=4)
        ax.set_xticks(x, labels); ax.set_ylabel("Percent"); ax.set_title(prefix + title); ax.grid(axis="y", alpha=.2)
    fig.suptitle("Available seed means and sample SD; M00 none, M10 channel, M01 spatial, M11 both")
    fig.tight_layout(); fig.savefig(output_dir / "group_comparison.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for group in selected:
        histories = []
        for row in summary["runs"]:
            if row["group"] == group["group"] and row["status"] == "completed":
                with (Path(output_root) / row["attempt"] / "history.csv").open(encoding="utf-8-sig", newline="") as stream:
                    histories.append(list(csv.DictReader(stream)))
        epochs = np.arange(1, len(histories[0]) + 1)
        for ax, metric in ((axes[0], "val_accuracy"), (axes[1], "val_cat_dog_confusion_rate")):
            values = np.array([[float(r[metric])*100 for r in history] for history in histories])
            ax.plot(epochs, values.mean(axis=0), label=group["group"])
            if len(histories) > 1: ax.fill_between(epochs, values.mean(axis=0)-values.std(axis=0, ddof=1), values.mean(axis=0)+values.std(axis=0, ddof=1), alpha=.12)
    axes[0].set_ylabel("Validation accuracy (%)"); axes[0].set_title(prefix + "Common Mixup + cosine training; mean and sample SD")
    axes[1].set_ylabel("Cat/dog mutual confusion (%)"); axes[1].set_xlabel("Epoch")
    for ax in axes: ax.grid(alpha=.2); ax.legend()
    fig.tight_layout(); fig.savefig(output_dir / "validation_catdog_curves.png", dpi=160); plt.close(fig)
    if summary["budget_prefixes"]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for group in selected:
            rows = [r for r in summary["budget_prefixes"] if r["group"] == group["group"]]
            budgets = sorted({r["observed_prefix_epochs"] for r in rows})
            means = [100*statistics.mean(r["best_val_accuracy"] for r in rows if r["observed_prefix_epochs"] == b) for b in budgets]
            ax.plot(budgets, means, "o-", label=group["group"])
        ax.set_title("Prefixes of cosine80, not independently trained short schedules")
        ax.set_xlabel("Observed prefix epochs"); ax.set_ylabel("Mean best validation accuracy (%)"); ax.legend(); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(output_dir / "budget_prefixes.png", dpi=160); plt.close(fig)


def summarize(output_root, plan_path=None, smoke=False, no_plots=False):
    output_root = Path(output_root); summary = build_summary(output_root, plan_path, smoke)
    directory = output_root / "summary"; directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "summary.json", summary)
    for name in ("runs", "groups", "budget_prefixes", "interactions"):
        write_csv(directory / (name + ".csv"), summary[name])
    candidate_path = directory / "final_candidate.json"
    if summary["final_candidate"]:
        write_json(candidate_path, summary["final_candidate"])
        write_json(directory / "candidate_status.json", {"status": "current", "source_sha256": summary["source_sha256"], "protocol_sha256": summary["protocol_sha256"]})
    elif candidate_path.exists():
        write_json(directory / "candidate_status.json", {"status": "not_currently_valid", "reason": "incomplete/debug/incompatible study; ignore stale candidate"})
    if not no_plots: plot_summary(summary, directory, output_root)
    print(f"Summary: {summary['completed_runs']}/12 compatible runs; complete={summary['complete']}; formal ranking={summary['ranking_ready']}; {directory}", flush=True)
    if summary["validation_errors"]: print("Validation errors: " + "; ".join(summary["validation_errors"]), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--plan", type=Path, default=ROOT / "experiments/plan.json")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    output = args.output_root or ROOT / "outputs" / ("attention_smoke" if args.smoke else "attention")
    summarize(output, args.plan, args.smoke, args.no_plots)


if __name__ == "__main__": main()
