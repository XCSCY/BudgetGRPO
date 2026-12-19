"""Validate and summarize the experiment without exporting prompts, IDs or weights."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from random import Random
from statistics import fmean

from .core import Outcome, Scheduler
from .experiment import comparison, experiment_modes, save
from .shopping import splits


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reward_changes(reference, rows):
    # Pair only observations with two valid rewards, even when success is unchanged.
    def valid_rewards(items):
        rewards = {}
        for row in items:
            result = Outcome(row["reward"], row["tokens"], row["success"], row["valid"])
            if type(result.valid) is not bool:
                raise ValueError("Expected boolean validity")
            if result.valid:
                rewards[row["task"]] = result.reward
        return rewards

    before, after = valid_rewards(reference), valid_rewards(rows)
    diffs = [after[i] - before[i] for i in before if i in after]
    return dict(
        paired_valid=len(diffs),
        improved=sum(d > 0 for d in diffs),
        declined=sum(d < 0 for d in diffs),
        mean_delta=fmean(diffs) if diffs else None,
    )


def audit_rounds(rows, pool, rounds, batch, *, track_paths=False, kl_beta=0.0):
    if len(rows) != rounds:
        raise ValueError("Incomplete training run")
    visits = Counter()
    sizes = Counter()
    per_round = []
    invalid_group_rollouts = 0
    paths = Counter()
    divergences = []
    if not 0 <= kl_beta < float("inf"):
        raise ValueError("Invalid KL coefficient")
    for idx, row in enumerate(rows):
        plan = row["plan"]
        if (
            row["round"] != idx
            or len(plan) != batch
            or not set(plan) <= set(pool)
            or sum(plan.values()) != 4 * batch
            or set(plan) != set(row["rewards"])
        ):
            raise ValueError("Invalid task plan")
        counts = Counter()
        if track_paths and set(row.get("distinct_paths", {})) != set(plan):
            raise ValueError("Missing decision path counts")
        for task, n in plan.items():
            values = row["rewards"][task]
            if n not in (2, 4, 6, 8) or len(values) != n:
                raise ValueError("Rollouts do not match the plan")
            if any(r is not None and not math.isfinite(r) for r in values):
                raise ValueError("Non-finite reward")
            if track_paths:
                distinct = row["distinct_paths"][task]
                if type(distinct) is not int or not 1 <= distinct <= n:
                    raise ValueError("Invalid decision path count")
                paths[distinct] += 1
            if any(r is None for r in values):
                counts["invalid"] += 1
                # One missing reward removes the entire group from the objective.
                invalid_group_rollouts += n
            elif max(values) - min(values) <= 1e-8:
                counts["constant"] += 1
            else:
                counts["informative"] += 1
        if (
            any(counts[k] != row[k] for k in ("informative", "constant", "invalid"))
            or row["groups"] != batch
            or row["rollouts"] != 4 * batch
        ):
            raise ValueError("Inconsistent group accounting")
        steps = row["optimizer_steps"]
        if (
            len(row["grad_norms"]) != steps
            or steps != (2 if counts["informative"] else 0)
            or not all(math.isfinite(v) for v in row["grad_norms"])
        ):
            raise ValueError("Invalid optimizer diagnostics")
        if kl_beta:
            values = row.get("kl_to_sft", [])
            # FP32 roundoff can put an identical pair just below zero.
            if len(values) != steps or any(not math.isfinite(v) or v < -1e-6 for v in values):
                raise ValueError("Missing or invalid KL measurements")
            divergences.extend(values)
        elif "kl_to_sft" in row:
            raise ValueError("Unexpected KL measurements")
        visits.update(plan.keys())
        sizes.update(plan.values())
        per_round.append(
            {
                "sizes": list(plan.values()),
                "informative": row["informative"],
                "grad_norms": row["grad_norms"],
            }
        )
    stats = dict(
        distinct_tasks=len(visits),
        invalid_group_rollouts=invalid_group_rollouts,
        sizes=dict(sorted(sizes.items())),
        peak_allocated_gib=(
            max(r["peak_bytes"] for r in rows) / 2**30
            if all(r["peak_bytes"] is not None for r in rows)
            else None
        ),
        by_round=per_round,
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "groups",
                "informative",
                "constant",
                "invalid",
                "optimizer_steps",
                "rollouts",
                "tokens",
                "seconds",
            )
        },
    )
    if track_paths:
        stats["single_path_groups"] = paths[1]
        stats["distinct_paths"] = sum(n * count for n, count in paths.items())
    if divergences:
        stats["mean_kl_to_sft"] = fmean(divergences)
        stats["max_kl_to_sft"] = max(divergences)
    return stats


def summarize(folder, upstream):
    ids = splits(upstream)
    settings = read(folder / "settings.json")
    modes = experiment_modes(settings)
    study = settings.get("stratified_study", False)
    if study and "search_adapter_sha256" not in settings:
        raise ValueError("The sampling study requires frozen search")
    tasks = settings.pop("train_pool")
    if tasks != Random(settings["seed"]).sample(ids["grpo/train"], len(tasks)):
        raise ValueError("Training pool does not match the recorded seed")
    pool = {str(i) for i in tasks}
    warm = read(folder / "warmup.json")
    if (
        not pool <= set(map(str, ids["grpo/train"]))
        or set(warm) != pool
        or any(len(v) != settings["warmup_per_task"] for v in warm.values())
    ):
        raise ValueError("Unexpected warmup split")
    results = {"sft": read(folder / "sft.json")}
    logs = read(folder / "summary.json")
    report = dict(
        settings=settings,
        pool_size=len(pool),
        warmup_rollouts=sum(map(len, warm.values())),
        validation_tasks=len(ids["grpo/validation"]),
        arms={},
    )
    for mode in modes:
        results[mode] = read(folder / mode / "validation.json")
    for mode, rows in results.items():
        if sorted(r["task"] for r in rows) != sorted(ids["grpo/validation"]):
            raise ValueError("Missing, repeated or unknown validation task")
        paired = comparison(results["sft"], rows)
        if any(logs[mode][k] != v for k, v in paired.items()):
            raise ValueError("Validation summary does not match observations")
        stats = {
            "validation_vs_sft": paired,
            "reward_vs_sft": reward_changes(results["sft"], rows),
        }
        if mode != "sft":
            stats["training"] = audit_rounds(
                read(folder / mode / "training.json"),
                pool,
                settings["rounds"],
                settings["batch"],
                track_paths=study,
                kl_beta=settings.get("kl_beta", 0.0),
            )
            stats["delta_l2"] = logs[mode]["delta_l2"]
            if not math.isfinite(stats["delta_l2"]) or stats["delta_l2"] < 0:
                raise ValueError("Invalid weight change")
            if any(
                stats["training"][k] != v
                for k, v in logs[mode].items()
                if k not in paired and k != "delta_l2"
            ):
                raise ValueError("Training summary does not match observations")
            if mode in ("fixed", "sampling") and set(stats["training"]["sizes"]) != {4}:
                raise ValueError("Fixed-size arm changed allocation")
        report["arms"][mode] = stats
    if study:
        report["stratified_vs_budgetgrpo"] = comparison(
            results["budgetgrpo"], results["stratified"]
        )
    else:
        report["combined_vs_fixed"] = comparison(results["fixed"], results["budgetgrpo"])
    if "search_adapter_sha256" in settings:
        # Each rollout starts with exactly one query. Count validations as well
        # as the shared warmup and the independently sampled training episodes.
        expected = report["warmup_rollouts"] + sum(len(rows) for rows in results.values())
        expected += sum(report["arms"][mode]["training"]["rollouts"] for mode in modes)
        search = read(folder / "search.json")
        if search != dict(queries=expected, tasks=len(pool) + report["validation_tasks"]):
            raise ValueError("Incomplete frozen search coverage")
        report["frozen_search"] = search
    return report


def arm_metrics(arm):
    training = arm["training"]
    validation = arm["validation_vs_sft"]
    rounds = training["by_round"]
    return dict(
        distinct_tasks=training["distinct_tasks"],
        group_sizes=training["sizes"],
        nonuniform_rounds=sum(any(n != 4 for n in row["sizes"]) for row in rounds),
        informative=training["informative"],
        groups=training["groups"],
        invalid=training["invalid"],
        invalid_group_rollouts=training["invalid_group_rollouts"],
        rollouts=training["rollouts"],
        optimizer_steps=training["optimizer_steps"],
        delta_l2=arm["delta_l2"],
        successes=validation["successes"],
        wins=validation["wins"],
        losses=validation["losses"],
        valid=validation["valid"],
        mean_valid_reward=validation["mean_valid_reward"],
        reward_vs_sft=arm["reward_vs_sft"],
    )


def warmup_bounds(warm):
    # Strict separation guarantees the first pair for every task beats any second pair.
    scheduler = Scheduler(warm)
    for task, rows in warm.items():
        scheduler.tasks[task].observe(Outcome(**row) for row in rows)
    histories = scheduler.tasks.values()
    total = sum(h.count for h in histories)
    reference = max(1, sum(h.tokens for h in histories) / max(total, 1))
    first = min((h.useful(4) - h.useful(2)) * h.weight(reference) for h in histories)
    second = max((h.useful(6) - h.useful(4)) * h.weight(reference) for h in histories)
    return dict(min_gain_2_to_4=first, max_gain_4_to_6=second, uniform_guaranteed=first > second)


def aggregate(folder, upstream, seeds):
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Supply at least two distinct seeds")
    baseline = None
    common = {}
    runs = []
    for seed in seeds:
        path = folder / f"seed-{seed}"
        report = summarize(path, upstream)
        settings = report["settings"].copy()
        if settings.pop("seed") != seed:
            raise ValueError("Seed does not match the run directory")
        settings["pool_size"] = report["pool_size"]
        # The same validation tasks recur across seeds. Keep task counts per run.
        start = sorted(read(path / "sft.json"), key=lambda row: row["task"])
        if baseline is None:
            baseline = settings, start
            common = dict(
                settings=settings,
                rounds_per_arm=settings["rounds"] * len(seeds),
                warmup_rollouts=report["warmup_rollouts"] * len(seeds),
                validation_tasks=report["validation_tasks"],
                sft=report["arms"]["sft"]["validation_vs_sft"],
            )
        elif (settings, start) != baseline:
            raise ValueError("Mismatched configuration or SFT baseline")
        modes = experiment_modes(settings)
        arms = {mode: arm_metrics(report["arms"][mode]) for mode in modes}
        if settings.get("kl_beta"):
            for mode in modes:
                for key in ("mean_kl_to_sft", "max_kl_to_sft"):
                    arms[mode][key] = report["arms"][mode]["training"].get(key)
        pair = "combined_vs_fixed"
        extra = ()
        if settings.get("stratified_study"):
            pair = "stratified_vs_budgetgrpo"
            extra = ("constant", "single_path_groups", "distinct_paths")
            for mode in modes:
                arms[mode].update({k: report["arms"][mode]["training"][k] for k in extra})
        runs.append(
            dict(
                seed=seed,
                warmup_bounds=warmup_bounds(read(path / "warmup.json")),
                arms=arms,
                **{pair: report[pair]},
            )
        )
        if "frozen_search" in report:
            runs[-1]["frozen_search"] = report["frozen_search"]

    summary = {}
    reference = modes[0]
    for mode in modes:
        rows = [run["arms"][mode] for run in runs]
        summary[mode] = {
            key: sum(row[key] for row in rows)
            for key in (
                "nonuniform_rounds",
                "informative",
                "groups",
                "invalid",
                "invalid_group_rollouts",
                "rollouts",
                "optimizer_steps",
                *extra,
            )
        }
        summary[mode]["mean_successes"] = fmean(row["successes"] for row in rows)
        summary[mode][f"informative_delta_vs_{reference}"] = [
            row["informative"] - run["arms"][reference]["informative"]
            for row, run in zip(rows, runs, strict=True)
        ]
    return dict(**common, summary=summary, runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", help="Audit and combine seed directories")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.seeds:
        report = aggregate(args.run, args.upstream, args.seeds)
    else:
        report = summarize(args.run, args.upstream)
    save(args.output, report)


if __name__ == "__main__":
    main()
