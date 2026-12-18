"""Validate and summarize the experiment without exporting prompts, IDs or weights."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

from .core import MODES, Outcome
from .experiment import comparison, save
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


def audit_rounds(rows, pool, rounds, batch):
    if len(rows) != rounds:
        raise ValueError("Incomplete training run")
    visits = Counter()
    sizes = Counter()
    per_round = []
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
        for task, n in plan.items():
            values = row["rewards"][task]
            if n not in (2, 4, 6, 8) or len(values) != n:
                raise ValueError("Rollouts do not match the plan")
            if any(r is not None and not math.isfinite(r) for r in values):
                raise ValueError("Non-finite reward")
            if any(r is None for r in values):
                counts["invalid"] += 1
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
        visits.update(plan.keys())
        sizes.update(plan.values())
        per_round.append(
            {
                "sizes": list(plan.values()),
                "informative": row["informative"],
                "grad_norms": row["grad_norms"],
            }
        )
    return dict(
        distinct_tasks=len(visits),
        sizes=dict(sorted(sizes.items())),
        peak_allocated_gib=max(r["peak_bytes"] for r in rows) / 2**30,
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


def summarize(folder, upstream):
    ids = splits(upstream)
    settings = read(folder / "settings.json")
    pool = {str(i) for i in settings.pop("train_pool")}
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
    for mode in MODES:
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
                read(folder / mode / "training.json"), pool, settings["rounds"], settings["batch"]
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
    report["combined_vs_fixed"] = comparison(results["fixed"], results["budgetgrpo"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    save(args.output, summarize(args.run, args.upstream))


if __name__ == "__main__":
    main()
