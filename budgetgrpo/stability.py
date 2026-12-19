"""Audit the two learning rates using saved training and validation records only."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

from .experiment import save
from .report import aggregate, read
from .shopping import splits
from .study import bootstrap

ARMS = ("budgetgrpo", "stratified")
SEEDS = (42, 43, 44)


def expected(folder):
    """Reconstruct the collection order without running the simulator."""
    warm = read(folder / "warmup.json")
    for task, group in warm.items():
        for attempt, row in enumerate(group):
            yield ("sft", "warmup", int(task), attempt), row
    for row in read(folder / "sft.json"):
        yield ("sft", "validation", row["task"], 0), row
    for arm in ARMS:
        counts = Counter({int(task): len(group) for task, group in warm.items()})
        for batch in read(folder / arm / "training.json"):
            for task, rewards in batch["rewards"].items():
                task_id = int(task)
                for score in rewards:
                    yield (
                        (arm, "train", task_id, counts[task_id]),
                        {
                            "valid": score is not None,
                            "reward": score if score is not None else 0.0,
                        },
                    )
                    counts[task_id] += 1
        for row in read(folder / arm / "validation.json"):
            yield (arm, "validation", row["task"], 0), row


def audit_labels(records, reference):
    counts = {}
    for item, (key, fields) in zip(records, reference, strict=True):
        actual = tuple(item[k] for k in ("arm", "phase", "task", "attempt"))
        if actual != key or any(item[k] != v for k, v in fields.items()):
            raise ValueError("Terminal record differs from the rollout log")
        bucket = counts.setdefault(f"{key[0]}/{key[1]}", Counter())
        if not item["valid"]:
            bucket["invalid"] += 1
            continue
        label = item["reward_type"]
        if not label or not item["termination_reason"]:
            raise ValueError("Missing terminal label for a valid result")
        # Only compare historical score proxies when they agree with the new labels.
        for name, score in (("early_abstain", -0.35), ("wrong_purchase", -0.85)):
            if (label == name) != (item["reward"] == score):
                raise ValueError("Reward proxy and terminal label disagree")
        if (label == "gold_purchase") != item["success"]:
            raise ValueError("Purchase label disagrees with strict success")
        bucket[label] += 1
    return counts


def contrast(ids, before, after):
    """Pair each task within seed, then resample whole tasks across fixed seeds."""
    if not ids or len(set(ids)) != len(ids) or not before or len(before) != len(after):
        raise ValueError("Expected paired runs with unique tasks")
    differences = []
    for left, right in zip(before, after, strict=True):
        values = []
        for rows in (left, right):
            flags = {row["task"]: row["success"] for row in rows}
            if len(rows) != len(ids) or flags.keys() != set(ids):
                raise ValueError("Incomplete validation records")
            values.append(flags)
        differences.append([int(values[1][i]) - int(values[0][i]) for i in ids])
    means = [fmean(d) for d in zip(*differences, strict=True)]
    return dict(
        delta=fmean(means),
        task_bootstrap_ci95=bootstrap(means),
        wins=[d.count(1) for d in differences],
        losses=[d.count(-1) for d in differences],
    )


def compare(prior, current, upstream):
    ids = splits(upstream)["grpo/validation"]
    for folder in (prior, current):
        aggregate(folder, upstream, SEEDS)
    old = {arm: [] for arm in ARMS}
    new = {arm: [] for arm in ARMS}
    base, runs = [], []
    for seed in SEEDS:
        a, b = (path / f"seed-{seed}" for path in (prior, current))
        settings = read(a / "settings.json")
        if settings["lr"] != 5e-5 or read(b / "settings.json") != dict(settings, lr=1e-5):
            raise ValueError("Expected matching configurations apart from learning rate")
        for name in ("sft.json", "warmup.json"):
            if read(a / name) != read(b / name):
                raise ValueError(f"Unmatched starting records for seed {seed}")
        base.append(read(b / "sft.json"))
        records = read(b / "terminals.json")
        counts = audit_labels(records, expected(b))
        prior_scores = {}
        after_abstention = {}
        for arm in ARMS:
            left = read(a / arm / "validation.json")
            old[arm].append(left)
            new[arm].append(read(b / arm / "validation.json"))
            prior_scores[arm] = {
                str(score): sum(r["valid"] and r["reward"] == score for r in left)
                for score in (-0.35, -0.85)
            }
            # Follow the same tasks so a decline in abstention can be split into
            # successful purchases, wrong purchases and the other outcomes.
            stopped = {r["task"] for r in left if r["valid"] and r["reward"] == -0.35}
            after_abstention[arm] = Counter(
                r["reward_type"] if r["valid"] else "invalid"
                for r in records
                if r["arm"] == arm and r["phase"] == "validation" and r["task"] in stopped
            )
        runs.append(
            dict(
                seed=seed,
                prior_validation_scores=prior_scores,
                terminals=counts,
                after_prior_early_abstention=after_abstention,
            )
        )
    return dict(
        tasks=len(ids),
        runs=runs,
        lower_vs_prior={arm: contrast(ids, old[arm], new[arm]) for arm in ARMS},
        lower_vs_sft={arm: contrast(ids, base, new[arm]) for arm in ARMS},
        stratified_vs_independent=contrast(ids, new[ARMS[0]], new[ARMS[1]]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "current", "upstream", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    save(args.output, compare(args.prior, args.current, args.upstream))


if __name__ == "__main__":
    main()
