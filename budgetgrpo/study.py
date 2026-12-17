"""Paired synthetic stress test and paired evaluation utilities."""

import math
from random import Random
from statistics import fmean

from .core import MODES, Metrics, Outcome, Scheduler


def simulate(mode, seed, rounds=60, batch=8, tasks=64):
    if rounds < 1:
        raise ValueError("Need at least one round")
    scheduler = Scheduler(range(tasks), mode, seed)
    # Each arm sees the same per-task stream, independent of scheduling order.
    streams = [Random(f"{seed}:{i}") for i in range(tasks)]
    stats = Metrics()
    for _ in range(rounds):
        plan = scheduler.plan(batch)
        groups = {}
        for i, size in plan.items():
            rng = streams[i]
            p, cost = [(0.99, 320), (0.55, 560), (0.18, 900), (0.01, 1500)][i % 4]
            group = []
            for _ in range(size):
                win = rng.random() < p
                valid = rng.random() >= 0.01
                tokens = rng.randint(cost * 3 // 4, cost * 5 // 4)
                group.append(Outcome(float(win), tokens, win and valid, valid))
            groups[i] = group
            stats.add(group)
        scheduler.record(plan, groups)
    return stats.report()


def study(seeds, rounds, batch):
    if seeds < 1:
        raise ValueError("Need at least one seed")
    runs = {mode: [simulate(mode, s, rounds, batch) for s in range(seeds)] for mode in MODES}
    summary = {}
    for mode, rows in runs.items():
        summary[mode] = {
            k: fmean(r[k] for r in rows)
            for k in ("informative_rate", "groups_per_million_tokens", "tokens", "sampled_success")
        }
        differences = [
            a["groups_per_million_tokens"] - b["groups_per_million_tokens"]
            for a, b in zip(rows, runs["fixed"], strict=True)
        ]
        summary[mode]["delta_vs_fixed_ci95"] = bootstrap(differences)
    return {
        "source": "synthetic-static-policy",
        "seeds": seeds,
        "rounds": rounds,
        "batch": batch,
        "rollouts_per_run": rounds * batch * 4,
        "summary": summary,
        "runs": runs,
    }


def bootstrap(values):
    rng = Random(2026)
    means = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(2000))
    return [means[49], means[1949]]


def paired(left, right):
    """The caller supplies the entire frozen split. Missing outcomes count as failures."""
    if not left or left.keys() != right.keys():
        raise ValueError("Expected identical nonempty task sets")
    if any(type(v) is not bool for arm in (left, right) for v in arm.values()):
        raise ValueError("Paired outcomes must be booleans")
    diff = [int(right[i]) - int(left[i]) for i in sorted(left)]
    wins, losses = diff.count(1), diff.count(-1)
    n = wins + losses
    tail = sum(math.comb(n, j) for j in range(min(wins, losses) + 1))
    return dict(
        tasks=len(diff),
        wins=wins,
        losses=losses,
        delta=fmean(diff),
        delta_ci95=bootstrap(diff),
        mcnemar_p=min(1.0, (2 * tail) / (1 << n)),
    )
