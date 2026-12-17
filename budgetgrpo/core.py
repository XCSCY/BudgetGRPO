"""Plan a round before observing its rewards. No ML dependency required."""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from random import Random
from statistics import fmean, pstdev

MODES = ("fixed", "sampling", "allocation", "budgetgrpo")


@dataclass(frozen=True)
class Outcome:
    reward: float
    tokens: int
    success: bool = False
    valid: bool = True

    def __post_init__(self):
        if not math.isfinite(self.reward) or type(self.tokens) is not int or self.tokens < 0:
            raise ValueError("Expected a finite reward and nonnegative token count")
        if self.success and not self.valid:
            raise ValueError("An invalid trajectory cannot succeed")


def advantages(group: Sequence[Outcome]) -> list[float] | None:
    """Drop a whole group on invalid feedback, never impute a neutral reward."""
    if len(group) < 2:
        raise ValueError("GRPO requires at least two rollouts per task")
    rewards = [r.reward for r in group]
    if not all(r.valid for r in group) or max(rewards) - min(rewards) <= 1e-8:
        return None
    mean, scale = fmean(rewards), pstdev(rewards)
    return [(r - mean) / (scale + 1e-8) for r in rewards]


@dataclass
class History:
    rewards: Counter = field(default_factory=Counter)
    count: int = 0
    tokens: int = 0
    successes: int = 0

    def observe(self, group):
        for r in group:
            self.count += 1
            self.tokens += r.tokens
            if r.valid:
                self.rewards[round(r.reward, 6)] += 1
                self.successes += int(r.success)

    def useful(self, n):
        # A weak two-outcome prior gives unseen and constant tasks another chance.
        valid = self.rewards.total()
        masses = [*self.rewards.values(), 0.5, 0.5]
        p_valid = (valid + 8) / (self.count + 8)
        return p_valid**n * (1 - sum((m / (valid + 1)) ** n for m in masses))

    def weight(self, reference_cost):
        relative_cost = (self.tokens + reference_cost) / ((self.count + 1) * reference_cost)
        mastery = (self.successes + 1) / (self.rewards.total() + 2)
        return (self.useful(4) + 0.1) * (1.25 - mastery) / math.sqrt(relative_cost)


class Scheduler:
    def __init__(self, task_ids, mode="budgetgrpo", seed=0, exploration=0.15):
        ids = list(task_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Need a nonempty list of unique task IDs")
        if mode not in MODES or not 0 <= exploration <= 1:
            raise ValueError("Unsupported mode or exploration probability")
        self.tasks = {i: History() for i in ids}
        self.mode = mode
        self.exploration = exploration
        self.rng = Random(seed)

    def plan(self, batch: int) -> dict[int, int]:
        if not 1 <= batch <= len(self.tasks):
            raise ValueError("Batch must fit the task pool")
        pool = list(self.tasks)
        total = sum(h.count for h in self.tasks.values())
        reference = max(1, sum(h.tokens for h in self.tasks.values()) / max(total, 1))
        weights = {i: self.tasks[i].weight(reference) for i in pool}
        if self.mode in ("sampling", "budgetgrpo"):
            selected = []
            for _ in range(batch):
                if self.rng.random() < self.exploration:
                    task = self.rng.choice(pool)
                else:
                    task = self.rng.choices(pool, [weights[i] for i in pool])[0]
                selected.append(task)
                pool.remove(task)
        else:
            selected = self.rng.sample(pool, batch)
        if self.mode in ("fixed", "sampling"):
            return dict.fromkeys(selected, 4)

        # Allocate pairs on estimated marginal gain. Keep the round at exactly 4B.
        sizes = dict.fromkeys(selected, 2)

        def gain(i):
            h, n = self.tasks[i], sizes[i]
            return (h.useful(n + 2) - h.useful(n)) * weights[i]

        for _ in range(batch):
            best = max((i for i in selected if sizes[i] < 8), key=gain)
            sizes[best] += 2
        return sizes

    def record(self, plan, groups):
        if groups.keys() != plan.keys() or any(len(groups[i]) != n for i, n in plan.items()):
            raise ValueError("Rollouts must exactly match the plan")
        if not self.tasks.keys() >= plan.keys():
            raise ValueError("Unknown task ID")
        signals = {i: advantages(group) for i, group in groups.items()}
        for i, group in groups.items():
            self.tasks[i].observe(group)
        return signals


@dataclass
class Metrics:
    groups: int = 0
    invalid: int = 0
    constant: int = 0
    tokens: int = 0
    rollouts: int = 0
    successes: int = 0
    sizes: Counter = field(default_factory=Counter)

    def add(self, group):
        signal = advantages(group)
        self.groups += 1
        self.sizes[len(group)] += 1
        self.rollouts += len(group)
        self.tokens += sum(r.tokens for r in group)
        self.successes += sum(r.success for r in group)
        if any(not r.valid for r in group):
            self.invalid += 1
        elif signal is None:
            self.constant += 1

    def report(self):
        kept = self.groups - self.invalid - self.constant
        return dict(
            groups=self.groups,
            rollouts=self.rollouts,
            tokens=self.tokens,
            informative=kept,
            invalid=self.invalid,
            constant=self.constant,
            informative_rate=kept / self.groups if self.groups else None,
            groups_per_million_tokens=kept * 1e6 / self.tokens if self.tokens else None,
            sampled_success=self.successes / self.rollouts if self.rollouts else None,
            group_sizes=dict(sorted(self.sizes.items())),
        )
