import unittest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from budgetgrpo.core import MODES, Outcome, Scheduler
from budgetgrpo.experiment import (
    check_design,
    comparison,
    evaluate,
    pilot_round,
    save,
    stratified_draws,
    stream_seed,
)
from budgetgrpo.report import (
    aggregate,
    audit_rounds,
    read,
    reward_changes,
    summarize,
    warmup_bounds,
)
from budgetgrpo.shopping import terminal_labels


class ExperimentTests(unittest.TestCase):
    def test_terminal_labels_use_explicit_fields_only(self):
        detail = dict(reward_type="early_abstain", termination_reason="stop", page="private")
        labels = terminal_labels({"terminal_result": {"reward_detail": detail}})
        self.assertEqual(labels, dict(reward_type="early_abstain", termination_reason="stop"))
        self.assertEqual(
            terminal_labels({"terminal_result": None}),
            dict(reward_type=None, termination_reason=None),
        )

    def test_strata_cover_each_decision_and_are_reproducible(self):
        for n in (2, 4, 6, 8):
            draws = stratified_draws(42, 17, 4, n, 8)
            self.assertEqual(draws, stratified_draws(42, 17, 4, n, 8))
            self.assertNotEqual(draws, stratified_draws(42, 17, 4 + n, n, 8))
            self.assertNotEqual(draws, stratified_draws(42, 18, 4, n, 8))
            for column in zip(*draws, strict=True):
                self.assertEqual(sorted(int(n * x) for x in column), list(range(n)))

    def test_stratification_uses_planned_sizes_and_counts_paths(self):
        scheduler = Scheduler([1, 2], seed=42)

        def rollout(phase, task, attempt, draws):
            index = int(draws[0] * 4)
            return Outcome(0.0, 1), [SimpleNamespace(index=index)]

        row = pilot_round(
            scheduler,
            2,
            rollout,
            lambda *args, **kwargs: 0,
            draw_group=lambda task, start, n: stratified_draws(42, task, start, n, 8),
            track_paths=True,
        )
        self.assertEqual(row["rollouts"], 8)
        self.assertEqual(row["distinct_paths"], {1: 4, 2: 4})
        self.assertEqual(row["constant"], 2)

    def test_warmup_bounds_are_sufficient_for_uniform_allocation(self):
        group = [vars(Outcome(i % 2, 3)) for i in range(4)]
        self.assertTrue(warmup_bounds({"a": group, "b": group})["uniform_guaranteed"])
        costly = [vars(Outcome(1, 1000, True)) for _ in range(4)]
        cheap = [vars(Outcome(0, 1)) for _ in range(4)]
        warm = {"a": costly, "b": cheap}
        self.assertFalse(warmup_bounds(warm)["uniform_guaranteed"])
        scheduler = Scheduler(warm, mode="allocation")
        for task, rows in warm.items():
            scheduler.tasks[task].observe(Outcome(**row) for row in rows)
        self.assertEqual(scheduler.plan(2), {"a": 2, "b": 6})

    def make_run(self, root, seed, success=True, lr=1e-6, study=False):
        path = root / f"seed-{seed}"
        path.mkdir()
        pool = Random(seed).sample([1, 2, 3], 2)
        config = dict(seed=seed, train_pool=pool, rounds=1, batch=2, warmup_per_task=1, lr=lr)
        if study:
            config.update(stratified_study=True, search_adapter_sha256="a" * 64)
            save(path / "search.json", dict(queries=21, tasks=3))
        save(path / "settings.json", config)
        save(path / "warmup.json", {i: [vars(Outcome(1, 2))] for i in pool})
        baseline = evaluate([4], lambda *args: Outcome(float(success), 1, success))
        save(path / "sft.json", baseline)
        summary = {"sft": comparison(baseline, baseline)}
        for mode in ("budgetgrpo", "stratified") if study else MODES:
            folder = path / mode
            folder.mkdir()
            save(folder / "validation.json", baseline)
            sizes = (2, 6) if mode == "budgetgrpo" else (4, 4)
            plan = dict(zip(pool, sizes, strict=True))
            row = dict(
                round=0,
                groups=2,
                rollouts=8,
                plan=plan,
                rewards={i: [0, 1] * (n // 2) for i, n in plan.items()},
                informative=2,
                constant=0,
                invalid=0,
                optimizer_steps=2,
                grad_norms=[1, 1],
                peak_bytes=10,
                tokens=10,
                seconds=2,
            )
            if study:
                row["distinct_paths"] = {i: n for i, n in plan.items()}
            save(folder / "training.json", [row])
            summary[mode] = dict(summary["sft"], delta_l2=0.01, rollouts=8)
        save(path / "summary.json", summary)

    @patch(
        "budgetgrpo.report.splits", return_value={"grpo/train": [1, 2, 3], "grpo/validation": [4]}
    )
    def test_paired_sampling_report_and_path_audit(self, _):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for seed in (1, 2):
                self.make_run(root, seed, study=True)
            result = aggregate(root, root, [1, 2])
            self.assertEqual(set(result["summary"]), {"budgetgrpo", "stratified"})
            self.assertEqual(result["summary"]["stratified"]["distinct_paths"], 16)
            self.assertEqual(
                result["summary"]["stratified"]["informative_delta_vs_budgetgrpo"], [0, 0]
            )
            self.assertIn("stratified_vs_budgetgrpo", result["runs"][0])
            path = root / "seed-1" / "stratified" / "training.json"
            rows = read(path)
            for bad in (0, 5, 1.5):
                counts = rows[0]["distinct_paths"]
                counts[next(iter(counts))] = bad
                save(path, rows)
                with self.assertRaises(ValueError):
                    summarize(root / "seed-1", root)

    @patch(
        "budgetgrpo.report.splits", return_value={"grpo/train": [1, 2, 3], "grpo/validation": [4]}
    )
    def test_multiseed_keeps_validation_denominator_and_checks_baseline(self, _):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_run(root, 1)
            self.make_run(root, 2)
            self.make_run(root, 3, success=False)
            self.make_run(root, 4, lr=1e-4)
            result = aggregate(root, root, [1, 2])
            self.assertEqual(result["validation_tasks"], 1)
            self.assertEqual(result["summary"]["fixed"]["rollouts"], 16)
            self.assertEqual(result["summary"]["fixed"]["nonuniform_rounds"], 0)
            self.assertEqual(result["summary"]["budgetgrpo"]["nonuniform_rounds"], 2)
            for seeds in ([1, 1], [1, 3], [1, 4]):
                with self.assertRaises(ValueError):
                    aggregate(root, root, seeds)

    @patch(
        "budgetgrpo.report.splits", return_value={"grpo/train": [1, 2, 3], "grpo/validation": [4]}
    )
    def test_frozen_search_requires_all_phases(self, _):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_run(root, 1)
            path = root / "seed-1"
            config = path / "settings.json"
            save(config, dict(read(config), search_adapter_sha256="a" * 64))
            # 2 warmup, 4 * 8 training and 5 * 1 validation queries.
            for queries, tasks in ((38, 3), (39, 2), (40, 3)):
                save(path / "search.json", dict(queries=queries, tasks=tasks))
                with self.assertRaises(ValueError):
                    summarize(path, root)
            save(path / "search.json", dict(queries=39, tasks=3))
            self.assertEqual(summarize(path, root)["frozen_search"]["queries"], 39)

    def test_design_limits_and_distinct_seeds(self):
        config = dict(
            batch=6,
            pool_size=12,
            rounds=4,
            seeds=[42, 43, 44],
            lr=1e-4,
            kl_beta=0.0,
            stratified_study=False,
            search_adapter=None,
        )
        check_design(SimpleNamespace(**config), 12)
        for change in (
            {"seeds": [42, 42]},
            {"batch": 13},
            {"pool_size": 13},
            {"rounds": 0},
            {"lr": 0},
            {"lr": float("nan")},
            {"kl_beta": -0.1},
            {"kl_beta": float("inf")},
            {"lr": float("inf")},
            {"stratified_study": True},
        ):
            with self.assertRaises(ValueError):
                check_design(SimpleNamespace(**{**config, **change}), 12)

    def test_equal_budget_and_task_streams(self):
        for mode in MODES:
            scheduler = Scheduler(range(6), mode, seed=42)
            seen = set()

            def rollout(phase, task, attempt, seen=seen):
                key = stream_seed(42, phase, task, attempt)
                self.assertNotIn(key, seen)
                seen.add(key)
                return Outcome(float(attempt % 2), 3), [attempt]

            def update(traces, signals, grad_norms):
                for i, values in signals.items():
                    self.assertEqual(len(traces[i]), len(values))
                    self.assertAlmostEqual(sum(values), 0)
                return 2

            for _ in range(3):
                row = pilot_round(scheduler, 2, rollout, update)
                self.assertEqual(row["rollouts"], 8)
                self.assertEqual(row["informative"], 2)
            self.assertEqual(len(seen), 24)

    def test_paired_validation(self):
        def rollout(phase, task, attempt):
            self.assertEqual((phase, attempt), ("validation", 0))
            return Outcome(1, 2, True) if task == 1 else Outcome(0, 2, False, False)

        rows = evaluate([1, 2], rollout)
        result = comparison(rows, rows[::-1])
        self.assertEqual((result["valid"], result["tasks"], result["successes"]), (1, 2, 1))
        self.assertEqual(result["delta"], 0)
        with self.assertRaises(ValueError):
            comparison(rows, rows + rows)
        with self.assertRaises(ValueError):
            comparison(rows, rows[:1])

    def test_audit_uses_actual_group_sizes_and_rejects_bad_counts(self):
        row = dict(
            round=0,
            plan={"a": 2, "b": 6},
            rewards={"a": [None, 1], "b": [1, 1, 0, 0, 1, 1]},
            informative=1,
            constant=0,
            invalid=1,
            groups=2,
            rollouts=8,
            optimizer_steps=2,
            grad_norms=[0.5, 0.25],
            peak_bytes=1024,
            tokens=20,
            seconds=1,
        )
        stats = audit_rounds([row], {"a", "b"}, 1, 2)
        self.assertEqual(stats["sizes"], {2: 1, 6: 1})
        self.assertEqual(stats["invalid"], 1)
        self.assertEqual(stats["invalid_group_rollouts"], 2)
        for change in (
            {"constant": 1},
            {"plan": {"a": 4, "b": 4}},
            {"grad_norms": [0.2]},
            {"optimizer_steps": 1, "grad_norms": [0.2]},
            {"rewards": {"a": [None, 1], "b": [float("nan")] * 6}},
            {"rollouts": 7},
        ):
            with self.assertRaises(ValueError):
                audit_rounds([{**row, **change}], {"a", "b"}, 1, 2)

    def test_reward_change_pairs_valid_tasks_even_if_success_never_changes(self):
        before = evaluate([1, 2, 3], lambda *args: Outcome(0.5, 2))
        after = [
            {**before[2], "reward": 0.25},
            {**before[1], "valid": False, "reward": 0},
            before[0],
        ]
        self.assertEqual(
            reward_changes(before, after),
            dict(paired_valid=2, improved=0, declined=1, mean_delta=-0.125),
        )
        with self.assertRaises(ValueError):
            reward_changes(before, [{**after[0], "reward": float("inf")}])
