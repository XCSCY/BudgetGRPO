import unittest

from budgetgrpo.core import MODES, Outcome, Scheduler
from budgetgrpo.experiment import comparison, evaluate, pilot_round, stream_seed
from budgetgrpo.report import audit_rounds, reward_changes


class ExperimentTests(unittest.TestCase):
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
