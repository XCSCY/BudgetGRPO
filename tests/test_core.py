import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from budgetgrpo.core import MODES, Metrics, Outcome, Scheduler, advantages
from budgetgrpo.shopping import evaluate_file, outcome
from budgetgrpo.study import paired, simulate, study


class CoreTests(unittest.TestCase):
    def test_exact_budget_and_feedback(self):
        for mode in MODES:
            sampler = Scheduler(range(12), mode)
            for batch in (1, 3, 7, 12):
                plan = sampler.plan(batch)
                self.assertEqual(len(plan), batch)
                self.assertEqual(sum(plan.values()), 4 * batch)
                self.assertTrue(set(plan.values()) <= {2, 4, 6, 8})
                if mode in ("fixed", "sampling"):
                    self.assertEqual(set(plan.values()), {4})
                sampler.record(plan, {i: [Outcome(i % 2, 100)] * n for i, n in plan.items()})

    def test_budget_moves(self):
        sampler = Scheduler(range(3), "allocation")
        for i in range(3):
            sampler.tasks[i].observe([Outcome(float(j % 2 and i), 100, not i) for j in range(24)])
        self.assertEqual(sampler.plan(3)[0], 2)

    def test_reject_bad_batches_before_recording(self):
        scheduler = Scheduler([1, 2])
        with self.assertRaises(ValueError):
            scheduler.record({1: 2, 2: 2}, {1: [Outcome(0, 3)] * 2, 2: []})
        self.assertEqual(scheduler.tasks[1].count, 0)
        with self.assertRaises(ValueError):
            Scheduler([1, 1])
        with self.assertRaises(ValueError):
            scheduler.plan(3)
        with self.assertRaises(ValueError):
            Outcome(float("nan"), 5)

    def test_invalid_and_constant_do_not_train(self):
        a, b = Outcome(1, 2, True), Outcome(-1, 2)
        self.assertIsNone(advantages([a, a]))
        self.assertIsNone(advantages([a, Outcome(0, 2, False, False)]))
        self.assertAlmostEqual(advantages([a, b])[0], 1)
        self.assertAlmostEqual(sum(advantages([a, b, b, b])), 0)
        with self.assertRaises(ValueError):
            advantages([a])
        stats = Metrics()
        for group in ([a, b], [a, a], [a, Outcome(0, 2, False, False)]):
            stats.add(group)
        self.assertEqual(stats.report()["informative"], 1)
        self.assertEqual(stats.report()["tokens"], 12)

    def test_reproducible_experiment(self):
        for mode in MODES:
            self.assertEqual(simulate(mode, 0, 4), simulate(mode, 0, 4))
        result = study(2, 4, 3)
        for rows in result["runs"].values():
            self.assertTrue(all(row["rollouts"] == 48 for row in rows))

    def test_pairing(self):
        result = paired(dict.fromkeys(range(5), False), dict.fromkeys(range(5), True))
        self.assertEqual(result["mcnemar_p"], 0.0625)
        self.assertEqual(result["delta_ci95"], [1, 1])
        with self.assertRaises(ValueError):
            paired({1: True}, {2: False})

    def test_missing_rows_stay_in_denominator(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.jsonl"
            line = '{"task_id":1}\n'
            path.write_text(line)
            self.assertEqual(evaluate_file(path, [1, 2]), ({1: False, 2: False}, 1))
            path.write_text(line * 2)
            with self.assertRaises(ValueError):
                evaluate_file(path, [1, 2])

    def test_strict_terminal(self):
        detail = dict(
            reward_version="shopsimulator-reward-v3",
            reward_valid=True,
            termination_reason="gold_purchase",
            reward_type="gold_purchase",
            purchase_success=True,
        )
        end = dict(done=True, over=True, reward=1, reward_detail=detail)
        row = dict(status="done", done=True, terminal_result=end)
        self.assertTrue(outcome(row, 12).success)
        detail["reward_type"] = "valid_alternative_purchase"
        self.assertFalse(outcome(row, 12).success)
        detail["reward_valid"] = False
        self.assertFalse(outcome(row, 12).valid)
