import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from budgetgrpo.experiment import save
from budgetgrpo.kl_replication import REPLICATION, SEEDS, contrasts
from budgetgrpo.kl_study import check_pair, paired_metrics, transitions


class KLStudyTests(unittest.TestCase):
    def test_exploratory_seed_cannot_change_replication_estimate(self):
        def records(flag):
            return [dict(task=1, success=flag), dict(task=2, success=False)]

        def policies(flag):
            return dict(stratified=records(flag), budgetgrpo=records(False))

        runs = {
            s: dict(sft=records(False), control=policies(s == 44), regularized=policies(s != 44))
            for s in SEEDS
        }
        new = contrasts([1, 2], runs, REPLICATION)
        all_three = contrasts([1, 2], runs, SEEDS)
        self.assertEqual(new["seeds"], [42, 44])
        result = new["arms"]["stratified"]["vs_control"]
        self.assertEqual(result["wins"], [1, 0])
        self.assertEqual(result["losses"], [0, 1])
        self.assertEqual(result["task_bootstrap_ci95"], [0, 0])
        self.assertAlmostEqual(all_three["arms"]["stratified"]["vs_control"]["delta"], 1 / 6)
        self.assertEqual(new["arms"]["budgetgrpo"]["vs_sft"]["delta"], 0)

    def test_valid_only_sensitivity_does_not_change_primary_denominator(self):
        valid = dict(task=1, valid=True, reward=1, success=True)
        invalid = dict(task=2, valid=False, reward=0, success=False)
        report = paired_metrics([valid, invalid], [dict(valid, task=2), valid])
        self.assertEqual(report["delta"], 0.5)
        self.assertEqual(report["both_valid"]["tasks"], 1)
        self.assertEqual(report["both_valid"]["delta"], 0)
        self.assertIsNone(paired_metrics([invalid], [invalid])["both_valid"])

    def test_config_and_starting_records_must_match(self):
        with TemporaryDirectory() as tmp:
            left, right = Path(tmp) / "left", Path(tmp) / "right"
            settings = dict(seed=43, share_menus=True, stratified_study=True)
            for folder in (left, right):
                folder.mkdir()
                save(folder / "sft.json", [])
                save(folder / "warmup.json", {})
            save(left / "settings.json", settings)
            for change in (
                dict(seed=42),
                dict(share_menus=False),
                dict(kl_beta=0),
                dict(kl_beta=-0.1),
            ):
                save(right / "settings.json", dict(settings, kl_beta=0.1) | change)
                with self.assertRaises(ValueError):
                    check_pair(left, right)
            save(right / "settings.json", dict(settings, kl_beta=0.1))
            check_pair(left, right)
            save(right / "warmup.json", {"1": []})
            with self.assertRaises(ValueError):
                check_pair(left, right)

    def test_transitions_include_invalid_and_unchanged_and_ignore_order(self):
        left = {1: "early_abstain", 2: "early_abstain", 3: "invalid"}
        right = {3: "wrong_purchase", 2: "early_abstain", 1: "gold_purchase"}
        self.assertEqual(
            transitions(left, right),
            {
                "early_abstain": {"gold_purchase": 1, "early_abstain": 1},
                "invalid": {"wrong_purchase": 1},
            },
        )
        del right[1]
        with self.assertRaises(ValueError):
            transitions(left, right)
