import unittest

from budgetgrpo.stability import audit_labels, contrast


class StabilityTests(unittest.TestCase):
    def test_pairs_are_by_task_and_stay_together_across_seeds(self):
        a = [dict(task=1, success=True), dict(task=2, success=False)]
        b = [dict(task=2, success=True), dict(task=1, success=False)]
        result = contrast([1, 2], [a, b], [b, a])
        self.assertEqual(result["wins"], [1, 1])
        self.assertEqual(result["losses"], [1, 1])
        self.assertEqual(result["task_bootstrap_ci95"], [0, 0])
        with self.assertRaises(ValueError):
            contrast([1, 2], [a], [[b[0], b[0]]])

    def test_terminals_match_task_attempt_and_reward(self):
        record = dict(
            arm="stratified",
            phase="train",
            task=9,
            attempt=4,
            valid=True,
            success=False,
            reward=-0.35,
            reward_type="early_abstain",
            termination_reason="early_abstain",
        )
        ref = [(("stratified", "train", 9, 4), {"valid": True, "reward": -0.35})]
        counts = audit_labels([record], ref)
        self.assertEqual(counts["stratified/train"]["early_abstain"], 1)
        for change in (dict(attempt=3), dict(reward_type="wrong_purchase"), dict(reward=0.0)):
            with self.assertRaises(ValueError):
                audit_labels([dict(record, **change)], ref)
        with self.assertRaises(ValueError):
            audit_labels([], ref)

    def test_invalid_has_no_inferred_label(self):
        row = dict(arm="sft", phase="validation", task=2, attempt=0, valid=False)
        counts = audit_labels([row], [(("sft", "validation", 2, 0), {"valid": False})])
        self.assertEqual(counts["sft/validation"], {"invalid": 1})
