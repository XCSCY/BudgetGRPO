import unittest

from budgetgrpo.supplement import KEYS, fingerprint, summarize


def row(task, success=False, valid=True):
    return dict(
        task=task,
        success=success,
        valid=valid,
        reward=float(success),
        reward_type="gold_purchase" if success else "early_abstain",
        query_sha256=f"query-{task}",
    )


class SupplementTests(unittest.TestCase):
    def test_full_order_fingerprint(self):
        ids = list(range(168))
        self.assertNotEqual(fingerprint(ids), fingerprint(ids[::-1]))
        for invalid in (ids[:-1], ids + [168], [1] * 168, [True, *ids[1:]]):
            with self.assertRaises(ValueError):
                fingerprint(invalid)

    def test_paired_baseline_and_invalid_denominator(self):
        records = {key: [row(1), row(2, valid=False)] for key in KEYS}
        records["sft"] = [row(1, True), row(2)]
        records["42-regularized"] = [row(1), row(2, True)]
        result = summarize([1, 2], records)
        self.assertEqual(result["interactions"], 14)
        self.assertEqual(result["terminals"]["42-control"]["invalid"], 1)
        self.assertEqual(result["regularized_vs_control"]["wins"], [1, 0, 0])
        self.assertAlmostEqual(result["regularized_vs_control"]["delta"], 1 / 6)
        self.assertAlmostEqual(result["regularized_vs_sft"]["delta"], -1 / 3)
        self.assertNotIn("query-", str(result))

    def test_reject_unpaired_or_mislabeled_records(self):
        records = {key: [row(1), row(2)] for key in KEYS}
        with self.assertRaises(ValueError):
            summarize([1, 2], {k: v for k, v in records.items() if k != "sft"})
        for changed in (
            [row(2), row(1)],
            [row(1), row(1)],
            [dict(row(1), query_sha256="changed"), row(2)],
            [dict(row(1), success=True), row(2)],
        ):
            with self.assertRaises(ValueError):
                summarize([1, 2], dict(records, sft=changed))
