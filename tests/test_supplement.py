import hashlib
import unittest
from pathlib import Path

from budgetgrpo.report import read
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
    def test_published_metrics_are_bound_to_the_frozen_task_and_model_order(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        manifest = docs / "supplement-lock.json"
        lock = read(manifest)
        report = read(docs / "supplement-results.json")
        raw = manifest.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(report["manifest_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(
            lock["ordered_ids_sha256"], read(docs / "reserve.json")["ordered_ids_sha256"]
        )
        self.assertEqual(list(KEYS), lock["order"])
        self.assertEqual(set(lock["adapters"]), set(report["terminals"]))
        self.assertEqual(report["interactions"], len(KEYS) * lock["tasks"])
        counts = report["terminals"]
        for outcomes in counts.values():
            self.assertEqual(sum(outcomes.values()), lock["tasks"])
        self.assertEqual(lock["seeds"], [row["seed"] for row in report["paired"]])
        for metric, before, after in (
            ("regularized_vs_control", "control", "regularized"),
            ("control_vs_sft", "sft", "control"),
            ("regularized_vs_sft", "sft", "regularized"),
        ):
            result = report[metric]
            total = 0
            for i, seed in enumerate(lock["seeds"]):
                left = counts["sft" if before == "sft" else f"{seed}-{before}"]
                right = counts[f"{seed}-{after}"]
                gap = right["gold_purchase"] - left["gold_purchase"]
                self.assertEqual(gap, result["wins"][i] - result["losses"][i])
                total += gap
            self.assertAlmostEqual(result["delta"], total / (lock["tasks"] * len(lock["seeds"])))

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
