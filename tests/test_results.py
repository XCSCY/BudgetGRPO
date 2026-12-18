"""Check the offline report against the published aggregates without model access."""

import hashlib
import json
import unittest
from pathlib import Path

from budgetgrpo.report import read

DOCS = Path(__file__).resolve().parents[1] / "docs"


class ResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = (DOCS / "results.html").read_text(encoding="utf-8")
        payload = html.split('<script type="application/json" id="data">')[1].split("</script>")[0]
        cls.dashboard = json.loads(payload)

    def test_training_counts_match_the_study(self):
        training = self.dashboard["training"]
        for run in read(DOCS / "stratified-results.json")["runs"]:
            for arm, metrics in run["arms"].items():
                displayed = training[str(run["seed"])][arm]
                for key in ("single_path_groups", "groups", "rollouts", "informative", "invalid"):
                    self.assertEqual(displayed[key], metrics[key])
                self.assertEqual(
                    metrics["groups"],
                    metrics["informative"] + metrics["constant"] + metrics["invalid"],
                )

    def test_paired_reports_match_the_lock_and_dashboard(self):
        # Git may have converted LF to CRLF when checking out this published manifest.
        lock = (DOCS / "evaluation-lock.json").read_bytes().replace(b"\r\n", b"\n")
        for name, split, count in (
            ("validation", "grpo/validation", 50),
            ("heldout", "evaluation/tasks", 200),
        ):
            with self.subTest(split=split):
                data = read(DOCS / f"{name}-review.json")
                self.assertEqual(self.dashboard["reports"][name], data)
                self.assertEqual(data["manifest_sha256"], hashlib.sha256(lock).hexdigest())
                self.assertEqual(data["split"], split)
                self.assertEqual(data["tasks"], count)
                runs = data["runs"]
                self.assertEqual([r["seed"] for r in runs], json.loads(lock)["seeds"])
                for r in runs:
                    a, b = r["original"], r["stratified"]
                    self.assertEqual((a["tasks"], b["tasks"]), (count, count))
                    self.assertEqual(b["successes"] - a["successes"], b["wins"] - b["losses"])
                    self.assertAlmostEqual(b["delta"], (b["wins"] - b["losses"]) / count)
                for arm, key in (("budgetgrpo", "original"), ("stratified", "stratified")):
                    total = sum(r[key]["successes"] for r in runs)
                    self.assertAlmostEqual(data["success_rate"][arm], total / (count * len(runs)))
                rates = data["success_rate"]
                self.assertAlmostEqual(data["delta"], rates["stratified"] - rates["budgetgrpo"])
