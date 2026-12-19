"""Keep the offline dashboard aligned with its four published studies."""

import json
import unittest
from pathlib import Path

from budgetgrpo.report import read

DOCS = Path(__file__).resolve().parents[1] / "docs"


class OverviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = (DOCS / "overview.html").read_text(encoding="utf-8")
        payload = html.split('<script type="application/json" id="data">', 1)[1]
        cls.data = json.loads(payload.split("</script>", 1)[0])

    def check_comparison(self, key, tasks, counts, stats, baseline="pair"):
        study = self.data[key]
        comparison = study[baseline]
        self.assertEqual(study["tasks"], tasks)
        self.assertEqual(comparison["ci"], stats["task_bootstrap_ci95"])
        rows = comparison["rows"]
        self.assertEqual([row[:3] for row in rows], counts)
        self.assertEqual([row[3] for row in rows], stats["wins"])
        self.assertEqual([row[4] for row in rows], stats["losses"])
        for _, before, after, wins, losses in rows:
            self.assertEqual(after - before, wins - losses)

    def test_sampling_studies(self):
        for key, stats in (
            ("blind", read(DOCS / "heldout-review.json")),
            ("scale", read(DOCS / "cloud-scale-audit.json")["paired"]),
        ):
            with self.subTest(study=key):
                counts = [
                    [run["seed"], run["original"]["successes"], run["stratified"]["successes"]]
                    for run in stats["runs"]
                ]
                pairs = {
                    metric: [run["stratified"][metric] for run in stats["runs"]]
                    for metric in ("wins", "losses")
                }
                self.check_comparison(key, stats["tasks"], counts, stats | pairs)

    def test_replication_excludes_exploratory_seed(self):
        report = read(DOCS / "kl-replication.json")
        stats = report["replication"]["arms"]["stratified"]
        runs = {run["seed"]: run for run in report["runs"]}
        for baseline, comparison in (("pair", "vs_control"), ("sft", "vs_sft")):
            counts = []
            for seed in (42, 44):
                run = runs[seed]
                before = run["control"]["stratified"]["validation"]["successes"]
                after = run["regularized"]["stratified"]["validation"]["successes"]
                if baseline == "sft":
                    before = report["sft"]["gold_purchase"]
                counts.append([seed, before, after])
            self.check_comparison("kl", report["tasks"], counts, stats[comparison], baseline)

    def test_supplement_reuses_one_sft_evaluation(self):
        report = read(DOCS / "supplement-results.json")
        successes = {k: v["gold_purchase"] for k, v in report["terminals"].items()}
        for baseline, comparison in (
            ("pair", "regularized_vs_control"),
            ("sft", "regularized_vs_sft"),
        ):
            counts = []
            for seed in (42, 43, 44):
                control = "sft" if baseline == "sft" else f"{seed}-control"
                counts.append([seed, successes[control], successes[f"{seed}-regularized"]])
            self.check_comparison("supp", report["tasks"], counts, report[comparison], baseline)
