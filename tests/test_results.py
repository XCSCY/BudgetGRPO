"""Check the offline report against the published aggregates without model access."""

import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

from budgetgrpo.inspection import summarize
from budgetgrpo.report import read

DOCS = Path(__file__).resolve().parents[1] / "docs"


class CloudResultsTests(unittest.TestCase):
    def test_kl_replication_uses_distinct_seed_sets_and_matched_denominators(self):
        study = read(DOCS / "kl-replication.json")
        by_seed = {run["seed"]: run for run in study["runs"]}
        self.assertEqual(len(study["runs"]), 3)
        self.assertEqual(
            by_seed[43]["paired"], read(DOCS / "kl-results.json")["regularized_vs_control"]
        )
        tasks = study["tasks"]
        for section, seeds in (("replication", [42, 44]), ("all_seeds", [42, 43, 44])):
            self.assertEqual(study[section]["seeds"], seeds)
            for arm, metrics in study[section]["arms"].items():
                for compare, result in metrics.items():
                    wins, losses = [], []
                    for seed in seeds:
                        row = by_seed[seed]
                        after = row["regularized"][arm]
                        if compare == "vs_control":
                            before = row["control"][arm]["terminals"]
                            paired = row["paired"][arm]
                        else:
                            before = study["sft"]
                            paired = after["validation"]
                        self.assertEqual(sum(before.values()), tasks)
                        self.assertEqual(sum(after["terminals"].values()), tasks)
                        wins.append(paired["wins"])
                        losses.append(paired["losses"])
                        self.assertEqual(
                            after["terminals"]["gold_purchase"] - before["gold_purchase"],
                            wins[-1] - losses[-1],
                        )
                    self.assertEqual((wins, losses), (result["wins"], result["losses"]))
                    delta = (sum(wins) - sum(losses)) / (len(seeds) * tasks)
                    self.assertAlmostEqual(result["delta"], delta)

    def test_kl_transitions_reconcile_with_both_models_and_paired_scores(self):
        study = read(DOCS / "kl-results.json")
        control, regularized = (study["runs"][name] for name in ("control", "regularized"))
        self.assertEqual(regularized["settings"], dict(control["settings"], kl_beta=0.1))
        self.assertEqual(
            control["validation_counts"]["sft"], regularized["validation_counts"]["sft"]
        )
        for arm in ("budgetgrpo", "stratified"):
            result = study["regularized_vs_control"][arm]
            rows = result["transitions"]
            self.assertEqual(
                {k: sum(v.values()) for k, v in rows.items()}, control["validation_counts"][arm]
            )
            after = Counter()
            for counts in rows.values():
                after.update(counts)
            self.assertEqual(after, regularized["validation_counts"][arm])
            kept = rows["gold_purchase"]["gold_purchase"]
            self.assertEqual(result["wins"], after["gold_purchase"] - kept)
            self.assertEqual(result["losses"], sum(rows["gold_purchase"].values()) - kept)
            valid_pairs = sum(
                n for k, row in rows.items() for v, n in row.items() if "invalid" not in (k, v)
            )
            self.assertEqual(valid_pairs, result["both_valid"]["tasks"])
            self.assertEqual(result["tasks"], 50)
            self.assertTrue(result["first_round"]["matched_rollout_stats"])
            self.assertEqual(result["first_round"]["regularized_kl"][0], 0)
            for run in (control, regularized):
                training = run["arms"][arm]["training"]
                self.assertEqual(training["rollouts"], 576)
                self.assertEqual(training["optimizer_steps"], 48)
                self.assertEqual(run["frozen_search"]["queries"], 1702)

    def test_inspection_pairs_keep_invalid_tasks_and_count_list_stops(self):
        invalid = dict(task="a", list_stop=False, valid=False, success=False)
        stop = dict(
            task="b",
            list_stop=True,
            valid=True,
            success=False,
            reward=0,
            reward_type="early_abstain",
        )
        buy = dict(stop, list_stop=False, success=True, reward=1, reward_type="gold_purchase")
        summary = summarize([(invalid, invalid), (stop, buy)])
        self.assertEqual(summary["arms"]["baseline"]["stopped_on_list"], 1)
        self.assertEqual(summary["arms"]["inspect_first"]["terminals"]["invalid"], 1)
        self.assertEqual(summary["paired"]["valid"], 1)
        self.assertEqual(summary["paired"]["delta"], 0.5)

    def test_inspection_report_reconciles_with_terminal_counts(self):
        report = read(DOCS / "inspection-results.json")
        pairs = report["paired"]
        left, right = (report["arms"][name] for name in ("baseline", "inspect_first"))
        for arm in (left, right):
            counts = arm["terminals"]
            self.assertEqual(sum(counts.values()), pairs["tasks"])
            self.assertEqual(counts["gold_purchase"], arm["successes"])
            self.assertLessEqual(arm["stopped_on_list"], counts["early_abstain"])
        delta = right["successes"] - left["successes"]
        self.assertEqual(delta, pairs["wins"] - pairs["losses"])
        self.assertAlmostEqual(delta / pairs["tasks"], pairs["delta"])

    def test_learning_rate_results_reconcile_with_each_seed(self):
        prior = read(DOCS / "cloud-scale.json")
        current = read(DOCS / "lr-results.json")
        audit = read(DOCS / "lr-comparison.json")
        self.assertEqual(current["settings"], dict(prior["settings"], lr=1e-5))
        self.assertEqual(current["sft"], prior["sft"])
        self.assertEqual(audit["tasks"], current["validation_tasks"])
        rows = zip(prior["runs"], current["runs"], audit["runs"], strict=True)
        for i, (before, after, check) in enumerate(rows):
            self.assertEqual(before["seed"], after["seed"])
            self.assertEqual(after["seed"], check["seed"])
            counts = check["terminals"]
            self.assertEqual(sum(sum(c.values()) for c in counts.values()), 1702)
            for arm, row in after["arms"].items():
                self.assertEqual(sum(counts[f"{arm}/train"].values()), row["rollouts"])
                validation = counts[f"{arm}/validation"]
                self.assertEqual(sum(validation.values()), audit["tasks"])
                self.assertEqual(validation["gold_purchase"], row["successes"])
                paired = audit["lower_vs_prior"][arm]
                self.assertEqual(
                    row["successes"] - before["arms"][arm]["successes"],
                    paired["wins"][i] - paired["losses"][i],
                )
                self.assertEqual(
                    sum(check["after_prior_early_abstention"][arm].values()),
                    check["prior_validation_scores"][arm]["-0.35"],
                )

    def test_cloud_budget_and_paired_validation(self):
        study = read(DOCS / "cloud-scale.json")
        audit = read(DOCS / "cloud-scale-audit.json")
        paired = audit["paired"]
        runs = study["runs"]
        self.assertEqual([run["seed"] for run in runs], [42, 43, 44])
        self.assertEqual(study["validation_tasks"], paired["tasks"])
        self.assertEqual(paired["tasks"], 50)
        for run, pair in zip(runs, paired["runs"], strict=True):
            self.assertEqual(run["seed"], pair["seed"])
            self.assertEqual(run["stratified_vs_budgetgrpo"], pair["stratified"])
            self.assertEqual(run["frozen_search"]["queries"], 400 + 2 * 576 + 3 * 50)
            for arm, key in (("budgetgrpo", "original"), ("stratified", "stratified")):
                metrics = run["arms"][arm]
                self.assertEqual(metrics["successes"], pair[key]["successes"])
                self.assertEqual(metrics["rollouts"], 576)
                self.assertEqual(metrics["groups"], 144)
                self.assertEqual(
                    sum(metrics[k] for k in ("informative", "constant", "invalid")), 144
                )
                self.assertEqual(sum(int(k) * v for k, v in metrics["group_sizes"].items()), 576)

        for arm in ("budgetgrpo", "stratified"):
            rows = [run["arms"][arm] for run in runs]
            for field in ("rollouts", "groups", "informative", "single_path_groups"):
                self.assertEqual(study["summary"][arm][field], sum(row[field] for row in rows))
            rate = sum(row["successes"] for row in rows) / (len(rows) * paired["tasks"])
            self.assertAlmostEqual(rate, paired["success_rate"][arm])
            self.assertAlmostEqual(audit["metrics"][arm]["vs_sft"], rate - 27 / 50)

        # Omit each seed in turn to check the sensitivity table in the report.
        gaps = [r["stratified"]["successes"] - r["original"]["successes"] for r in paired["runs"]]
        self.assertAlmostEqual(paired["delta"], sum(gaps) / (len(gaps) * paired["tasks"]))
        self.assertEqual([sum(gaps) - gap for gap in gaps], [7, -2, 9])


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
