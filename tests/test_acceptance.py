import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from budgetgrpo.acceptance import KEYS, adapter_hashes, summarize
from budgetgrpo.experiment import save


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.rows = {
            key: [
                dict(task=1, success=key.endswith("/stratified"), valid=True, reward=1.0, tokens=2),
                dict(task=2, success=False, valid=False, reward=0.0, tokens=0),
            ]
            for key in KEYS
        }

    def test_task_denominator_is_shared_across_seeds(self):
        self.rows[KEYS[1]].reverse()
        result = summarize([1, 2], self.rows)
        self.assertEqual(result["tasks"], 2)
        self.assertEqual(result["success_rate"]["stratified"], 0.5)
        self.assertEqual(result["delta"], 0.5)
        self.assertEqual(result["task_bootstrap_ci95"], [0.0, 1.0])
        self.assertEqual(result["runs"][0]["stratified"]["valid"], 1)

    def test_incomplete_and_invalid_inputs_rejected(self):
        for key, change in (
            ("missing", lambda x: x.pop(KEYS[0])),
            ("duplicate", lambda x: x[KEYS[0]].append(x[KEYS[0]][0])),
            ("invalid", lambda x: x[KEYS[0]][1].update(success=True)),
            ("unknown", lambda x: x[KEYS[0]][0].update(task=99)),
        ):
            with self.subTest(key):
                rows = deepcopy(self.rows)
                change(rows)
                with self.assertRaises(ValueError):
                    summarize([1, 2], rows)

    def test_adapter_hash_ignores_only_machine_path(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            weights = path / "adapter_model.safetensors"
            weights.write_bytes(b"first")
            config = path / "adapter_config.json"
            save(config, dict(base_model_name_or_path="/a", r=8))
            start = adapter_hashes(path)
            save(config, dict(base_model_name_or_path="/b", r=8))
            self.assertEqual(adapter_hashes(path), start)
            save(config, dict(base_model_name_or_path="/b", r=16))
            self.assertNotEqual(adapter_hashes(path)["config"], start["config"])
            weights.write_bytes(b"second")
            self.assertNotEqual(adapter_hashes(path)["weights"], start["weights"])
