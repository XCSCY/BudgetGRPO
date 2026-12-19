import unittest
from random import Random

from budgetgrpo.reserve import partition


def task(i):
    return dict(task_id=i, messages=[dict(role="user", content=f"Task {i}")])


class ReserveTests(unittest.TestCase):
    def test_excludes_exact_menu_dev_and_preserves_order(self):
        rng = Random(42)
        rng.sample(range(800), 64)
        seen = set(rng.sample(range(800, 1000), 32))
        ids = partition([task(i) for i in range(800)], [task(i) for i in range(800, 1000)])
        self.assertEqual(ids, [i for i in range(800, 1000) if i not in seen])

    def test_duplicate_request_and_overlapping_task_fail(self):
        train = [task(i) for i in range(80)]
        dev = [task(i) for i in range(80, 120)]
        duplicate = partition(train, dev)[0] - 80
        dev[duplicate]["messages"][0]["content"] = " TASK  0 "
        with self.assertRaises(ValueError):
            partition(train, dev)
        dev[duplicate] = task(0)
        with self.assertRaises(ValueError):
            partition(train, dev)
