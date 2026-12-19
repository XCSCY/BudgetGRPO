import importlib.util
import unittest
from dataclasses import replace
from unittest.mock import Mock

from budgetgrpo.report import audit_rounds

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch

    from budgetgrpo.menu import Decision
    from budgetgrpo.policy import group_menus, reference_distributions, update


@unittest.skipUnless(TORCH, "requires torch")
class RegularizationTests(unittest.TestCase):
    def setUp(self):
        class Menu(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scores = torch.nn.Parameter(torch.tensor([0.7, -0.1, 0.3]))

            def candidate_logits(self, prompt, codes):
                return self.scores[codes]

        self.model = Menu().eval()
        self.turn = Decision(torch.tensor([[1]]), torch.arange(3), 0, torch.empty(0), 1.5, 0.15)
        self.turn.old = self.turn.log_probs(self.model).detach()
        self.start = [torch.tensor([0.2, 0.9, -0.2])]

    def test_reference_is_restored_after_failed_forward(self):
        snapshot = self.model.scores.detach().clone()
        failing = Mock()
        failing.distribution.side_effect = RuntimeError("failure")
        with self.assertRaisesRegex(RuntimeError, "failure"):
            reference_distributions(self.model, [self.turn, failing], self.start)
        torch.testing.assert_close(self.model.scores, snapshot, rtol=0, atol=0)

    def test_exact_kl_gradient_with_exploration_and_equal_rollout_weights(self):
        initial = self.model.scores.detach().clone()
        p = self.turn.distribution(self.model)
        ref = (self.start[0] / 1.5).softmax(0) * 0.85 + 0.05
        kl = torch.distributions.kl_divergence(
            torch.distributions.Categorical(p), torch.distributions.Categorical(ref)
        )
        expected = torch.autograd.grad(0.3 * kl, self.model.scores)[0]
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        values = []
        update(
            self.model,
            optimizer,
            {1: [[self.turn], [self.turn, self.turn]]},
            {1: [1.0, -1.0]},
            epochs=1,
            kl_beta=0.3,
            reference=self.start,
            kl_values=values,
        )
        self.assertAlmostEqual(values[0], kl.item(), places=6)
        torch.testing.assert_close(self.model.scores, initial - 0.1 * expected)
        self.assertLess(self.turn.distribution(self.model)[0].item(), p[0].item())

    def test_reference_required_only_for_active_regularized_updates(self):
        opt = torch.optim.SGD(self.model.parameters(), lr=0.1)
        with self.assertRaises(ValueError):
            update(self.model, opt, {1: [[self.turn]]}, {1: [1.0]}, kl_beta=0.1)
        self.assertEqual(update(self.model, opt, {}, {1: None}, kl_beta=0.1), 0)
        self.assertEqual(update(self.model, opt, {1: [[self.turn]]}, {1: [1.0]}), 2)

    def test_shared_replay_matches_unshared_and_respects_distribution(self):
        b = replace(self.turn, index=1)
        b.old = b.log_probs(self.model).detach()
        other = replace(b, candidates=b.candidates.flip(0))
        entries = [(t, 1, 2) for t in (self.turn, b, other, replace(b, exploration=0.2))]
        self.assertEqual([len(g) for g in group_menus(entries)], [2, 1, 1])
        initial = self.model.scores.detach().clone()
        opt = torch.optim.SGD(self.model.parameters(), lr=0.1)
        args = (self.model, opt, {1: [[self.turn], [b]]}, {1: [1.0, -1.0]})
        update(*args)
        expected = self.model.scores.detach().clone()
        with torch.no_grad():
            self.model.scores.copy_(initial)
        update(*args, share_menus=True)
        torch.testing.assert_close(self.model.scores, expected)

    def test_bfloat16_keeps_small_penalty_when_advantages_cancel(self):
        self.model.to(dtype=torch.bfloat16)
        self.turn.old = self.turn.log_probs(self.model).detach()
        opt = torch.optim.SGD(self.model.parameters(), lr=0)
        norms = []
        for signals in ([1.0, -1.0], [0.0]):
            update(
                self.model,
                opt,
                {1: [[self.turn] for _ in signals]},
                {1: signals},
                epochs=1,
                kl_beta=1e-5,
                reference=self.start,
                grad_norms=norms,
            )
        self.assertGreater(norms[0], 0)
        self.assertEqual(norms[0], norms[1])


class LoggingTests(unittest.TestCase):
    def test_audit_checks_one_measurement_per_step(self):
        row = dict(
            round=0,
            plan={"a": 4},
            rewards={"a": [0, 0, 1, 1]},
            groups=1,
            informative=1,
            constant=0,
            invalid=0,
            rollouts=4,
            tokens=8,
            seconds=2,
            peak_bytes=None,
            optimizer_steps=2,
            grad_norms=[1.0, 0.6],
            kl_to_sft=[0.0, 0.1],
        )
        result = audit_rounds([row], {"a"}, 1, 1, kl_beta=0.1)
        self.assertAlmostEqual(result["mean_kl_to_sft"], 0.05)
        for values in ([0.0], [0, float("nan")], [0.0, -0.1]):
            with self.assertRaises(ValueError):
                audit_rounds([dict(row, kl_to_sft=values)], {"a"}, 1, 1, kl_beta=0.1)
