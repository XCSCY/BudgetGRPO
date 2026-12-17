import importlib.util
import unittest
from types import SimpleNamespace

from budgetgrpo.core import Scheduler

TORCH = importlib.util.find_spec("torch") is not None
SHOP = importlib.util.find_spec("shopping_grpo") is not None

if TORCH:
    import torch

    from budgetgrpo.policy import LocalPolicy, Turn, assistant, run_round, update


class StubEnvironment:
    released = 0

    def __init__(self, base_url):
        self.url = base_url

    def reset(self, task_id):
        return {"instruction": "find tea"}

    def step(self, action):
        if action != "search[tea]":
            raise ValueError(action)
        good = self.released % 2 == 0
        kind = "gold_purchase" if good else "wrong_purchase"
        return dict(
            done=True,
            over=True,
            reward=float(good),
            reward_detail=dict(
                reward_version="shopsimulator-reward-v3",
                reward_valid=True,
                purchase_success=good,
                termination_reason=kind,
                reward_type=kind,
            ),
        )

    def release(self):
        type(self).released += 1


@unittest.skipUnless(TORCH, "install the train extra for autograd tests")
class PolicyTests(unittest.TestCase):
    def setUp(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.table = torch.nn.Parameter(torch.zeros(4, 4))
                self.device = torch.device("cpu")
                self.generation_config = SimpleNamespace(eos_token_id=3)

            def forward(self, input_ids, use_cache):
                return SimpleNamespace(logits=self.table[input_ids])

            def generate(self, **kwargs):
                return torch.tensor([[0, 1, 2]])

        self.model = Tiny()

    def turn(self, token):
        t = Turn(torch.tensor([[0, 1, token]]), 2, torch.empty(0))
        t.old = t.log_probs(self.model).detach()
        return t

    def test_action_only_gradient(self):
        t = self.turn(2)
        t.log_probs(self.model).sum().backward()
        self.assertEqual(self.model.table.grad[0].abs().sum().item(), 0)
        self.assertGreater(self.model.table.grad[1, 2].item(), 0)

    def test_tool_syntax(self):
        for call in [
            '{"name":"search_products","arguments":{"query":"tea"}}',
            "<function=search_products><parameter=query>tea</parameter></function>",
        ]:
            value = assistant("<tool_call>" + call + "</tool_call>", 1)
            self.assertEqual(value["tool_calls"][0]["function"]["arguments"], {"query": "tea"})
        self.assertNotIn("tool_calls", assistant("broken", 2))

    def test_skip(self):
        self.assertEqual(update(self.model, None, {}, {1: None}), 0)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires transformers")
    def test_local_generation(self):
        tokenizer = SimpleNamespace(
            apply_chat_template=lambda *a, **kw: torch.tensor([[0, 1]]),
            pad_token_id=0,
            decode=lambda *a, **kw: "stop",
        )
        client = LocalPolicy(self.model, tokenizer, 12, 4)
        self.assertEqual(client.complete([], [])["content"], "stop")
        self.assertEqual(client.generated_tokens, 1)
        self.assertFalse(client.turns[0].old.requires_grad)

    @unittest.skipUnless(SHOP, "requires shopping_grpo on PYTHONPATH")
    def test_upstream_rollout_integration(self):
        StubEnvironment.released = 0

        def make():
            token = 2 if StubEnvironment.released % 2 == 0 else 3
            return SimpleNamespace(
                turns=[self.turn(token)],
                generated_tokens=1,
                complete=lambda *_: assistant(
                    '<tool_call>{"name":"search_products","arguments":{"query":"tea"}}</tool_call>',
                    1,
                ),
            )

        scheduler = Scheduler([1, 2])
        opt = torch.optim.SGD(self.model.parameters(), lr=0.1)
        row = run_round(scheduler, 2, make, "stub", 2, opt, self.model, env_factory=StubEnvironment)
        self.assertEqual(row["informative"], 2)
        self.assertEqual(StubEnvironment.released, 8)
        self.assertGreater(self.model.table[1, 2].item(), 0)
        self.assertLess(self.model.table[1, 3].item(), 0)
