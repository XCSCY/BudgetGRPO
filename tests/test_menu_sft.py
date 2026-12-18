import importlib.util
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch

    from budgetgrpo.menu import MenuPolicy
    from budgetgrpo.menu_sft import Example, dataset, decisions, score, train_epoch


def action(name, **kwargs):
    fn = {"name": name, "arguments": json.dumps(kwargs)}
    return {"role": "assistant", "tool_calls": [{"function": fn}]}


@unittest.skipUnless(TORCH, "requires torch")
class MenuSftTests(unittest.TestCase):
    def setUp(self):
        self.user = {"role": "user", "content": "tea"}
        self.page = {
            "role": "tool",
            "content": (
                "page_type: search_results\n1|100|2|a|b|c|d\n2|200|3|x|y|z|w\n"
                '可点击的按钮: ["100","200"]'
            ),
        }
        self.detail = {
            "role": "tool",
            "content": (
                'page_type: product_detail\navailable_options: {"size":["S","XL"]}\n'
                'selected_options: {}\n可点击的按钮: ["S","XL"]'
            ),
        }

    def test_uses_only_matched_actions_on_final_product(self):
        messages = [
            self.user,
            self.page,
            action("open_product", asin="100"),
            self.detail,
            action("select_option", value="S"),
            self.page,
            action("open_product", asin="200"),
            self.detail,
            action("select_option", value="XL"),
            self.detail,
            action("buy_now"),
        ]
        labels = [(choices[i].name, i) for _, _, choices, i in decisions(messages)]
        self.assertEqual(labels, [("open_product", 1), ("select_option", 1)])
        self.assertEqual(list(decisions(messages[:-1])), [])
        messages[6] = action("open_product", asin="300")
        messages[8] = action("select_option", value="unlisted")
        self.assertEqual(list(decisions(messages)), [])

    def test_training_and_serving_use_same_prompt_and_candidates(self):
        tokenizer = SimpleNamespace(
            encode=lambda c, **kw: [ord(c)],
            apply_chat_template=lambda m, **kw: torch.tensor([list(map(ord, m[0]["content"]))]),
        )
        messages = [
            self.user,
            self.page,
            action("open_product", asin="200"),
            self.detail,
            action("buy_now"),
        ]
        examples, stats = dataset([{"messages": messages}], tokenizer)
        self.assertEqual(stats["decisions"], 1)
        model = SimpleNamespace(
            device="cpu", candidate_logits=lambda p, c: torch.tensor([0.0, 1.0, 0.0])
        )
        policy = MenuPolicy(model, tokenizer, 2048, 8, greedy=True)
        policy.complete(messages[:2], [])
        turn = policy.turns[0]
        self.assertEqual(turn.index, examples[0].target)
        torch.testing.assert_close(turn.prompt, examples[0].prompt)
        torch.testing.assert_close(turn.candidates, examples[0].candidates)

    def test_search_control_only_routes_the_initial_query(self):
        tokenizer = SimpleNamespace(
            encode=lambda c, **kw: [ord(c)],
            apply_chat_template=lambda *args, **kw: torch.tensor([[1]]),
        )
        original = SimpleNamespace(
            device="cpu", candidate_logits=lambda p, c: torch.tensor([1.0, 0.0])
        )
        tuned = SimpleNamespace(
            device="cpu", candidate_logits=lambda p, c: torch.tensor([0.0, 1.0, 0.0])
        )
        policy = MenuPolicy(tuned, tokenizer, 2048, 8, greedy=True, search_model=original)
        request = {"role": "user", "content": "tea, green"}
        first = policy.complete([request], [])
        second = policy.complete([request, first, self.page], [])
        self.assertEqual(first["tool_calls"][0]["function"]["arguments"], {"query": "tea"})
        self.assertEqual(second["tool_calls"][0]["function"]["arguments"], {"asin": "200"})

    def test_frozen_search_never_consumes_sample_or_enters_replay(self):
        tokenizer = SimpleNamespace(
            encode=lambda c, **kw: [ord(c)],
            apply_chat_template=lambda *args, **kw: torch.tensor([[1]]),
        )
        search = torch.nn.Parameter(torch.tensor([0.0, 1.0]))
        downstream = torch.nn.Parameter(torch.tensor([0.0, 1.0, 0.0]))
        original = SimpleNamespace(device="cpu", candidate_logits=lambda p, c: search)
        tuned = SimpleNamespace(device="cpu", candidate_logits=lambda p, c: downstream)
        policy = MenuPolicy(tuned, tokenizer, 2048, 8, search_model=original)
        request = {"role": "user", "content": "tea, green"}
        with patch.object(torch, "multinomial", return_value=torch.tensor([1])) as sample:
            first = policy.complete([request], [])
            self.assertEqual(policy.query, "tea, green")
            self.assertEqual(policy.turns, [])
            sample.assert_not_called()
            policy.complete([request, first, self.page], [])
            sample.assert_called_once()
        self.assertEqual(policy.generated_tokens, 2)
        self.assertEqual(len(policy.turns), 1)
        turn = policy.turns[0]
        replay = turn.log_probs(tuned)
        torch.testing.assert_close(replay, turn.old)
        replay.backward()
        self.assertIsNone(search.grad)
        self.assertGreater(downstream.grad.abs().sum().item(), 0)

    def test_short_final_batch_and_held_out_scoring(self):
        logits = torch.nn.Parameter(torch.tensor([0.01, 0.0]))
        model = SimpleNamespace(candidate_logits=lambda p, c: logits)
        example = Example(torch.tensor([[1]]), torch.tensor([1, 2]), 1, "open_product")
        optimizer = torch.optim.SGD([logits], lr=0.1)
        examples = [example] * 5
        before = score(model, examples)
        self.assertIsNone(logits.grad)
        result = train_epoch(model, examples, optimizer, [logits], 4)
        after = score(model, examples)
        self.assertEqual(result["steps"], 2)
        self.assertEqual(after["correct"], 5)
        self.assertEqual(after["first_choice_correct"], 0)
        self.assertLess(after["mean_loss"], before["mean_loss"])
