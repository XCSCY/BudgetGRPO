import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch

    from budgetgrpo.menu import MenuPolicy, inverse_cdf, menu


@unittest.skipUnless(TORCH, "requires torch")
class MenuTests(unittest.TestCase):
    def test_multiline_search_keeps_labels_but_sends_one_line(self):
        request = "Instruction: cake mould，blue\r\nsilicone\nsmall"
        _, choices = menu(request, None, 8)
        self.assertEqual(
            [c.arguments["query"] for c in choices],
            ["cake mould", "cake mould，blue silicone small"],
        )
        self.assertEqual(choices[1].label, "搜索 cake mould，blue\r\nsilicone\nsmall")
        self.assertEqual(menu("plain  query", None, 8)[1][0].arguments["query"], "plain  query")

    def test_cdf_boundaries_and_zero_mass(self):
        probs = torch.tensor([0.0, 0.25, 0.0, 0.75])
        for draw, expected in ((0.0, 1), (0.249, 1), (0.25, 3), (0.99999, 3)):
            self.assertEqual(inverse_cdf(probs, draw), expected)
        for draw in (-1.0, 1.0, float("nan")):
            with self.assertRaises(ValueError):
                inverse_cdf(probs, draw)
        with self.assertRaises(ValueError):
            inverse_cdf(torch.zeros(2), 0.5)

    def test_visible_items_only(self):
        page = (
            "page_type: search_results\n1|12345678|2|a|b|c|d\n2|23456789|3|x|y|z|w\n"
            '可点击的按钮: ["12345678"]'
        )
        _, choices = menu("test", page, 3)
        self.assertEqual([c.name for c in choices], ["open_product", "finish_without_purchase"])
        self.assertEqual(choices[0].arguments, {"asin": "12345678"})
        self.assertEqual(menu("test", page, 1)[1][0].name, "finish_without_purchase")

    def test_inspection_masks_only_stop_and_preserves_forced_exit(self):
        class StopModel:
            device = "cpu"

            def candidate_logits(self, prompt, codes):
                return torch.tensor([0.0, 1.0, 12.0])[codes]

        tokenizer = SimpleNamespace(
            encode=lambda letter, **kw: [ord(letter) - ord("A")],
            apply_chat_template=lambda *args, **kw: torch.tensor([[0]]),
        )
        policy = MenuPolicy(StopModel(), tokenizer, 32, 8, greedy=True, inspect_first=True)
        request = {"role": "user", "content": "tea"}
        results = (
            "page_type: search_results\n1|12345678|2|a|b|c|d\n2|23456789|3|x|y|z|w\n"
            '可点击的按钮: ["12345678","23456789"]'
        )
        detail = (
            "page_type: product_detail\navailable_options: {}\nselected_options: {}\n"
            '可点击的按钮: ["buy now"]'
        )
        for page in (results, detail):
            policy.complete([request, {"role": "tool", "content": page}], [])
        self.assertEqual(policy.actions, ["open_product", "finish_without_purchase"])
        self.assertEqual(policy.turns[0].candidates.tolist(), [0, 1])
        policy.actions = []
        for buttons, expected in [
            ('["12345678"]', "open_product"),
            ("[]", "finish_without_purchase"),
        ]:
            page = results.replace('["12345678","23456789"]', buttons)
            policy.complete([request, {"role": "tool", "content": page}], [])
            self.assertEqual(policy.actions.pop(), expected)
        self.assertEqual(len(policy.turns), 2)

    def test_require_visible_variant_before_buying(self):
        page = (
            'page_type: product_detail\navailable_options: {"size":["S","XL"]}\n'
            'selected_options: {}\n可点击的按钮: ["S","buy now"]'
        )
        _, choices = menu("test", page, 3)
        self.assertEqual([c.name for c in choices], ["select_option", "finish_without_purchase"])
        self.assertEqual(choices[0].arguments, {"value": "S"})
        page = page.replace("{}", '{"size":"S"}')
        self.assertEqual(menu("test", page, 1)[1][0].name, "buy_now")

    def test_replay_is_same_masked_distribution(self):
        class Fake(torch.nn.Module):
            device = "cpu"

            def __init__(self):
                super().__init__()
                self.scores = torch.nn.Parameter(torch.tensor([100.0, 2.0, 0.0]))

            def forward(self, input_ids, use_cache, logits_to_keep):
                return SimpleNamespace(logits=self.scores.reshape(1, 1, 3))

        model = Fake()
        tokenizer = SimpleNamespace(
            encode=lambda c, **kw: [1 if c == "A" else 2],
            apply_chat_template=lambda *args, **kw: torch.tensor([[0]]),
        )
        policy = MenuPolicy(model, tokenizer, 32, 6, temperature=2.0, exploration=0.2)
        policy.complete([{"role": "user", "content": "tea，green"}], [])
        turn = policy.turns[0]
        expected = torch.tensor([1.0, 0.0]).softmax(0) * 0.8 + 0.1
        torch.testing.assert_close(turn.old.exp()[0], expected[turn.index])
        torch.testing.assert_close(turn.old, turn.log_probs(model))
        turn.log_probs(model).sum().backward()
        self.assertEqual(model.scores.grad[0].item(), 0)
        self.assertGreater(model.scores.grad[1].abs().item(), 0)
        self.assertFalse(turn.old.requires_grad)

        sampled = MenuPolicy(model, tokenizer, 32, 6, draws=[0.99])
        with patch.object(torch, "multinomial", side_effect=AssertionError("sampled")):
            sampled.complete([{"role": "user", "content": "tea，green"}], [])
        self.assertEqual(sampled.turns[0].index, 1)
        torch.testing.assert_close(sampled.turns[0].old, sampled.turns[0].log_probs(model))

        greedy = MenuPolicy(model, tokenizer, 32, 6, greedy=True)
        with patch.object(torch, "multinomial", side_effect=AssertionError("sampled")):
            greedy.complete([{"role": "user", "content": "tea，green"}], [])
        self.assertEqual(greedy.turns[0].index, 0)
