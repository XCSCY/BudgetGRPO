import importlib.util
import unittest

HAS_TRAIN = all(importlib.util.find_spec(pkg) for pkg in ("torch", "transformers", "peft"))


@unittest.skipUnless(HAS_TRAIN, "install the train extra for the Qwen cache test")
class ReplayTest(unittest.TestCase):
    def test_cache_recomputes_after_update_and_evicts(self):
        import torch
        import transformers
        from peft import LoraConfig, get_peft_model

        from budgetgrpo.prefix import FrozenPrefix, verify_replay

        if not hasattr(transformers, "Qwen3_5ForCausalLM"):
            self.skipTest("Qwen3.5 requires newer Transformers")
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

        config = Qwen3_5TextConfig(
            vocab_size=128,
            hidden_size=256,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=256,
            layer_types=["full_attention", "full_attention"],
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
            },
        )
        torch.manual_seed(9)
        network = get_peft_model(
            transformers.Qwen3_5ForCausalLM(config),
            LoraConfig(task_type="CAUSAL_LM", r=2, target_modules=["q_proj", "v_proj"]),
        )
        network.eval()
        policy = FrozenPrefix(network, capacity=1)
        ids = torch.tensor([[5, 2, 1]])
        self.assertEqual(verify_replay(policy, ids)["gradient_tensors"], 4)
        first = policy(ids).logits
        first.sum().backward()
        with torch.no_grad():
            for param in policy.parameters():
                if param.requires_grad:
                    param.add_(param.grad, alpha=-0.01)
        current = policy(ids).logits
        self.assertFalse(torch.equal(first, current))
        torch.testing.assert_close(
            current, network(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        )
        policy(ids + 1)
        policy(ids)
        self.assertEqual(policy.misses, 3)
        self.assertEqual(len(policy.cache), 1)

        # Exercise both the cold and cached paths using nonconsecutive menu labels.
        ids = ids + 2
        candidates = torch.tensor([27, 1, 92])
        full = network(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1, candidates]
        params = [p for p in network.parameters() if p.requires_grad]
        expected = torch.autograd.grad(full.sum(), params)
        for _ in range(2):
            projected = policy.candidate_logits(ids, candidates)
            torch.testing.assert_close(full, projected)
            gradients = torch.autograd.grad(projected.sum(), params)
            for a, b in zip(gradients, expected, strict=True):
                torch.testing.assert_close(a, b)
