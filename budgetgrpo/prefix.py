"""Replay only the last Qwen3.5 block for identical menu prompts."""

from collections import OrderedDict
from types import SimpleNamespace

import torch


class FrozenPrefix(torch.nn.Module):
    """A single-run cache for exact, unpadded, batch-one text inputs."""

    def __init__(self, model, capacity=384):
        super().__init__()
        self.model = model
        base = model.get_base_model()
        if type(base).__name__ != "Qwen3_5ForCausalLM" or model.training:
            raise ValueError("Expected an eval-mode Qwen3.5 text model")
        block = base.model.layers[-1]
        if block.block_type != "full_attention":
            raise ValueError("The final block must use full attention")
        allowed = {id(p) for p in block.parameters() if p.requires_grad}
        if not allowed:
            raise ValueError("Last block has no active adapter")
        for p in model.parameters():
            if id(p) not in allowed:
                p.requires_grad_(False)
        self.capacity = capacity
        self.cache = OrderedDict()
        self.hits = self.misses = 0

    @property
    def device(self):
        return self.model.device

    def candidate_logits(self, input_ids, candidates):
        # A CPU menu decision needs only the rows of the output projection it can select.
        states = self(input_ids, hidden_only=True)
        head = self.model.get_base_model().lm_head
        if head.bias is not None:
            raise ValueError("Expected a bias-free Qwen output head")
        return torch.nn.functional.linear(states[0, -1], head.weight.index_select(0, candidates))

    def verify_candidates(self, ids):
        candidates = torch.arange(8, device=ids.device)
        full = self(ids).logits[0, -1].index_select(0, candidates)
        selected = self.candidate_logits(ids, candidates)
        torch.testing.assert_close(full, selected)
        return (full - selected).abs().max().item()

    def forward(self, input_ids, use_cache=False, logits_to_keep=1, hidden_only=False):
        if self.model.training or use_cache or logits_to_keep != 1 or input_ids.shape[0] != 1:
            raise ValueError("Only eval-mode, one-decision prompts are supported")
        key = tuple(input_ids[0].tolist())
        base = self.model.get_base_model()
        block = base.model.layers[-1]
        if key not in self.cache:
            # Capture the exact frozen activations and RoPE inputs, never policy scores.
            self.misses += 1

            def remember(module, args, kwargs):
                if args[0].requires_grad or kwargs.get("past_key_values") is not None:
                    raise RuntimeError("A mutable decoder prefix cannot be reused")
                self.cache[key] = (args, kwargs)

            handle = block.register_forward_pre_hook(remember, with_kwargs=True)
            try:
                if hidden_only:
                    result = base.model(input_ids=input_ids, use_cache=False).last_hidden_state[
                        :, -1:
                    ]
                else:
                    result = self.model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
            finally:
                handle.remove()
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
            return result
        self.hits += 1
        self.cache.move_to_end(key)
        args, kwargs = self.cache[key]
        states = block(*args, **kwargs)
        normalized = base.model.norm(states)[:, -1:]
        return normalized if hidden_only else SimpleNamespace(logits=base.lm_head(normalized))


def verify_replay(policy, ids):
    """Compare cached and full forwards and every trainable gradient before use."""
    params = [p for p in policy.parameters() if p.requires_grad]
    full = policy(ids).logits
    cached = policy(ids).logits
    torch.testing.assert_close(full, cached, atol=0, rtol=0)

    def gradients(logits):
        return torch.autograd.grad(logits[0, 0, :32].float().sum(), params)

    left, right = gradients(full), gradients(cached)
    for a, b in zip(left, right, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    return {
        "gradient_tensors": len(params),
        "max_grad_diff": max((a - b).abs().max().item() for a, b in zip(left, right, strict=True)),
        "max_logit_diff": (full - cached).abs().max().item(),
    }
