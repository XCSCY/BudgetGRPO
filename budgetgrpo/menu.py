"""Optional short-context policy over visible shopping actions."""

import json
import re
from dataclasses import dataclass
from string import ascii_uppercase

import torch


@dataclass(frozen=True)
class Choice:
    label: str
    name: str
    arguments: dict

    def message(self, index):
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "id": f"action_{index}",
                    "function": {"name": self.name, "arguments": self.arguments},
                }
            ],
        }


def menu(request, page, remaining):
    """Only the user request and current public observation enter the policy."""
    stop = Choice(
        "没有合适商品，放弃购买", "finish_without_purchase", {"reason": "no_suitable_product"}
    )
    if page is None:
        query = request.removeprefix("Instruction:").strip()
        short = re.split("[，。！？,;；]", query, maxsplit=1)[0].strip()
        queries = dict.fromkeys([short, query])
        # The simulator parses one action per line. Keep labels and choice order
        # unchanged for the frozen search model, flatten only the wire argument.
        return "", [
            Choice(f"搜索 {q}", "search_products", {"query": " ".join(q.splitlines())})
            for q in queries
            if q
        ]

    fields = dict(line.split(": ", 1) for line in page.splitlines() if ": " in line)
    buttons = set(json.loads(fields["可点击的按钮"]))
    choices = []
    if fields["page_type"] == "search_results":
        for line in page.splitlines():
            parts = line.split("|", 6)
            if len(parts) == 7 and parts[0].isdigit() and parts[1] in buttons:
                _, asin, price, brand, _, attrs, title = parts
                choices.append(
                    Choice(
                        f"打开 {title[:55]} {brand[:20]} {price} {attrs[:36]}",
                        "open_product",
                        {"asin": asin},
                    )
                )
            if len(choices) == 6:
                break
        return "", [*choices, stop] if remaining > 1 else [stop]
    if fields["page_type"] != "product_detail":
        raise ValueError("Unexpected shopping page")
    selected = json.loads(fields["selected_options"])
    context = " ".join(
        fields.get(key, "")
        for key in ("title", "brand", "price", "key_attributes", "selected_options")
    )
    options = json.loads(fields["available_options"])
    pending = next((axis for axis in options if axis not in selected), None)
    if pending is not None and remaining > 1:
        for value in options[pending]:
            if value in buttons:
                choices.append(Choice(f"选择{pending} {value}", "select_option", {"value": value}))
            if len(choices) == 25:
                break
    elif pending is None and "buy now" in buttons:
        choices.append(Choice("购买所选商品", "buy_now", {}))
    return context, [*choices, stop]


def encode_menu(tokenizer, request, context, choices, limit):
    letters = ascii_uppercase[: len(choices)]
    codes = [tokenizer.encode(c, add_special_tokens=False) for c in letters]
    if any(len(c) != 1 for c in codes) or len(set(c[0] for c in codes)) != len(choices):
        raise ValueError("Menu labels must be distinct single tokens")
    lines = [f"{c}. {choice.label}" for c, choice in zip(letters, choices, strict=True)]
    text = "\n".join(
        [
            "根据购物需求选择最合适的下一步，核对规格与预算。只回答一个选项字母。",
            request,
            context,
            *lines,
        ]
    )
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=False,
    )
    if ids.shape[-1] + 1 > limit:
        raise ValueError("Menu exceeds context limit")
    return ids, [c[0] for c in codes]


@dataclass
class Decision:
    prompt: torch.Tensor
    candidates: torch.Tensor
    index: int
    old: torch.Tensor
    temperature: float
    exploration: float

    def distribution(self, model):
        # Sample and replay the same restricted distribution, including exploration.
        if self.prompt.device.type == "cpu" and hasattr(model, "candidate_logits"):
            scores = model.candidate_logits(self.prompt, self.candidates).float()
        else:
            output = model(input_ids=self.prompt, use_cache=False, logits_to_keep=1)
            scores = output.logits[0, -1].index_select(0, self.candidates).float()
        probs = (scores / self.temperature).softmax(dim=0)
        return (1 - self.exploration) * probs + self.exploration / probs.numel()

    def log_probs(self, model):
        return self.distribution(model)[self.index].log().reshape(1)


def inverse_cdf(probs, draw):
    if not 0 <= draw < 1:
        raise ValueError("Expected a draw in [0, 1)")
    cumulative = probs.double().cumsum(0)
    if not torch.isfinite(cumulative[-1]) or cumulative[-1] <= 0 or (probs < 0).any():
        raise ValueError("Invalid action probabilities")
    # Excluding the final boundary keeps the index in range despite rounding.
    return int(torch.searchsorted(cumulative[:-1], draw * cumulative[-1], right=True).item())


class MenuPolicy:
    """One-token decisions over search, product, variant and terminal choices."""

    def __init__(
        self,
        model,
        tokenizer,
        context,
        max_steps,
        temperature=1.5,
        exploration=0.15,
        *,
        greedy=False,
        generator=None,
        search_model=None,
        draws=None,
        inspect_first=False,
    ):
        if not 0 <= exploration < 1 or not 0 < temperature < float("inf") or max_steps < 2:
            raise ValueError("Invalid sampling settings")
        self.search_model = search_model
        self.draws = draws
        self.inspect_first = inspect_first
        self.query = None
        self.model, self.tokenizer = model, tokenizer
        self.max_steps, self.context = max_steps, context
        self.temperature, self.exploration = temperature, exploration
        self.greedy, self.generator = greedy, generator
        self.turns = []
        self.actions = []
        self.generated_tokens = 0

    @torch.no_grad()
    def complete(self, messages, tools):
        request = next(m["content"] for m in messages if m["role"] == "user")
        last = messages[-1]
        if last.get("runtime_action_guard"):
            raise ValueError("Menu action rejected by environment guard")
        page = last["content"] if last["role"] == "tool" else None
        context, choices = menu(request, page, self.max_steps - len(self.actions))
        if not choices:
            raise ValueError("Empty shopping menu")
        index = 0
        if len(choices) > 1:
            ids, codes = encode_menu(self.tokenizer, request, context, choices, self.context)
            # Keep the prompt and product scores comparable. Restrict only the
            # final stop action on a nonempty list, never the buy/stop decision.
            if (
                self.inspect_first
                and "open_product" not in self.actions
                and choices[0].name == "open_product"
                and choices[-1].name == "finish_without_purchase"
            ):
                choices, codes = choices[:-1], codes[:-1]
        if len(choices) > 1:
            fixed_search = page is None and self.search_model is not None
            model = self.search_model if fixed_search else self.model
            device = model.device
            turn = Decision(
                ids.to(device),
                torch.tensor(codes, device=device),
                0,
                torch.empty(0),
                self.temperature,
                self.exploration,
            )
            probs = turn.distribution(model)
            if fixed_search or self.greedy:
                index = int(probs.argmax().item())
            elif self.draws is not None:
                index = inverse_cdf(probs, self.draws[len(self.turns)])
            else:
                index = int(torch.multinomial(probs, 1, generator=self.generator).item())
            # Count the search decision as inference work, but never replay it
            # against the downstream model, which did not choose that action.
            if not fixed_search:
                turn.index = index
                turn.old = probs[index].log().reshape(1)
                self.turns.append(turn)
            self.generated_tokens += 1
        if page is None:
            self.query = choices[index].arguments["query"]
        # Forced actions have probability one and carry no policy gradient.
        self.actions.append(choices[index].name)
        return choices[index].message(len(self.actions))
