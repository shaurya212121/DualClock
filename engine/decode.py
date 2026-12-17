"""Single-request decode execution helper."""

from __future__ import annotations

from typing import Any, Tuple

import torch

from engine.model import ModelRunner


def run_single_decode(
    runner: ModelRunner,
    last_token: int,
    past_key_values: Any,
    cur_pos: int,
    device: str,
) -> Tuple[int, Any]:
    """Advance a single decoding request by 1 token and return (next_token, updated_cache)."""
    inp = torch.tensor([[last_token]], dtype=torch.long, device=device)
    pos = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
    logits, updated_cache = runner.forward_target(inp, past_key_values=past_key_values, position_ids=pos)
    next_token = int(torch.argmax(logits[0, -1, :]).item())
    return next_token, updated_cache
