"""Prefill execution helpers."""

from __future__ import annotations

from typing import Any, List, Tuple

import torch

from engine.kv_cache import KVCacheManager
from engine.model import ModelRunner


def run_prefill_chunk(
    runner: ModelRunner,
    token_ids: List[int],
    past_key_values: Any,
    start_pos: int,
    device: str,
) -> Tuple[int, Any]:
    """Run one prefill chunk for a single request and return (last_greedy_token, updated_cache)."""
    if past_key_values is None:
        past_key_values = KVCacheManager.new_cache()
    inp = torch.tensor([token_ids], dtype=torch.long, device=device)
    pos = torch.arange(start_pos, start_pos + len(token_ids), dtype=torch.long, device=device).unsqueeze(0)
    logits, updated_cache = runner.forward_target(inp, past_key_values=past_key_values, position_ids=pos)
    next_token = int(torch.argmax(logits[0, -1, :]).item())
    return next_token, updated_cache
