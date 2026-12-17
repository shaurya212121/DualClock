"""Independent single-request greedy oracle for exactness verification."""

from __future__ import annotations

from typing import Dict, List

import torch

from engine.kv_cache import KVCacheManager
from engine.model import ModelRunner


def run_oracle_single_request(
    runner: ModelRunner,
    prompt_ids: List[int],
    output_tokens: int,
    chunk_size: int = 128,
) -> List[int]:
    """Run one request completely alone using greedy argmax and return generated token IDs."""
    cache = KVCacheManager.new_cache()
    last_tok = None
    for start in range(0, len(prompt_ids), chunk_size):
        chunk = prompt_ids[start : start + chunk_size]
        inp = torch.tensor([chunk], dtype=torch.long, device=runner.device)
        pos = torch.arange(start, start + len(chunk), dtype=torch.long, device=runner.device).unsqueeze(0)
        logits, cache = runner.forward_target(inp, past_key_values=cache, position_ids=pos)
        last_tok = int(torch.argmax(logits[0, -1, :]).item())

    generated: List[int] = []
    if output_tokens <= 0 or last_tok is None:
        return generated

    generated.append(last_tok)
    cur_pos = len(prompt_ids)
    while len(generated) < output_tokens:
        inp = torch.tensor([[last_tok]], dtype=torch.long, device=runner.device)
        pos = torch.tensor([[cur_pos]], dtype=torch.long, device=runner.device)
        logits, cache = runner.forward_target(inp, past_key_values=cache, position_ids=pos)
        last_tok = int(torch.argmax(logits[0, -1, :]).item())
        generated.append(last_tok)
        cur_pos += 1
    return generated


def verify_exact_outputs(
    runner: ModelRunner,
    requests: List[dict],
    outputs: Dict[str, List[int]],
) -> Dict[str, object]:
    """Compare every request's emitted sequence against the independent oracle."""
    mismatches = []
    for req in requests:
        rid = req["request_id"]
        expected = run_oracle_single_request(runner, req["prompt_ids"], req["output_tokens"])
        actual = outputs.get(rid, [])
        if actual != expected:
            mismatches.append({"request_id": rid, "expected_len": len(expected), "actual_len": len(actual)})
    return {
        "total": len(requests),
        "exact_matches": len(requests) - len(mismatches),
        "exact_fraction": (len(requests) - len(mismatches)) / max(1, len(requests)),
        "mismatches": mismatches,
    }
