"""Adaptive speculative decoding with KV cache rollback for 100% exact greedy output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Tuple

import torch

from engine.kv_cache import KVCacheManager
from engine.model import ModelRunner


@dataclass
class SpeculativeStats:
    proposed: int = 0
    accepted: int = 0
    rollbacks: int = 0

    @property
    def acceptance_rate(self) -> float:
        return (self.accepted / self.proposed) if self.proposed > 0 else 0.0


class AdaptiveSpeculativeDecoder:
    """Drafts k tokens using draft model and verifies them in 1 target forward pass.

    Guarantees exact greedy parity with the target model by committing only the
    longest matching greedy prefix + 1 bonus/corrected target token and rolling
    back both target and draft KV caches on mismatch.
    """

    def __init__(self, initial_k: int = 4, min_k: int = 1, max_k: int = 6) -> None:
        self.k = initial_k
        self.min_k = min_k
        self.max_k = max_k
        self.stats = SpeculativeStats()

    def should_speculate(self, active_decodes: int, remaining_tokens: int) -> bool:
        """Speculative decoding is most beneficial at low concurrency (batch size <= 2)."""
        return active_decodes <= 2 and remaining_tokens >= 2

    def step_speculative(
        self,
        runner: ModelRunner,
        last_token: int,
        target_cache: Any,
        draft_cache: Any,
        cur_pos: int,
        max_new_tokens: int,
        device: str,
    ) -> Tuple[List[int], Any, Any]:
        """Run one speculative draft+verify cycle.

        Returns (committed_tokens, updated_target_cache, updated_draft_cache).
        """
        draft_steps = min(self.k, max_new_tokens - 1)
        if draft_steps <= 0 or runner.draft is None:
            inp = torch.tensor([[last_token]], dtype=torch.long, device=device)
            pos = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
            logits, updated_t = runner.forward_target(inp, past_key_values=target_cache, position_ids=pos)
            nxt = int(torch.argmax(logits[0, -1, :]).item())
            return [nxt], updated_t, draft_cache

        base_target_len = KVCacheManager.get_seq_len(target_cache)
        base_draft_len = KVCacheManager.get_seq_len(draft_cache)

        # 1. Draft `draft_steps` tokens autoregressively
        draft_tokens: List[int] = []
        d_tok = last_token
        d_cache = draft_cache
        for step_idx in range(draft_steps):
            inp = torch.tensor([[d_tok]], dtype=torch.long, device=device)
            pos = torch.tensor([[cur_pos + step_idx]], dtype=torch.long, device=device)
            d_logits, d_cache = runner.forward_draft(inp, past_key_values=d_cache, position_ids=pos)
            d_tok = int(torch.argmax(d_logits[0, -1, :]).item())
            draft_tokens.append(d_tok)

        # 2. Verify [last_token] + draft_tokens in a single target forward pass
        verify_seq = [last_token] + draft_tokens
        v_inp = torch.tensor([verify_seq], dtype=torch.long, device=device)
        v_pos = torch.arange(cur_pos, cur_pos + len(verify_seq), dtype=torch.long, device=device).unsqueeze(0)
        t_logits, t_cache = runner.forward_target(v_inp, past_key_values=target_cache, position_ids=v_pos)

        # Target greedy predictions for each position
        t_preds = torch.argmax(t_logits[0], dim=-1).tolist()

        committed: List[int] = []
        accepted_count = 0
        for i, d_token in enumerate(draft_tokens):
            self.stats.proposed += 1
            if t_preds[i] == d_token:
                committed.append(d_token)
                accepted_count += 1
                self.stats.accepted += 1
            else:
                # Emit the exact target correction token and stop
                committed.append(int(t_preds[i]))
                self.stats.rollbacks += 1
                break
        else:
            # All draft tokens matched! Emit the bonus target token from the final position
            if len(committed) < max_new_tokens:
                committed.append(int(t_preds[-1]))

        # 3. Roll back KV caches to exact committed length
        # Note: target_cache processed `last_token` + `draft_tokens`, and we keep KV up to:
        # base_target_len + len(committed) (wait: committed[0..len-2] are already in KV, last committed token becomes next step's input)
        keep_target_len = base_target_len + len(committed)
        t_cache = KVCacheManager.rollback(t_cache, keep_target_len)
        d_cache = KVCacheManager.rollback(d_cache, base_draft_len + accepted_count)

        # 4. Adapt k based on acceptance rate
        if accepted_count == draft_steps and self.k < self.max_k:
            self.k += 1
        elif accepted_count == 0 and self.k > self.min_k:
            self.k -= 1

        return committed, t_cache, d_cache
