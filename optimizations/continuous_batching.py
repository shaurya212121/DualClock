"""Continuous decode batching across multiple active requests."""

from __future__ import annotations

from typing import Any, List, Tuple

import torch

from engine.kv_cache import KVCacheManager
from engine.model import ModelRunner


class BatchedDecoder:
    """Batches N active decode requests into a single GPU forward pass.

    Left-pads per-request KV caches to max_past_len so all requests share one
    [B, num_heads, max_past_len, head_dim] tensor, with an explicit attention_mask
    and position_ids so greedy logits match single-request execution identically.
    """

    @staticmethod
    def step_batch(
        runner: ModelRunner,
        items: List[Tuple[int, Any, int]],
        device: str,
    ) -> List[Tuple[int, Any]]:
        """Execute one decode step for a list of (last_token, past_key_values, cur_pos).

        Returns a list of (next_token, updated_individual_cache) in the same order.
        """
        if not items:
            return []

        if len(items) == 1:
            tok, cache, pos = items[0]
            inp = torch.tensor([[tok]], dtype=torch.long, device=device)
            pos_t = torch.tensor([[pos]], dtype=torch.long, device=device)
            logits, updated = runner.forward_target(inp, past_key_values=cache, position_ids=pos_t)
            nxt = int(torch.argmax(logits[0, -1, :]).item())
            return [(nxt, updated)]

        bsz = len(items)
        legacy_caches = [KVCacheManager.to_legacy_tuples(c) for (_, c, _) in items]
        seq_lens = [lc[0][0].shape[-2] if lc else 0 for lc in legacy_caches]
        max_len = max(seq_lens)
        num_layers = len(legacy_caches[0])

        # Build left-padded KV cache & attention_mask
        padded_layers = []
        for layer_idx in range(num_layers):
            k_list = []
            v_list = []
            for b in range(bsz):
                k, v = legacy_caches[b][layer_idx]
                pad = max_len - seq_lens[b]
                if pad > 0:
                    pad_shape = (k.shape[0], k.shape[1], pad, k.shape[3])
                    k_pad = torch.zeros(pad_shape, dtype=k.dtype, device=device)
                    v_pad = torch.zeros(pad_shape, dtype=v.dtype, device=device)
                    k = torch.cat([k_pad, k], dim=2)
                    v = torch.cat([v_pad, v], dim=2)
                k_list.append(k)
                v_list.append(v)
            padded_layers.append((torch.cat(k_list, dim=0), torch.cat(v_list, dim=0)))

        batched_cache = KVCacheManager.from_legacy_tuples(padded_layers)

        # attention_mask: 0 for left-padded positions, 1 for real past + current token
        attn_mask = torch.zeros((bsz, max_len + 1), dtype=torch.long, device=device)
        for b, slen in enumerate(seq_lens):
            attn_mask[b, max_len - slen :] = 1

        input_ids = torch.tensor([[tok] for (tok, _, _) in items], dtype=torch.long, device=device)
        position_ids = torch.tensor([[pos] for (_, _, pos) in items], dtype=torch.long, device=device)

        logits, updated_batched = runner.forward_target(
            input_ids=input_ids,
            past_key_values=batched_cache,
            attention_mask=attn_mask,
            position_ids=position_ids,
        )

        updated_legacy = KVCacheManager.to_legacy_tuples(updated_batched)
        next_tokens = torch.argmax(logits[:, -1, :], dim=-1).tolist()

        results: List[Tuple[int, Any]] = []
        for b in range(bsz):
            slen = seq_lens[b]
            start_col = max_len - slen
            # Slice out [1, num_heads, slen + 1, head_dim] removing left-padding
            req_tuples = []
            for layer_idx in range(num_layers):
                k_b = updated_legacy[layer_idx][0][b : b + 1, :, start_col:, :]
                v_b = updated_legacy[layer_idx][1][b : b + 1, :, start_col:, :]
                req_tuples.append((k_b, v_b))
            results.append((int(next_tokens[b]), KVCacheManager.from_legacy_tuples(req_tuples)))

        return results
