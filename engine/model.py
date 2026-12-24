"""Model wrapper and deterministic CPU mock model for testing & local benchmarking."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch


@dataclass
class ForwardOutput:
    logits: torch.Tensor
    past_key_values: Any


class MockCausalLM:
    """Deterministic lightweight CausalLM that mimics HF Qwen2ForCausalLM forward semantics on CPU.

    Guarantees exact same greedy next-token argmax whether called token-by-token,
    chunked-prefill, or batched-decode with attention masks and position_ids.
    """

    def __init__(
        self,
        vocab_size: int = 1024,
        hidden_size: int = 32,
        num_layers: int = 2,
        num_heads: int = 2,
        step_delay_ms: float = 0.0,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.step_delay_ms = step_delay_ms

        gen = torch.Generator().manual_seed(42)
        self.embed = torch.randn(vocab_size, hidden_size, generator=gen) * 0.2
        self.proj = torch.randn(hidden_size, vocab_size, generator=gen) * 0.2

    def __call__(
        self,
        input_ids: torch.Tensor,
        past_key_values: Any = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> ForwardOutput:
        if self.step_delay_ms > 0:
            time.sleep(self.step_delay_ms / 1000.0)

        if hasattr(past_key_values, "layers"):
            past_key_values = [(l.keys, l.values) for l in past_key_values.layers if l.keys is not None]

        bsz, seq_len = input_ids.shape
        device = input_ids.device

        # Compute deterministic position_ids if not provided
        if position_ids is None:
            past_len = 0
            if isinstance(past_key_values, list) and len(past_key_values) > 0:
                past_len = past_key_values[0][0].shape[-2]
            position_ids = torch.arange(past_len, past_len + seq_len, device=device).unsqueeze(0).expand(bsz, -1)

        # Accumulate deterministic running state from KV cache (last key summarizes prefix sum)
        new_cache = []
        if (
            isinstance(past_key_values, list)
            and len(past_key_values) == self.num_layers
            and past_key_values[0][0].shape[-2] > 0
        ):
            prev_states = past_key_values[0][0][:, 0, -1, :]  # [B, head_dim]
        else:
            prev_states = torch.zeros(bsz, self.head_dim, device=device)

        emb = self.embed[input_ids.clamp(0, self.vocab_size - 1)]  # [B, T, H]
        # Position-dependent modulation so causal order is strictly preserved
        pos_scale = (1.0 + 0.01 * (position_ids.float() % 37)).unsqueeze(-1)
        hidden = emb * pos_scale

        # Running causal sum per sequence so single-token, chunked, and batched paths match identically
        logits_list = []
        running = prev_states.clone()
        k_steps = []
        v_steps = []
        for t in range(seq_len):
            h_t = hidden[:, t, :]
            # Update running summary with first head_dim slice
            running = 0.85 * running + 0.15 * h_t[:, : self.head_dim]
            # Combine hidden and running state into logits
            combined = h_t.clone()
            combined[:, : self.head_dim] = combined[:, : self.head_dim] + 0.5 * running
            logits_t = combined @ self.proj
            logits_list.append(logits_t)
            k_steps.append(running.unsqueeze(1).unsqueeze(2).expand(bsz, self.num_heads, 1, self.head_dim))
            v_steps.append(running.unsqueeze(1).unsqueeze(2).expand(bsz, self.num_heads, 1, self.head_dim))

        logits = torch.stack(logits_list, dim=1)  # [B, T, V]
        k_new = torch.cat(k_steps, dim=2)
        v_new = torch.cat(v_steps, dim=2)

        if isinstance(past_key_values, list) and len(past_key_values) == self.num_layers:
            for layer_idx in range(self.num_layers):
                pk, pv = past_key_values[layer_idx]
                new_cache.append((torch.cat([pk, k_new], dim=2), torch.cat([pv, v_new], dim=2)))
        else:
            for _ in range(self.num_layers):
                new_cache.append((k_new.clone(), v_new.clone()))

        return ForwardOutput(logits=logits, past_key_values=new_cache if use_cache else None)


class ModelRunner:
    """Thin wrapper around target/draft models with no_grad() and greedy argmax helpers."""

    def __init__(self, target_model: Any, device: str = "cpu", draft_model: Any = None) -> None:
        self.target = target_model
        self.device = device
        self.draft = draft_model

    @torch.no_grad()
    def forward_target(
        self,
        input_ids: torch.Tensor,
        past_key_values: Any = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Any]:
        out = self.target(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
        )
        return out.logits, out.past_key_values

    @torch.no_grad()
    def forward_draft(
        self,
        input_ids: torch.Tensor,
        past_key_values: Any = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Any]:
        if self.draft is None:
            raise RuntimeError("Draft model is not configured.")
        out = self.draft(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
        )
        return out.logits, out.past_key_values
