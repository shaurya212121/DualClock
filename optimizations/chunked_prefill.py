"""Adaptive chunked prefill controller."""

from __future__ import annotations


class AdaptiveChunkedPrefill:
    """Computes optimal prefill chunk size based on active decode pressure and prompt backlog."""

    def __init__(
        self,
        min_chunk: int = 32,
        default_chunk: int = 128,
        max_chunk: int = 512,
    ) -> None:
        self.min_chunk = min_chunk
        self.default_chunk = default_chunk
        self.max_chunk = max_chunk

    def choose_chunk_size(
        self,
        remaining_prompt_tokens: int,
        active_decodes: int,
        waiting_prefills: int,
    ) -> int:
        """Shrink prefill chunk when active decode streams risk ITG stalls; expand in pure burst."""
        if active_decodes >= 4:
            target = self.min_chunk
        elif active_decodes >= 1:
            target = 64
        elif waiting_prefills >= 2:
            target = self.default_chunk
        else:
            target = self.max_chunk

        return max(1, min(remaining_prompt_tokens, target))
