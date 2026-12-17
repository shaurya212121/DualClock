"""Reference baseline FIFO scheduler matching evaluation.md specification."""

from __future__ import annotations

from typing import List, Tuple


class BaselineFIFOScheduler:
    """Admits requests FIFO up to max_active; decodes in admission order, then 128-token prefill."""

    def __init__(self, max_active: int = 8, prefill_chunk_size: int = 128) -> None:
        self.max_active = max_active
        self.prefill_chunk_size = prefill_chunk_size

    def select_actions(
        self,
        decode_ids: List[str],
        prefill_ids: List[str],
    ) -> Tuple[List[str], str | None, int]:
        """Return (decode_order, prefill_request_id_or_None, chunk_size)."""
        target_prefill = prefill_ids[0] if prefill_ids else None
        return list(decode_ids), target_prefill, self.prefill_chunk_size
