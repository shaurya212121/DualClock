"""Age- and urgency-aware priority queue for pending and active requests."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, List, Optional


@dataclass(order=True)
class PrioritizedItem:
    priority: float
    seq: int
    request_id: str = field(compare=False)
    payload: Any = field(compare=False)


class RequestPriorityQueue:
    """Min-heap priority queue (lower priority score = higher urgency)."""

    def __init__(self) -> None:
        self._heap: List[PrioritizedItem] = []
        self._seq: int = 0

    def push(self, priority: float, request_id: str, payload: Any) -> None:
        self._seq += 1
        heapq.heappush(self._heap, PrioritizedItem(priority, self._seq, request_id, payload))

    def pop(self) -> Optional[Any]:
        if not self._heap:
            return None
        return heapq.heappop(self._heap).payload

    def __len__(self) -> int:
        return len(self._heap)
