"""ChronoScheduler: Urgency-, age-, and latency-aware dual-clock GPU scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from optimizations.chunked_prefill import AdaptiveChunkedPrefill
from scheduler.latency_predictor import LatencyPredictor


@dataclass
class SchedulerDecision:
    run_decode_batch: bool
    decode_ids: List[str]
    run_prefill: bool
    prefill_id: Optional[str]
    prefill_chunk_size: int
    reason: str


class ChronoScheduler:
    """Balances TTFT urgency (waiting prefills) against ITG urgency (active decode streams)."""

    def __init__(
        self,
        max_active: int = 8,
        itg_budget_ms: float = 45.0,
        predictor: Optional[LatencyPredictor] = None,
        chunk_controller: Optional[AdaptiveChunkedPrefill] = None,
    ) -> None:
        self.max_active = max_active
        self._skipped_prefill = False
        self.itg_budget_ms = itg_budget_ms
        self.predictor = predictor or LatencyPredictor()
        self.chunk_controller = chunk_controller or AdaptiveChunkedPrefill()

    def decide(
        self,
        now_ms: float,
        decode_states: Dict[str, dict],
        prefill_states: Dict[str, dict],
    ) -> SchedulerDecision:
        """Choose decode batch + optional prefill chunk for this engine step."""
        decode_ids = list(decode_states.keys())
        prefill_ids = list(prefill_states.keys())

        if not decode_ids and not prefill_ids:
            return SchedulerDecision(False, [], False, None, 0, "idle")

        # Prioritize prefill request with highest waiting age & shortest remaining prompt (SJF + aging)
        best_prefill_id: Optional[str] = None
        if prefill_ids:
            best_prefill_id = min(
                prefill_ids,
                key=lambda rid: (
                    prefill_states[rid]["remaining_prompt"]
                    - 1.5 * max(0.0, now_ms - prefill_states[rid]["arrival_ms"])
                ),
            )

        # Estimate decode batch cost
        decode_cost_ms = self.predictor.predict_decode_ms(len(decode_ids))

        if best_prefill_id is None:
            return SchedulerDecision(
                run_decode_batch=True,
                decode_ids=decode_ids,
                run_prefill=False,
                prefill_id=None,
                prefill_chunk_size=0,
                reason="decode_only_batch",
            )

        rem_prompt = prefill_states[best_prefill_id]["remaining_prompt"]
        chunk_size = self.chunk_controller.choose_chunk_size(
            remaining_prompt_tokens=rem_prompt,
            active_decodes=len(decode_ids),
            waiting_prefills=len(prefill_ids),
        )

        # Check decode urgency: if any stream is approaching ITG budget, keep prefill chunk small
        max_decode_stall = 0.0
        for st in decode_states.values():
            last_emit = st.get("last_emit_ms")
            if last_emit is not None:
                max_decode_stall = max(max_decode_stall, now_ms - last_emit)

        urgent = max_decode_stall + decode_cost_ms >= self.itg_budget_ms * 0.85
        # Never skip prefill twice in a row, or new requests can starve.
        if decode_ids and urgent and not self._skipped_prefill:
            self._skipped_prefill = True
            # Urgent decode protection: run batched decode first, skip large prefill this step
            return SchedulerDecision(
                run_decode_batch=True,
                decode_ids=decode_ids,
                run_prefill=False,
                prefill_id=None,
                prefill_chunk_size=0,
                reason="decode_urgency_guard",
            )

        self._skipped_prefill = False
        return SchedulerDecision(
            run_decode_batch=bool(decode_ids),
            decode_ids=decode_ids,
            run_prefill=True,
            prefill_id=best_prefill_id,
            prefill_chunk_size=chunk_size,
            reason="batched_decode_plus_adaptive_prefill" if decode_ids else "burst_prefill",
        )
