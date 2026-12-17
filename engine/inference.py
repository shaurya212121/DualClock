"""Unified inference engine implementing baseline, ablation, and optimized variants."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Literal, Optional

from engine.decode import run_single_decode
from engine.kv_cache import KVCacheManager
from engine.model import ModelRunner
from engine.prefill import run_prefill_chunk
from optimizations.continuous_batching import BatchedDecoder
from optimizations.speculative_decode import AdaptiveSpeculativeDecoder
from scheduler.adaptive import ChronoScheduler
from scheduler.baseline import BaselineFIFOScheduler


@dataclass
class RequestState:
    request_id: str
    arrival_ms: float
    prompt_ids: List[int]
    output_tokens: int
    prompt_cursor: int = 0
    generated: List[int] = field(default_factory=list)
    last_token: Optional[int] = None
    target_cache: Any = None
    draft_cache: Any = None
    admitted_ms: Optional[float] = None
    first_token_ms: Optional[float] = None
    last_emit_ms: Optional[float] = None
    max_itg_ms: float = 0.0

    @property
    def is_prefill_done(self) -> bool:
        return self.prompt_cursor >= len(self.prompt_ids)

    @property
    def is_done(self) -> bool:
        return len(self.generated) >= self.output_tokens

    @property
    def remaining_prompt(self) -> int:
        return max(0, len(self.prompt_ids) - self.prompt_cursor)


class ChronoEngine:
    """Implements the official Track 1 Engine.step(arrivals, emit) protocol."""

    def __init__(
        self,
        runner: ModelRunner,
        eos_id: int,
        max_active: int = 8,
        mode: Literal["baseline", "ablation", "optimized"] = "optimized",
        enable_speculative: bool = True,
    ) -> None:
        self.runner = runner
        self.eos_id = eos_id
        self.max_active = max_active
        self.mode = mode

        self.pending: Deque[RequestState] = deque()
        self.active: Dict[str, RequestState] = {}
        self.completed: Dict[str, RequestState] = {}

        self.baseline_scheduler = BaselineFIFOScheduler(max_active=max_active, prefill_chunk_size=128)
        self.chrono_scheduler = ChronoScheduler(max_active=max_active)
        self.speculative = AdaptiveSpeculativeDecoder() if (enable_speculative and runner.draft is not None) else None

        self.step_count: int = 0
        self.timeline: List[Dict[str, Any]] = []
        self._t0_perf: float = time.perf_counter()

    def _now_ms(self) -> float:
        return (time.perf_counter() - self._t0_perf) * 1000.0

    def has_work(self) -> bool:
        return bool(self.pending or self.active)

    def _admit_requests(self, now_ms: float) -> None:
        while self.pending and len(self.active) < self.max_active:
            req = self.pending.popleft()
            req.admitted_ms = now_ms
            req.target_cache = KVCacheManager.new_cache()
            if self.speculative is not None:
                req.draft_cache = KVCacheManager.new_cache()
            self.active[req.request_id] = req

    def _record_token(self, req: RequestState, tok: int, emit: Callable[[str, int], None]) -> None:
        if req.is_done:
            return
        now = self._now_ms()
        if req.first_token_ms is None:
            req.first_token_ms = now
        elif req.last_emit_ms is not None:
            gap = now - req.last_emit_ms
            if gap > req.max_itg_ms:
                req.max_itg_ms = gap
        req.last_emit_ms = now
        req.generated.append(tok)
        req.last_token = tok
        emit(req.request_id, tok)

    def _finalize_completed(self) -> None:
        done_ids = [rid for rid, req in self.active.items() if req.is_done]
        for rid in done_ids:
            req = self.active.pop(rid)
            # Release KV cache references promptly
            req.target_cache = None
            req.draft_cache = None
            self.completed[rid] = req

    def step(self, arrivals: List[dict], emit: Callable[[str, int], None]) -> None:
        """Advance engine by one scheduler step, admitting arrivals and emitting tokens."""
        self.step_count += 1
        now_ms = self._now_ms()

        for arr in arrivals:
            self.pending.append(
                RequestState(
                    request_id=arr["request_id"],
                    arrival_ms=float(arr["arrival_ms"]),
                    prompt_ids=list(arr["prompt_ids"]),
                    output_tokens=int(arr["output_tokens"]),
                )
            )

        self._admit_requests(now_ms)
        if not self.active:
            return

        decode_reqs = [r for r in self.active.values() if r.is_prefill_done and not r.is_done]
        prefill_reqs = [r for r in self.active.values() if not r.is_prefill_done and not r.is_done]

        if self.mode == "baseline":
            self._step_baseline(decode_reqs, prefill_reqs, emit, now_ms)
        elif self.mode == "ablation":
            self._step_ablation(decode_reqs, prefill_reqs, emit, now_ms)
        else:
            self._step_optimized(decode_reqs, prefill_reqs, emit, now_ms)

        self._finalize_completed()
        self._admit_requests(self._now_ms())

    def _step_baseline(
        self,
        decode_reqs: List[RequestState],
        prefill_reqs: List[RequestState],
        emit: Callable[[str, int], None],
        now_ms: float,
    ) -> None:
        dec_ids, pref_id, chunk_sz = self.baseline_scheduler.select_actions(
            [r.request_id for r in decode_reqs],
            [r.request_id for r in prefill_reqs],
        )
        for rid in dec_ids:
            req = self.active[rid]
            cur_pos = len(req.prompt_ids) + len(req.generated) - 1
            nxt, req.target_cache = run_single_decode(
                self.runner, int(req.last_token), req.target_cache, cur_pos, self.runner.device
            )
            self._record_token(req, nxt, emit)

        if pref_id is not None:
            req = self.active[pref_id]
            start = req.prompt_cursor
            chunk = req.prompt_ids[start : start + chunk_sz]
            nxt, req.target_cache = run_prefill_chunk(
                self.runner, chunk, req.target_cache, start, self.runner.device
            )
            req.prompt_cursor += len(chunk)
            if req.is_prefill_done and req.output_tokens > 0:
                self._record_token(req, nxt, emit)

        self.timeline.append(
            {
                "step": self.step_count,
                "mode": "baseline",
                "t_ms": round(now_ms, 2),
                "decode_batch": len(dec_ids),
                "prefill_chunk": len(chunk) if pref_id else 0,
                "reason": "fifo_sequential",
            }
        )

    def _step_ablation(
        self,
        decode_reqs: List[RequestState],
        prefill_reqs: List[RequestState],
        emit: Callable[[str, int], None],
        now_ms: float,
    ) -> None:
        """Ablation: Continuous decode batching ON, but fixed 128-token FIFO prefill (no ChronoScheduler)."""
        if decode_reqs:
            items = [
                (int(r.last_token), r.target_cache, len(r.prompt_ids) + len(r.generated) - 1)
                for r in decode_reqs
            ]
            out = BatchedDecoder.step_batch(self.runner, items, self.runner.device)
            for req, (nxt, cache) in zip(decode_reqs, out):
                req.target_cache = cache
                self._record_token(req, nxt, emit)

        chunk_used = 0
        if prefill_reqs:
            req = prefill_reqs[0]
            start = req.prompt_cursor
            chunk = req.prompt_ids[start : start + 128]
            chunk_used = len(chunk)
            nxt, req.target_cache = run_prefill_chunk(
                self.runner, chunk, req.target_cache, start, self.runner.device
            )
            req.prompt_cursor += len(chunk)
            if req.is_prefill_done and req.output_tokens > 0:
                self._record_token(req, nxt, emit)

        self.timeline.append(
            {
                "step": self.step_count,
                "mode": "ablation",
                "t_ms": round(now_ms, 2),
                "decode_batch": len(decode_reqs),
                "prefill_chunk": chunk_used,
                "reason": "batched_decode_fixed_prefill",
            }
        )

    def _step_optimized(
        self,
        decode_reqs: List[RequestState],
        prefill_reqs: List[RequestState],
        emit: Callable[[str, int], None],
        now_ms: float,
    ) -> None:
        """Full ChronoServe: ChronoScheduler + Continuous Batching + Adaptive Chunked Prefill + Speculative."""
        decode_meta = {
            r.request_id: {"last_emit_ms": r.last_emit_ms, "remaining_tokens": r.output_tokens - len(r.generated)}
            for r in decode_reqs
        }
        prefill_meta = {
            r.request_id: {"remaining_prompt": r.remaining_prompt, "arrival_ms": r.arrival_ms}
            for r in prefill_reqs
        }
        decision = self.chrono_scheduler.decide(now_ms, decode_meta, prefill_meta)

        if decision.run_decode_batch and decision.decode_ids:
            t_start = time.perf_counter()
            d_reqs = [self.active[rid] for rid in decision.decode_ids]
            # Use speculative decoding when concurrency is low and draft model is attached
            if (
                self.speculative is not None
                and len(d_reqs) == 1
                and self.speculative.should_speculate(1, d_reqs[0].output_tokens - len(d_reqs[0].generated))
            ):
                req = d_reqs[0]
                cur_pos = len(req.prompt_ids) + len(req.generated) - 1
                rem = req.output_tokens - len(req.generated)
                committed, req.target_cache, req.draft_cache = self.speculative.step_speculative(
                    self.runner,
                    int(req.last_token),
                    req.target_cache,
                    req.draft_cache,
                    cur_pos,
                    rem,
                    self.runner.device,
                )
                for tok in committed:
                    self._record_token(req, tok, emit)
            else:
                items = [
                    (int(r.last_token), r.target_cache, len(r.prompt_ids) + len(r.generated) - 1)
                    for r in d_reqs
                ]
                out = BatchedDecoder.step_batch(self.runner, items, self.runner.device)
                for req, (nxt, cache) in zip(d_reqs, out):
                    req.target_cache = cache
                    self._record_token(req, nxt, emit)
            self.chrono_scheduler.predictor.observe_decode(len(d_reqs), (time.perf_counter() - t_start) * 1000.0)

        chunk_used = 0
        if decision.run_prefill and decision.prefill_id is not None:
            t_start = time.perf_counter()
            req = self.active[decision.prefill_id]
            start = req.prompt_cursor
            chunk = req.prompt_ids[start : start + decision.prefill_chunk_size]
            chunk_used = len(chunk)
            nxt, req.target_cache = run_prefill_chunk(
                self.runner, chunk, req.target_cache, start, self.runner.device
            )
            req.prompt_cursor += chunk_used
            if req.is_prefill_done and req.output_tokens > 0:
                self._record_token(req, nxt, emit)
            self.chrono_scheduler.predictor.observe_prefill(chunk_used, (time.perf_counter() - t_start) * 1000.0)

        self.timeline.append(
            {
                "step": self.step_count,
                "mode": "optimized",
                "t_ms": round(now_ms, 2),
                "decode_batch": len(decision.decode_ids) if decision.run_decode_batch else 0,
                "prefill_chunk": chunk_used,
                "reason": decision.reason,
            }
        )
