"""Replay driver for Benchmark A (Burst) and Benchmark B (Streaming Pressure)."""

from __future__ import annotations

import time
from typing import Dict, List, Literal, Optional

import torch

from benchmarks.correctness import verify_exact_outputs
from benchmarks.profiler import summarize_trace_metrics
from engine.inference import ChronoEngine
from engine.model import ModelRunner


def _strip_request(req: dict, arrival_override: Optional[float] = None) -> dict:
    """Return a clean Request dict without cohort metadata such as `steady`."""
    return {
        "request_id": str(req["request_id"]),
        "arrival_ms": float(arrival_override if arrival_override is not None else req["arrival_ms"]),
        "prompt_ids": list(req["prompt_ids"]),
        "output_tokens": int(req["output_tokens"]),
    }


def run_official_warmup(
    runner: ModelRunner,
    mode: Literal["baseline", "ablation", "optimized"],
    eos_id: int = 0,
    max_active: int = 8,
) -> None:
    """Run the official two-request warmup (32x17 and 160x21, 3 tokens each) on a fresh engine."""
    warmup_reqs = [
        {"request_id": "warmup_1", "arrival_ms": 0.0, "prompt_ids": [17] * 32, "output_tokens": 3},
        {"request_id": "warmup_2", "arrival_ms": 0.0, "prompt_ids": [21] * 160, "output_tokens": 3},
    ]
    engine = ChronoEngine(
        runner=runner,
        eos_id=eos_id,
        max_active=max_active,
        mode=mode,
        enable_speculative=False,
    )
    engine.step(warmup_reqs, lambda _rid, _tok: None)
    while engine.has_work():
        engine.step([], lambda _rid, _tok: None)


def run_trace(
    runner: ModelRunner,
    requests: List[dict],
    mode: Literal["baseline", "ablation", "optimized"],
    eos_id: int = 0,
    max_active: int = 8,
    steady_ids: List[str] | None = None,
) -> Dict[str, object]:
    """Replay a timed request trace through ChronoEngine and collect metrics, records & exactness.

    - Strips `steady` and any extra cohort fields before passing requests to `engine.step()`.
    - For Streaming Pressure (when `steady_ids` is provided):
      - Steady streams are released at their own `arrival_ms` (0).
      - Non-steady requests are held until the first 4th-token commit among steady streams,
        which sets `trigger_ms`, and each non-steady request is scheduled at
        `trigger_ms + req["arrival_ms"]`.
    """
    use_cuda = runner.device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    engine = ChronoEngine(
        runner=runner,
        eos_id=eos_id,
        max_active=max_active,
        mode=mode,
        enable_speculative=(mode == "optimized" and runner.draft is not None),
    )

    steady_set = set(steady_ids) if steady_ids else set()
    has_trigger = bool(steady_set)

    initial_reqs = sorted(
        [r for r in requests if (not has_trigger or r["request_id"] in steady_set)],
        key=lambda r: float(r["arrival_ms"]),
    )
    deferred_reqs = sorted(
        [r for r in requests if (has_trigger and r["request_id"] not in steady_set)],
        key=lambda r: float(r["arrival_ms"]),
    )

    outputs: Dict[str, List[int]] = {r["request_id"]: [] for r in requests}
    timestamps: Dict[str, List[float]] = {r["request_id"]: [] for r in requests}
    scheduled_arrivals: Dict[str, float] = {
        r["request_id"]: float(r["arrival_ms"]) for r in initial_reqs
    }

    trigger_ms: Optional[float] = None
    t0 = time.perf_counter()

    def emit(rid: str, tok: int) -> None:
        nonlocal trigger_ms
        now_ms = (time.perf_counter() - t0) * 1000.0
        outputs[rid].append(tok)
        timestamps[rid].append(now_ms)
        if has_trigger and trigger_ms is None and rid in steady_set and len(outputs[rid]) == 4:
            trigger_ms = now_ms
            for r in deferred_reqs:
                scheduled_arrivals[r["request_id"]] = trigger_ms + float(r["arrival_ms"])

    init_idx = 0
    def_idx = 0
    while init_idx < len(initial_reqs) or (has_trigger and def_idx < len(deferred_reqs)) or engine.has_work():
        now_ms = (time.perf_counter() - t0) * 1000.0
        arrivals: List[dict] = []

        while init_idx < len(initial_reqs) and float(initial_reqs[init_idx]["arrival_ms"]) <= now_ms:
            arrivals.append(_strip_request(initial_reqs[init_idx]))
            init_idx += 1

        if trigger_ms is not None:
            while def_idx < len(deferred_reqs):
                dr = deferred_reqs[def_idx]
                sched = scheduled_arrivals[dr["request_id"]]
                if sched <= now_ms:
                    arrivals.append(_strip_request(dr, arrival_override=sched))
                    def_idx += 1
                else:
                    break

        if not arrivals and not engine.has_work():
            next_t: Optional[float] = None
            if init_idx < len(initial_reqs):
                next_t = float(initial_reqs[init_idx]["arrival_ms"])
            elif trigger_ms is not None and def_idx < len(deferred_reqs):
                next_t = scheduled_arrivals[deferred_reqs[def_idx]["request_id"]]

            if next_t is not None:
                wait_ms = max(0.0, next_t - now_ms)
                time.sleep(min(wait_ms / 1000.0, 0.005))
                continue
            else:
                break

        engine.step(arrivals, emit)

    peak_allocated_mib = (
        round(torch.cuda.max_memory_allocated() / (2 ** 20), 2) if use_cuda else 0.0
    )

    metrics = summarize_trace_metrics(
        requests, timestamps, steady_ids=steady_ids, scheduled_arrivals=scheduled_arrivals
    )
    exactness = verify_exact_outputs(runner, requests, outputs)

    request_traces = []
    token_ids_map: Dict[str, List[int]] = {}
    scheduled_arrival_map: Dict[str, float] = {}
    commit_ms_map: Dict[str, List[float]] = {}

    for req in requests:
        rid = req["request_id"]
        t_list = [round(t, 3) for t in timestamps.get(rid, [])]
        tok_ids = list(outputs.get(rid, []))
        sched_ms = round(scheduled_arrivals.get(rid, float(req["arrival_ms"])), 3)
        gaps = [t_list[i] - t_list[i - 1] for i in range(1, len(t_list))]
        is_steady = bool(rid in steady_set)

        token_ids_map[rid] = tok_ids
        scheduled_arrival_map[rid] = sched_ms
        commit_ms_map[rid] = t_list

        request_traces.append(
            {
                "request_id": rid,
                "arrival_ms": sched_ms,
                "prompt_len": len(req["prompt_ids"]),
                "is_steady": is_steady,
                "token_times": t_list,
                "ttft_ms": round(max(0.0, t_list[0] - sched_ms), 3) if t_list else 0.0,
                "max_gap_ms": round(max(gaps), 3) if gaps else 0.0,
            }
        )

    return {
        "mode": mode,
        "metrics": metrics,
        "exactness": exactness,
        "peak_allocated_mib": peak_allocated_mib,
        "token_ids": token_ids_map,
        "scheduled_arrival_ms": scheduled_arrival_map,
        "commit_ms": commit_ms_map,
        "trigger_ms": round(trigger_ms, 3) if trigger_ms is not None else None,
        "timeline": engine.timeline,
        "request_traces": request_traces,
        "steps": engine.step_count,
    }
