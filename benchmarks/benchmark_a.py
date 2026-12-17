"""Replay driver for Benchmark A (Burst) and Benchmark B (Streaming Pressure)."""

from __future__ import annotations

import time
from typing import Dict, List, Literal, Tuple

from benchmarks.correctness import verify_exact_outputs
from benchmarks.profiler import summarize_trace_metrics
from engine.inference import ChronoEngine
from engine.model import ModelRunner


def run_trace(
    runner: ModelRunner,
    requests: List[dict],
    mode: Literal["baseline", "ablation", "optimized"],
    eos_id: int = 0,
    max_active: int = 8,
    steady_ids: List[str] | None = None,
) -> Dict[str, object]:
    """Replay a timed request trace through ChronoEngine and collect metrics + exactness."""
    engine = ChronoEngine(
        runner=runner,
        eos_id=eos_id,
        max_active=max_active,
        mode=mode,
        enable_speculative=(mode == "optimized" and runner.draft is not None),
    )

    sorted_reqs = sorted(requests, key=lambda r: float(r["arrival_ms"]))
    outputs: Dict[str, List[int]] = {r["request_id"]: [] for r in sorted_reqs}
    timestamps: Dict[str, List[float]] = {r["request_id"]: [] for r in sorted_reqs}

    t0 = time.perf_counter()

    def emit(rid: str, tok: int) -> None:
        now_ms = (time.perf_counter() - t0) * 1000.0
        outputs[rid].append(tok)
        timestamps[rid].append(now_ms)

    idx = 0
    while idx < len(sorted_reqs) or engine.has_work():
        now_ms = (time.perf_counter() - t0) * 1000.0
        arrivals: List[dict] = []
        while idx < len(sorted_reqs) and float(sorted_reqs[idx]["arrival_ms"]) <= now_ms:
            arrivals.append(sorted_reqs[idx])
            idx += 1

        if not arrivals and not engine.has_work() and idx < len(sorted_reqs):
            # Fast-forward sleep to next arrival (clamped for fast CPU unit tests)
            wait_ms = max(0.0, float(sorted_reqs[idx]["arrival_ms"]) - now_ms)
            time.sleep(min(wait_ms / 1000.0, 0.005))
            arrivals.append(sorted_reqs[idx])
            idx += 1

        engine.step(arrivals, emit)

    metrics = summarize_trace_metrics(sorted_reqs, timestamps, steady_ids=steady_ids)
    exactness = verify_exact_outputs(runner, sorted_reqs, outputs)

    return {
        "mode": mode,
        "metrics": metrics,
        "exactness": exactness,
        "timeline": engine.timeline,
        "steps": engine.step_count,
    }
