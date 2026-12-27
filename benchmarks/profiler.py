"""Latency metrics & nearest-rank p95 computation matching evaluation.md."""

from __future__ import annotations

import math
from typing import Dict, List


def nearest_rank_p95(values: List[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return float(ordered[idx])


def summarize_trace_metrics(
    requests: List[dict],
    commit_timestamps: Dict[str, List[float]],
    steady_ids: List[str] | None = None,
    scheduled_arrivals: Dict[str, float] | None = None,
) -> Dict[str, float]:
    """Compute p50/p95 TTFT, p95 worst ITG, makespan, and throughput."""
    ttfts: List[float] = []
    worst_itgs: List[float] = []
    all_times: List[float] = []
    total_tokens = 0

    for req in requests:
        rid = req["request_id"]
        times = commit_timestamps.get(rid, [])
        if not times:
            continue
        arr_ms = scheduled_arrivals[rid] if (scheduled_arrivals and rid in scheduled_arrivals) else float(req["arrival_ms"])
        total_tokens += len(times)
        all_times.extend(times)
        ttft = max(0.0, times[0] - arr_ms)
        ttfts.append(ttft)

        if len(times) > 1:
            gaps = [times[i] - times[i - 1] for i in range(1, len(times))]
            max_gap = max(gaps)
        else:
            max_gap = 0.0

        if steady_ids is None or rid in steady_ids:
            worst_itgs.append(max_gap)

    if scheduled_arrivals:
        earliest_arrival = min(scheduled_arrivals.values(), default=0.0)
    else:
        earliest_arrival = min((float(r["arrival_ms"]) for r in requests), default=0.0)
    makespan = (max(all_times) - earliest_arrival) if all_times else 0.0
    tps = (total_tokens / (makespan / 1000.0)) if makespan > 0 else 0.0

    sorted_ttft = sorted(ttfts)
    p50_ttft = sorted_ttft[len(sorted_ttft) // 2] if sorted_ttft else 0.0

    return {
        "p50_ttft_ms": round(p50_ttft, 3),
        "p95_ttft_ms": round(nearest_rank_p95(ttfts), 3),
        "p95_itg_ms": round(nearest_rank_p95(worst_itgs), 3),
        "makespan_ms": round(makespan, 3),
        "tokens_per_sec": round(tps, 2),
        "total_tokens": total_tokens,
    }
