"""Practice benchmark runner producing baseline, optimized, and ablation JSON."""

from __future__ import annotations

import argparse
import json
import os
from typing import List

from benchmarks.benchmark_a import run_trace
from engine.model import MockCausalLM, ModelRunner


def build_synthetic_workloads() -> dict:
    """Create realistic Burst (Benchmark A) and Streaming Pressure (Benchmark B) traces."""
    burst_reqs: List[dict] = [
        {"request_id": f"burst_{i}", "arrival_ms": float(i * 2.0), "prompt_ids": list(range(10, 10 + (64 if i % 2 == 0 else 192))), "output_tokens": 16}
        for i in range(6)
    ]
    pressure_reqs: List[dict] = [
        {"request_id": f"steady_{i}", "arrival_ms": 0.0, "prompt_ids": list(range(20, 52)), "output_tokens": 20}
        for i in range(4)
    ] + [
        {"request_id": "heavy_1", "arrival_ms": 5.0, "prompt_ids": list(range(100, 356)), "output_tokens": 8},
        {"request_id": "heavy_2", "arrival_ms": 8.0, "prompt_ids": list(range(150, 406)), "output_tokens": 8},
    ]
    return {
        "burst": {"requests": burst_reqs, "steady_ids": None},
        "pressure": {"requests": pressure_reqs, "steady_ids": [f"steady_{i}" for i in range(4)]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ChronoServe practice benchmarks.")
    parser.add_argument("--mode", choices=["mock"], default="mock")
    parser.add_argument("--out", default="results/practice.json")
    args = parser.parse_args()

    target = MockCausalLM(step_delay_ms=0.5)
    draft = MockCausalLM(step_delay_ms=0.15)
    runner = ModelRunner(target_model=target, device="cpu", draft_model=draft)
    workloads = build_synthetic_workloads()

    results = {"environment": "cpu_mock", "workloads": {}}
    for w_name, w_data in workloads.items():
        results["workloads"][w_name] = {}
        for variant in ("baseline", "ablation", "optimized"):
            res = run_trace(
                runner,
                w_data["requests"],
                mode=variant,
                steady_ids=w_data["steady_ids"],
            )
            results["workloads"][w_name][variant] = {
                "metrics": res["metrics"],
                "exactness": res["exactness"],
                "steps": res["steps"],
            }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote practice benchmark results to {args.out}")


if __name__ == "__main__":
    main()
