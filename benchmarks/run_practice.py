"""Practice benchmark runner producing official-schema baseline, ablation, and optimized JSON."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path
from typing import Dict, List

import torch

from benchmarks.benchmark_a import run_official_warmup, run_trace
from engine.model import MockCausalLM, ModelRunner

TARGET_MODEL_ID = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def build_synthetic_workloads() -> dict:
    """Create synthetic Burst (Benchmark A) and Streaming Pressure (Benchmark B) traces for CPU tests."""
    burst_reqs: List[dict] = [
        {"request_id": f"burst_{i}", "arrival_ms": float(i * 2.0), "prompt_ids": list(range(10, 10 + (64 if i % 2 == 0 else 192))), "output_tokens": 16}
        for i in range(6)
    ]
    pressure_reqs: List[dict] = [
        {"request_id": f"steady_{i}", "arrival_ms": 0.0, "prompt_ids": list(range(20, 52)), "output_tokens": 20, "steady": True}
        for i in range(4)
    ] + [
        {"request_id": "heavy_1", "arrival_ms": 5.0, "prompt_ids": list(range(100, 356)), "output_tokens": 8},
        {"request_id": "heavy_2", "arrival_ms": 8.0, "prompt_ids": list(range(150, 406)), "output_tokens": 8},
    ]
    return {
        "burst": {"requests": burst_reqs, "steady_ids": None},
        "pressure": {"requests": pressure_reqs, "steady_ids": [f"steady_{i}" for i in range(4)]},
    }


def load_public_workloads(inputs_path: Path) -> dict:
    raw = json.loads(inputs_path.read_text(encoding="utf-8"))
    workloads = {}
    for w_name in ("burst", "pressure"):
        reqs = raw[w_name]
        steady = [r["request_id"] for r in reqs if r.get("steady")]
        workloads[w_name] = {
            "requests": reqs,
            "steady_ids": steady if steady else None,
        }
    return workloads


def load_t4_runner() -> ModelRunner:
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for --mode t4.")
    model = AutoModelForCausalLM.from_pretrained(
        TARGET_MODEL_ID,
        revision=TARGET_REVISION,
        torch_dtype=torch.float16,
    ).to("cuda")
    model.eval()
    return ModelRunner(target_model=model, device="cuda")


def collect_environment_info(mode: str) -> dict:
    """Return the exact official environment keys: gpu, torch, transformers, target_revision."""
    tf_ver = "not_installed"
    try:
        import transformers
        tf_ver = transformers.__version__
    except Exception:
        pass

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu_mock"
    return {
        "gpu": gpu_name,
        "torch": torch.__version__,
        "transformers": tf_ver,
        "target_revision": TARGET_REVISION if mode == "t4" else "mock",
    }


def aggregate_trials(trials: List[dict]) -> dict:
    keys = ("p50_ttft_ms", "p95_ttft_ms", "p95_itg_ms", "makespan_ms", "tokens_per_sec")
    med_metrics = {
        k: round(statistics.median([t["metrics"][k] for t in trials]), 3)
        for k in keys
    }
    med_metrics["total_tokens"] = trials[0]["metrics"]["total_tokens"]
    min_exact = min(t["exactness"]["exact_fraction"] for t in trials)
    med_peak_mib = round(statistics.median([t["peak_allocated_mib"] for t in trials]), 2)

    trial_details = [
        {
            "peak_allocated_mib": t["peak_allocated_mib"],
            "token_ids": t["token_ids"],
            "scheduled_arrival_ms": t["scheduled_arrival_ms"],
            "commit_ms": t["commit_ms"],
            "metrics": t["metrics"],
            "exactness": t["exactness"],
            "trigger_ms": t.get("trigger_ms"),
            "steps": t["steps"],
        }
        for t in trials
    ]

    return {
        "metrics": med_metrics,
        "exactness": {
            "total": trials[0]["exactness"]["total"],
            "min_exact_fraction": min_exact,
            "exact_fraction": min_exact,
        },
        "peak_allocated_mib": med_peak_mib,
        "steps": int(statistics.median([t["steps"] for t in trials])),
        "trials": trial_details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DualClock practice benchmarks.")
    parser.add_argument("--mode", choices=["mock", "t4"], default="mock")
    parser.add_argument("--inputs", type=Path, default=None, help="Path to public-inputs.json")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out_path = args.out or ("results/practice.json" if args.mode == "t4" else "results/practice_cpu_mock.json")

    if args.mode == "t4":
        runner = load_t4_runner()
    else:
        target = MockCausalLM(step_delay_ms=0.5)
        runner = ModelRunner(target_model=target, device="cpu")

    workloads = load_public_workloads(args.inputs) if args.inputs else build_synthetic_workloads()
    results: Dict[str, object] = {
        "environment": collect_environment_info(args.mode),
        "workloads": {},
    }

    for w_name, w_data in workloads.items():
        results["workloads"][w_name] = {}
        for variant in ("baseline", "optimized", "ablation"):
            # Official two-request warmup before each variant on each workload with fresh engine state
            run_official_warmup(runner, mode=variant)
            trial_runs = [
                run_trace(runner, w_data["requests"], mode=variant, steady_ids=w_data["steady_ids"])
                for _ in range(max(1, args.trials))
            ]
            results["workloads"][w_name][variant] = aggregate_trials(trial_runs)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote practice benchmark results to {out_path}")


if __name__ == "__main__":
    main()
