"""FastAPI REST & WebSocket server for the ChronoServe Control Centre."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Literal

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from benchmarks.benchmark_a import run_trace
from benchmarks.run_practice import build_synthetic_workloads
from engine.model import MockCausalLM, ModelRunner

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_HTML = ROOT_DIR / "frontend" / "index.html"
PRACTICE_JSON = ROOT_DIR / "results" / "practice.json"
PRACTICE_MOCK_JSON = ROOT_DIR / "results" / "practice_cpu_mock.json"

app = FastAPI(title="DualClock Control Centre", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RunRequest(BaseModel):
    workload: Literal["burst", "pressure"] = "burst"
    mode: Literal["baseline", "ablation", "optimized"] = "optimized"
    enable_draft: bool = False


class CompareRequest(BaseModel):
    workload: Literal["burst", "pressure"] = "pressure"
    enable_draft: bool = False


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "online",
        "engine": "DualClock",
        "runtime": "cpu_mock",
        "target_model": "Qwen/Qwen2.5-1.5B (FP16)",
        "draft_model": "Optional (target-only by default)",
    }


@app.get("/api/benchmark/practice")
def get_practice_results() -> dict:
    for p in (PRACTICE_JSON, PRACTICE_MOCK_JSON):
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    return {"environment": {"gpu": "cpu_mock"}, "workloads": {}}


@app.post("/api/benchmark/run")
def run_live_benchmark(req: RunRequest) -> dict:
    target = MockCausalLM(step_delay_ms=0.5)
    draft = MockCausalLM(step_delay_ms=0.15) if req.enable_draft else None
    runner = ModelRunner(target_model=target, device="cpu", draft_model=draft)
    workloads = build_synthetic_workloads()
    w = workloads[req.workload]
    res = run_trace(runner, w["requests"], mode=req.mode, steady_ids=w["steady_ids"])
    return {
        "environment": "cpu_mock",
        "workload": req.workload,
        "mode": req.mode,
        "metrics": res["metrics"],
        "exactness": res["exactness"],
        "steps": res["steps"],
        "timeline": res["timeline"][:80],
        "request_traces": res["request_traces"],
    }


@app.post("/api/benchmark/compare")
def compare_all_variants(req: CompareRequest) -> dict:
    """Run baseline, ablation, and optimized on the exact same workload in one call."""
    target = MockCausalLM(step_delay_ms=0.5)
    draft = MockCausalLM(step_delay_ms=0.15) if req.enable_draft else None
    runner = ModelRunner(target_model=target, device="cpu", draft_model=draft)
    workloads = build_synthetic_workloads()
    w = workloads[req.workload]

    variants = {}
    for mode in ("baseline", "ablation", "optimized"):
        res = run_trace(runner, w["requests"], mode=mode, steady_ids=w["steady_ids"])
        variants[mode] = {
            "metrics": res["metrics"],
            "exactness": res["exactness"],
            "steps": res["steps"],
            "timeline": res["timeline"][:80],
            "request_traces": res["request_traces"],
        }

    return {
        "environment": "cpu_mock",
        "workload": req.workload,
        "variants": variants,
    }


@app.websocket("/ws/telemetry")
async def telemetry_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_text()
            payload = json.loads(raw) if raw else {}
            workload = payload.get("workload", "pressure")
            mode = payload.get("mode", "optimized")
            target = MockCausalLM(step_delay_ms=0.3)
            draft = MockCausalLM(step_delay_ms=0.1)
            runner = ModelRunner(target_model=target, device="cpu", draft_model=draft)
            w = build_synthetic_workloads().get(workload, build_synthetic_workloads()["pressure"])
            res = run_trace(runner, w["requests"], mode=mode, steady_ids=w["steady_ids"])
            await websocket.send_json(
                {
                    "event": "trace_complete",
                    "mode": mode,
                    "workload": workload,
                    "metrics": res["metrics"],
                    "exactness": res["exactness"],
                    "timeline": res["timeline"][:50],
                }
            )
    except WebSocketDisconnect:
        return


@app.get("/", response_class=HTMLResponse)
def serve_dashboard() -> HTMLResponse:
    if FRONTEND_HTML.exists():
        return HTMLResponse(FRONTEND_HTML.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>ChronoServe Control Centre</h1><p>Frontend not found.</p>")
