"""CPU verification tests for ChronoServe engine, scheduler, and official adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from benchmarks.benchmark_a import run_trace
from benchmarks.correctness import run_oracle_single_request
from engine.model import MockCausalLM, ModelRunner
from optimizations.chunked_prefill import AdaptiveChunkedPrefill
from optimizations.continuous_batching import BatchedDecoder
from optimizations.speculative_decode import AdaptiveSpeculativeDecoder
from scheduler.adaptive import ChronoScheduler
from submission import make_engine


@dataclass
class DummyContext:
    target: Any
    device: str = "cpu"
    eos_id: int = 0
    max_active: int = 8
    draft: Any = None


def test_submission_contract_optimized_and_ablation() -> None:
    model = MockCausalLM()
    ctx = DummyContext(target=model)

    for variant in ("optimized", "ablation"):
        engine = make_engine(ctx, variant)
        emitted = {}

        def emit(rid: str, tok: int) -> None:
            emitted.setdefault(rid, []).append(tok)

        reqs = [
            {"request_id": "r1", "arrival_ms": 0.0, "prompt_ids": [1, 2, 3, 4, 5], "output_tokens": 6},
            {"request_id": "r2", "arrival_ms": 0.0, "prompt_ids": [10, 20, 30], "output_tokens": 4},
        ]
        engine.step(reqs, emit)
        while engine.has_work():
            engine.step([], emit)

        runner = ModelRunner(model, "cpu")
        assert emitted["r1"] == run_oracle_single_request(runner, reqs[0]["prompt_ids"], 6)
        assert emitted["r2"] == run_oracle_single_request(runner, reqs[1]["prompt_ids"], 4)


def test_batched_decode_matches_single_oracle() -> None:
    model = MockCausalLM()
    runner = ModelRunner(model, "cpu")

    prompts = [[3, 7, 11, 15], [2, 4, 6, 8, 10, 12, 14]]
    caches = []
    last_tokens = []
    for p in prompts:
        import torch
        from engine.kv_cache import KVCacheManager

        c = KVCacheManager.new_cache()
        inp = torch.tensor([p], dtype=torch.long)
        logits, c = runner.forward_target(inp, past_key_values=c)
        caches.append(c)
        last_tokens.append(int(torch.argmax(logits[0, -1, :]).item()))

    items = [
        (last_tokens[0], caches[0], len(prompts[0])),
        (last_tokens[1], caches[1], len(prompts[1])),
    ]
    batched_out = BatchedDecoder.step_batch(runner, items, "cpu")

    expected_0 = run_oracle_single_request(runner, prompts[0], 2)
    expected_1 = run_oracle_single_request(runner, prompts[1], 2)
    assert [last_tokens[0], batched_out[0][0]] == expected_0
    assert [last_tokens[1], batched_out[1][0]] == expected_1


def test_adaptive_chunk_sizes() -> None:
    ctrl = AdaptiveChunkedPrefill(min_chunk=64, default_chunk=256, max_chunk=512)
    assert ctrl.choose_chunk_size(400, active_decodes=4, waiting_prefills=1) == 64
    assert ctrl.choose_chunk_size(400, active_decodes=1, waiting_prefills=1) == 256
    assert ctrl.choose_chunk_size(400, active_decodes=0, waiting_prefills=1) == 400


def test_speculative_decode_exact_rollback_with_mismatched_draft() -> None:
    target = MockCausalLM(vocab_size=256, hidden_size=16)
    # Different seed/weights -> draft will frequently disagree and trigger rollback
    draft = MockCausalLM(vocab_size=256, hidden_size=16)
    draft.proj = -draft.proj
    runner = ModelRunner(target, "cpu", draft_model=draft)

    ctx = DummyContext(target=target, draft=draft)
    engine = make_engine(ctx, "optimized")
    emitted = {}
    reqs = [{"request_id": "spec1", "arrival_ms": 0.0, "prompt_ids": [5, 9, 13, 17, 21], "output_tokens": 12}]
    engine.step(reqs, lambda rid, tok: emitted.setdefault(rid, []).append(tok))
    while engine.has_work():
        engine.step([], lambda rid, tok: emitted.setdefault(rid, []).append(tok))

    expected = run_oracle_single_request(ModelRunner(target, "cpu"), reqs[0]["prompt_ids"], 12)
    assert emitted["spec1"] == expected


def test_chrono_scheduler_decode_urgency_guard_no_double_skip() -> None:
    sched = ChronoScheduler(itg_budget_ms=40.0)
    dec = {"d1": {"last_emit_ms": 0.0, "remaining_tokens": 5}}
    pref = {"p1": {"remaining_prompt": 500, "arrival_ms": 0.0}}

    # Step 1: urgent -> skips prefill once
    d1 = sched.decide(now_ms=45.0, decode_states=dec, prefill_states=pref)
    assert d1.run_decode_batch is True
    assert d1.run_prefill is False
    assert d1.reason == "decode_urgency_guard"

    # Step 2: still urgent -> must NOT skip prefill twice in a row (no starvation)
    d2 = sched.decide(now_ms=90.0, decode_states=dec, prefill_states=pref)
    assert d2.run_decode_batch is True
    assert d2.run_prefill is True
    assert d2.prefill_id == "p1"


def test_kv_cache_layers_interface() -> None:
    import torch
    from dataclasses import dataclass as dc
    from engine.kv_cache import KVCacheManager

    @dc
    class FakeLayer:
        keys: torch.Tensor
        values: torch.Tensor

    class FakeDynamicCache5x:
        def __init__(self, layers):
            self.layers = layers

    fake = FakeDynamicCache5x([FakeLayer(torch.ones(1, 2, 5, 4), torch.ones(1, 2, 5, 4))])
    tuples = KVCacheManager.to_legacy_tuples(fake)
    assert len(tuples) == 1 and tuples[0][0].shape[-2] == 5

    KVCacheManager.rollback(fake, 3)
    assert fake.layers[0].keys.shape[-2] == 3


def test_trace_replay_baseline_ablation_optimized_exactness() -> None:
    target = MockCausalLM()
    runner = ModelRunner(target, "cpu")
    reqs = [
        {"request_id": "a", "arrival_ms": 0.0, "prompt_ids": list(range(1, 30)), "output_tokens": 8},
        {"request_id": "b", "arrival_ms": 0.0, "prompt_ids": list(range(5, 160)), "output_tokens": 6},
        {"request_id": "c", "arrival_ms": 1.0, "prompt_ids": list(range(10, 50)), "output_tokens": 8},
    ]
    for mode in ("baseline", "ablation", "optimized"):
        res = run_trace(runner, reqs, mode=mode)
        assert res["exactness"]["exact_fraction"] == 1.0
        assert res["metrics"]["total_tokens"] == 22


def test_fastapi_endpoints() -> None:
    from fastapi.testclient import TestClient
    from backend.main import app

    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "online"

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "DualClock" in r_ui.text

    r_run = client.post("/api/benchmark/run", json={"workload": "pressure", "mode": "optimized"})
    assert r_run.status_code == 200
    body = r_run.json()
    assert body["exactness"]["exact_fraction"] == 1.0
    assert len(body["timeline"]) > 0

    r_cmp = client.post("/api/benchmark/compare", json={"workload": "pressure", "enable_draft": False})
    assert r_cmp.status_code == 200
    cmp_body = r_cmp.json()
    for mode in ("baseline", "ablation", "optimized"):
        assert cmp_body["variants"][mode]["exactness"]["exact_fraction"] == 1.0
        assert len(cmp_body["variants"][mode]["request_traces"]) == 6


def test_streaming_pressure_fourth_token_trigger() -> None:
    target = MockCausalLM(step_delay_ms=0.2)
    runner = ModelRunner(target, "cpu")
    reqs = [
        {"request_id": "s0", "arrival_ms": 0.0, "prompt_ids": [1, 2, 3, 4], "output_tokens": 8, "steady": True},
        {"request_id": "p0", "arrival_ms": 0.0, "prompt_ids": [10, 11, 12, 13], "output_tokens": 4, "steady": False},
        {"request_id": "p1", "arrival_ms": 5.0, "prompt_ids": [20, 21, 22, 23], "output_tokens": 4, "steady": False},
    ]
    res = run_trace(runner, reqs, mode="optimized", steady_ids=["s0"])
    assert res["exactness"]["exact_fraction"] == 1.0
    assert res["trigger_ms"] is not None

    s0_fourth_commit = res["commit_ms"]["s0"][3]
    assert abs(res["trigger_ms"] - s0_fourth_commit) < 0.01
    assert abs(res["scheduled_arrival_ms"]["p0"] - s0_fourth_commit) < 0.01
    assert abs(res["scheduled_arrival_ms"]["p1"] - (s0_fourth_commit + 5.0)) < 0.01
    assert res["commit_ms"]["p0"][0] >= res["scheduled_arrival_ms"]["p0"]
    assert len(res["token_ids"]["s0"]) == 8
    assert len(res["commit_ms"]["s0"]) == 8
    assert res["peak_allocated_mib"] == 0.0


def test_steady_label_stripped_before_engine_step(monkeypatch: pytest.MonkeyPatch) -> None:
    import benchmarks.benchmark_a as ba

    seen_keys = []
    orig_step = ba.ChronoEngine.step

    def spy_step(self, arrivals, emit):
        for a in arrivals:
            seen_keys.append(set(a.keys()))
        return orig_step(self, arrivals, emit)

    monkeypatch.setattr(ba.ChronoEngine, "step", spy_step)
    runner = ModelRunner(MockCausalLM(), "cpu")
    reqs = [
        {"request_id": "s0", "arrival_ms": 0.0, "prompt_ids": [1, 2, 3, 4], "output_tokens": 5, "steady": True},
        {"request_id": "p0", "arrival_ms": 0.0, "prompt_ids": [5, 6, 7, 8], "output_tokens": 2, "steady": False},
    ]
    run_trace(runner, reqs, mode="optimized", steady_ids=["s0"])
    assert len(seen_keys) == 2
    for keys in seen_keys:
        assert "steady" not in keys
        assert keys == {"request_id", "arrival_ms", "prompt_ids", "output_tokens"}


def test_official_two_request_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.benchmark_a import run_official_warmup
    import benchmarks.benchmark_a as ba

    captured = []
    orig_step = ba.ChronoEngine.step

    def spy_step(self, arrivals, emit):
        if arrivals:
            captured.extend(arrivals)
        return orig_step(self, arrivals, emit)

    monkeypatch.setattr(ba.ChronoEngine, "step", spy_step)
    runner = ModelRunner(MockCausalLM(), "cpu")
    run_official_warmup(runner, mode="optimized")

    assert len(captured) == 2
    assert captured[0]["prompt_ids"] == [17] * 32 and captured[0]["output_tokens"] == 3
    assert captured[1]["prompt_ids"] == [21] * 160 and captured[1]["output_tokens"] == 3


def test_practice_runner_official_schema(tmp_path) -> None:
    import json
    import sys
    from benchmarks import run_practice

    out_file = tmp_path / "practice_cpu_mock.json"
    old_argv = sys.argv
    try:
        sys.argv = ["run_practice", "--mode", "mock", "--trials", "3", "--out", str(out_file)]
        run_practice.main()
    finally:
        sys.argv = old_argv

    data = json.loads(out_file.read_text(encoding="utf-8"))
    env = data["environment"]
    assert set(env.keys()) == {"gpu", "torch", "transformers", "target_revision"}
    for wl in ("burst", "pressure"):
        for var in ("baseline", "optimized", "ablation"):
            entry = data["workloads"][wl][var]
            assert len(entry["trials"]) == 3
            for tr in entry["trials"]:
                assert "peak_allocated_mib" in tr
                assert set(tr["token_ids"].keys()) == set(tr["scheduled_arrival_ms"].keys()) == set(tr["commit_ms"].keys())
