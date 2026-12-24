# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Load without importing the optional torch/SGLang runtime.
path = Path(__file__).resolve().parents[1] / "ucm/integration/sglang/hicache_trace.py"
spec = importlib.util.spec_from_file_location("hicache_trace", path)
trace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trace)


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    monkeypatch.setattr(trace, "_trace", None)
    monkeypatch.setenv("UCM_HICACHE_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("UCM_HICACHE_TRACE_MIN_US", "0")

    class Backend:
        def batch_exists(self, keys):
            return len(keys)

    class Scheduler:
        def run_batch(self, batch):
            return batch

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.scheduler",
        SimpleNamespace(Scheduler=Scheduler),
    )
    yield SimpleNamespace(tp_rank=3), Backend, Scheduler
    if trace._trace:
        trace._trace.close()


def records():
    trace._trace.close()
    return [
        json.loads(line)
        for line in trace._trace.path.read_text(encoding="utf-8").splitlines()
    ]


def test_disabled(runtime, monkeypatch):
    monkeypatch.delenv("UCM_HICACHE_TRACE_DIR")
    _, backend, _ = runtime
    original = backend.batch_exists
    trace.enable_trace(*runtime)
    assert backend.batch_exists is original
    assert trace.trace_store(backend, "kv") is backend


def test_timeline(runtime):
    config, backend, scheduler = runtime
    trace.enable_trace(config, backend, backend)
    trace.enable_trace(config, backend, backend)
    batch = SimpleNamespace(forward_mode="decode", reqs=[SimpleNamespace(rid="A")])
    assert scheduler().run_batch(batch) is batch
    assert backend().batch_exists(["x"]) == 1
    calls = []
    for i in range(2):
        store = trace.trace_store(
            SimpleNamespace(dump_data=len, wait=calls.append, label=i), f"kv.{i}"
        )
        assert store.label == i
        store.wait(store.dump_data(["x", "y"]))
    assert calls == [2, 2]
    events = records()
    assert events[-1] == {"dropped": 0}
    assert [e["op"] for e in events[:-1]] == [
        "Scheduler.run_batch",
        "Backend.batch_exists",
        "store.kv.0.dump_data",
        "store.kv.0.wait",
        "store.kv.1.dump_data",
        "store.kv.1.wait",
    ]
    assert events[0]["rids"] == ["A"]
    assert events[1]["result"] == 1
    assert events[2]["pages"] == 2
    assert all(e["tp_rank"] == 3 and e["duration_ns"] >= 0 for e in events[:-1])


def test_threshold_preserves_errors(runtime, monkeypatch):
    monkeypatch.setenv("UCM_HICACHE_TRACE_MIN_US", "10000000")
    trace.enable_trace(*runtime)
    store = trace.trace_store(SimpleNamespace(wait=int), "kv")
    assert store.wait("1") == 1
    with pytest.raises(ValueError):
        store.wait("invalid")
    event, footer = records()
    assert event["ok"] is False
    assert footer["dropped"] == 0


def test_full_queue_does_not_break_call(runtime, monkeypatch):
    trace.enable_trace(*runtime)

    def full(event):
        raise trace.queue.Full

    monkeypatch.setattr(trace._trace.events, "put_nowait", full)
    assert runtime[1]().batch_exists([]) == 0
    assert records() == [{"dropped": 1}]
