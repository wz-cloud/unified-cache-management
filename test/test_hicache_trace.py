import inspect
import itertools
import json
import logging
import os
from contextvars import ContextVar
from types import SimpleNamespace

import pytest
from common.sglang_utils import load_source


@pytest.fixture
def trace(caplog):
    module = load_source(
        "ucm/integration/sglang/patch/hicache_trace.py",
        inspect=inspect,
        itertools=itertools,
        os=os,
        ContextVar=ContextVar,
    )
    caplog.set_level(logging.INFO)
    return module


def records(caplog):
    return [
        json.loads(r.getMessage().split("[HiCacheTrace] ")[1])
        for r in caplog.records
        if "[HiCacheTrace] " in r.getMessage()
    ]


def test_failed_host_allocation_preserves_none(trace, caplog):
    class Cache:
        cache_controller = SimpleNamespace(
            mem_pool_host=SimpleNamespace(available_size=lambda: 0)
        )

        def _execute_kv_backup(self, node_id, device_value):
            return None

    trace._wrap(Cache, "_execute_kv_backup")
    assert Cache()._execute_kv_backup(8, range(512)) is None
    end = records(caplog)[-1]
    assert end["host_available"] == 0
    assert end["device_value_count"] == 512
    assert end["node_id"] == 8
    assert end["result"] is None


def test_completed_write_and_all_keys(trace, caplog):
    class Connector:
        def batch_set_v1(self, keys, host_indices):
            return [True] * len(keys)

    trace._wrap(Connector, "batch_set_v1")
    keys = [f"key-{i}" for i in range(130)]
    assert all(Connector().batch_set_v1(keys, range(130)))
    events = records(caplog)
    assert [key for e in events if e["event"] == "keys" for key in e["keys"]] == keys
    assert events[-1]["result"]["successful_pages"] == 130


def test_error_is_reraised_without_success(trace, caplog):
    error = RuntimeError("storage failed")

    class Connector:
        def batch_set_v1(self, keys):
            raise error

    trace._wrap(Connector, "batch_set_v1")
    with pytest.raises(RuntimeError) as caught:
        Connector().batch_set_v1(["a"])
    assert caught.value is error
    assert records(caplog)[-1]["event"] == "error"
    assert trace._parent.get() is None


def test_partial_completion_and_parent_correlation(trace, caplog):
    class Controller:
        def _page_backup(self, operation):
            operation.completed_tokens = 256

        def write(self, operation):
            return self._page_backup(operation)

    trace._wrap(Controller, "_page_backup")
    trace._wrap(Controller, "write")
    op = SimpleNamespace(id=42, hash_value=["a", "b"], completed_tokens=0)
    Controller().write(op)
    events = records(caplog)
    parent = next(e for e in events if e["event"] == "begin" and e["method"] == "write")
    end = next(
        e for e in events if e["event"] == "end" and e["method"] == "_page_backup"
    )
    assert end["parent"] == parent["call"]
    assert end["operation_id"] == 42
    assert end["completed_tokens"] == 256
