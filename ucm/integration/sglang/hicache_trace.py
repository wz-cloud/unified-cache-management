# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Opt-in CPU spans for SGLang HiCache. No device synchronization."""

import atexit
import json
import logging
import os
import queue
import sys
import threading
import time
from functools import wraps
from pathlib import Path

logger = logging.getLogger(__name__)
_trace = None

# Attach only to loaded modules: importing Scheduler during backend setup can
# trigger circular imports. Base-class hooks also cover inherited methods.
_TARGETS = {
    "managers.scheduler.Scheduler": "_prefetch_kvcache run_batch",
    "mem_cache.unified_radix_cache.UnifiedRadixCache": (
        "match_prefix prefetch_from_storage check_prefetch_progress "
        "check_hicache_events _sync_hicache_ready_counts _bound_async_work "
        "writing_check loading_check flush_pending_backups "
        "_drain_storage_control_queues_impl write_backup_storage"
    ),
    "managers.cache_controller.HiCacheController": "write start_loading write_storage",
    "mem_cache.hybrid_cache.hybrid_cache_controller.HybridCacheController": "write",
}


class _Trace:
    def __init__(self, directory, config):
        self.rank = {
            k: getattr(config, k, 0) for k in ("tp_rank", "pp_rank", "dp_rank")
        }
        self.minimum_ns = max(0, int(os.getenv("UCM_HICACHE_TRACE_MIN_US", "0"))) * 1000
        self.events = queue.Queue(maxsize=32768)
        self.dropped = 0
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"hicache-{os.getpid()}-{time.time_ns()}.jsonl"
        self.file = self.path.open("x", encoding="utf-8")
        self.worker = threading.Thread(
            target=self._write, daemon=True, name="ucm-trace"
        )
        self.worker.start()
        atexit.register(self.close)

    def _write(self):
        with self.file as output:
            while True:
                try:
                    event = self.events.get(timeout=0.5)
                except queue.Empty:
                    output.flush()
                    continue
                if event is None:
                    output.write(json.dumps({"dropped": self.dropped}) + "\n")
                    return
                output.write(json.dumps(event) + "\n")

    def close(self):
        if self.worker.is_alive():
            try:
                self.events.put(None, timeout=1)
            except queue.Full:
                logger.warning("HiCache trace writer stalled")
                return
            self.worker.join(timeout=2)

    def wrap(self, fn, name):
        @wraps(fn)
        def measured(*args, **kwargs):
            start = time.time_ns()
            tick = time.perf_counter_ns()
            result = None
            ok = False
            try:
                result = fn(*args, **kwargs)
                ok = True
                return result
            finally:
                elapsed = time.perf_counter_ns() - tick
                if elapsed >= self.minimum_ns or not ok:
                    try:
                        event = dict(
                            self.rank,
                            start_ns=start,
                            duration_ns=elapsed,
                            thread=threading.current_thread().name,
                            tid=threading.get_native_id(),
                            op=name,
                            ok=ok,
                        )
                        _details(event, args, kwargs, result)
                        self.events.put_nowait(event)
                    except Exception:
                        # A full queue or unavailable metadata must never affect inference.
                        self.dropped += 1

        measured._ucm_traced = True
        return measured


def _details(event, args, kwargs, result):
    op = event["op"].split(".")[-1]
    if op == "_prefetch_kvcache":
        req = args[1] if len(args) > 1 else kwargs.get("req")
        event.update(
            rid=str(req.rid), hbm_tokens=req.prefix_len, host_tokens=req.host_hit_length
        )
    elif op == "run_batch":
        batch = args[1] if len(args) > 1 else kwargs.get("batch")
        event["mode"] = str(batch.forward_mode)
        event["rids"] = [str(req.rid) for req in batch.reqs]
    elif op == "check_hicache_events":
        controller = args[0].cache_controller
        for key in ("backup_queue", "ack_backup_queue", "prefetch_queue"):
            q = getattr(controller, key, None)
            if q is not None:
                event[key] = q.qsize()
    elif op in ("start_loading", "check_prefetch_progress", "batch_exists"):
        if isinstance(result, (int, bool)):
            event["result"] = result
    elif op in ("load_data", "dump_data", "lookup", "lookup_on_prefix") and args:
        event["pages"] = len(args[0])


def _attach(trace, cls, methods):
    for method in methods.split():
        fn = getattr(cls, method, None)
        if callable(fn) and not getattr(fn, "_ucm_traced", False):
            setattr(cls, method, trace.wrap(fn, f"{cls.__name__}.{method}"))


def enable_trace(config, backend, connector):
    global _trace
    directory = os.getenv("UCM_HICACHE_TRACE_DIR")
    if not directory:
        return
    if _trace is None:
        try:
            _trace = _Trace(directory, config)
        except (OSError, ValueError) as exc:
            logger.warning("Cannot enable HiCache tracing: %s", exc)
            return
        logger.info("HiCache CPU trace: %s", _trace.path)
    _attach(
        _trace,
        backend,
        "batch_exists batch_exists_v2 batch_get_v1 batch_get_v2 "
        "batch_set_v1 batch_set_v2 get_stats",
    )
    _attach(_trace, connector, "_encode_keys")
    for target, methods in _TARGETS.items():
        module, cls = target.rsplit(".", 1)
        owner = getattr(sys.modules.get("sglang.srt." + module), cls, None)
        if owner is not None:
            _attach(_trace, owner, methods)


class _StoreTrace:
    def __init__(self, store, label, trace):
        self._store = store
        for method in ("lookup", "lookup_on_prefix", "load_data", "dump_data", "wait"):
            fn = getattr(store, method, None)
            if callable(fn):
                setattr(self, method, trace.wrap(fn, f"store.{label}.{method}"))

    def __getattr__(self, name):
        return getattr(self._store, name)


def trace_store(store, label):
    return _StoreTrace(store, label, _trace) if _trace is not None else store
