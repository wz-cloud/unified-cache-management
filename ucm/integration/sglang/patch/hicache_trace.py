"""Opt-in HiCache lifecycle diagnostics; never log token contents or KV bytes."""

import inspect
import itertools
import json
import os
import time
from contextvars import ContextVar
from functools import wraps

from wrapt import register_post_import_hook

from ucm.logger import init_logger

logger = init_logger(__name__)
_sequence = itertools.count()
_parent = ContextVar("ucm_hicache_trace_parent", default=None)


def _size(value):
    try:
        return len(value)
    except TypeError:
        return None


def _emit(event, **fields):
    # Diagnostic serialization must never change cache control flow.
    try:
        logger.info(
            "[HiCacheTrace] %s",
            json.dumps(dict(event=event, pid=os.getpid(), **fields), default=str),
        )
    except Exception:
        pass


def _wrap(cls, name):
    original = vars(cls).get(name)
    if original is None or getattr(original, "_ucm_trace", False):
        return False
    signature = inspect.signature(original)

    @wraps(original)
    def traced(self, *args, **kwargs):
        call = next(_sequence)
        start = time.monotonic()
        fields = {
            "call": call,
            "parent": _parent.get(),
            "method": name,
            "class": type(self).__name__,
        }
        operation = None
        try:
            bound = signature.bind(self, *args, **kwargs).arguments
            controller = getattr(self, "cache_controller", self)
            for attr in ("tp_rank", "pp_rank", "dp_rank", "write_policy"):
                fields[attr] = getattr(controller, attr, None)
            for attr in ("node_id", "ack_id", "requested_tokens", "agreed_tokens"):
                if attr in bound:
                    fields[attr] = bound[attr]
            req = bound.get("req")
            if req is not None:
                fields["request_id"] = getattr(req, "rid", None)
                fields["input_tokens"] = _size(getattr(req, "origin_input_ids", ()))
            operation = bound.get("operation")
            if operation is not None:
                fields["operation_id"] = getattr(operation, "id", None)
                fields["request_id"] = getattr(operation, "request_id", None)
                fields["planned_pages"] = _size(getattr(operation, "hash_value", ()))
            node = bound.get("node")
            if node is not None:
                fields["node_id"] = getattr(node, "id", None)
                fields["node_tokens"] = _size(getattr(node, "key", ()))
                fields["hit_count"] = getattr(node, "hit_count", None)
            for attr in ("device_value", "device_indices", "host_indices", "token_ids"):
                if attr in bound:
                    fields[attr + "_count"] = _size(bound[attr])
            action = bound.get("action")
            if action is not None:
                fields["node_ids"] = getattr(action, "node_ids", None)
            pool = getattr(controller, "mem_pool_host", None)
            if pool is not None:
                fields["host_available"] = pool.available_size()
            keys = bound.get("keys", bound.get("hash_value"))
            if keys is None and operation is not None:
                keys = getattr(operation, "hash_value", None)
            if keys is not None:
                fields["pages"] = len(keys)
                # Emit every key in bounded records so write/query sets can be compared.
                for offset in range(0, len(keys), 64):
                    _emit(
                        "keys",
                        call=call,
                        method=name,
                        offset=offset,
                        keys=list(keys[offset : offset + 64]),
                        config_suffix=getattr(self, "config_suffix", None),
                    )
            for transfer in bound.get("transfers", ()) or ():
                transfer_keys = getattr(transfer, "keys", None) or ()
                for offset in range(0, len(transfer_keys), 64):
                    _emit(
                        "keys",
                        call=call,
                        method=name,
                        offset=offset,
                        pool=str(getattr(transfer, "name", None)),
                        is_set=bound.get("is_set"),
                        keys=list(transfer_keys[offset : offset + 64]),
                    )
        except Exception as error:
            _emit("metadata_unavailable", call=call, error=repr(error))
        _emit("begin", **fields)
        context = _parent.set(call)
        try:
            result = original(self, *args, **kwargs)
        except Exception as error:
            _emit("error", **fields, error=repr(error))
            raise
        finally:
            _parent.reset(context)
        completed = getattr(operation, "completed_tokens", None)
        if result is None or isinstance(result, (bool, int, str)):
            summary = result
        elif isinstance(result, list) and all(isinstance(x, bool) for x in result):
            summary = {"pages": len(result), "successful_pages": sum(result)}
        elif name == "_storage_hit_query" and isinstance(result, tuple):
            summary = {"hit_tokens": result[1]}
        elif isinstance(result, dict):
            summary = {
                str(pool): {"pages": len(hits), "successful_pages": sum(hits)}
                for pool, hits in result.items()
                if isinstance(hits, list) and all(isinstance(x, bool) for x in hits)
            }
        else:
            summary = {"type": type(result).__name__, "count": _size(result)}
        _emit(
            "end",
            **fields,
            result=summary,
            completed_tokens=completed,
            elapsed_ms=round((time.monotonic() - start) * 1000, 3),
        )
        return result

    traced._ucm_trace = True
    setattr(cls, name, traced)
    return True


def install():
    if os.environ.get("UCM_HICACHE_TRACE", "0") != "1":
        return
    targets = {
        "sglang.srt.mem_cache.unified_radix_cache": {
            "UnifiedRadixCache": (
                "cache_finished_req",
                "cache_unfinished_req",
                "_execute_and_commit_kv_backup",
                "_execute_kv_backup",
                "write_backup_storage",
                "_finish_backup_ack",
                "evict_host",
            ),
        },
        "sglang.srt.mem_cache.hiradix_cache": {
            "HiRadixCache": (
                "cache_finished_req",
                "cache_unfinished_req",
                "write_backup",
                "write_backup_storage",
                "evict_host",
            ),
        },
        "sglang.srt.managers.cache_controller": {
            "HiCacheController": (
                "write",
                "write_storage",
                "_page_backup",
                "_storage_hit_query",
                "_page_transfer",
            ),
        },
        "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller": {
            "HybridCacheController": (
                "write",
                "write_storage",
                "_page_backup",
                "_storage_hit_query",
                "_page_transfer",
            ),
        },
        "ucm.integration.sglang.ucm_connector": {
            "SglangUcmConnector": (
                "batch_set_v1",
                "batch_get_v1",
                "batch_exists",
                "batch_io_v2",
                "batch_exists_v2",
            ),
        },
    }

    def on_import(module):
        for class_name, methods in targets[module.__name__].items():
            cls = getattr(module, class_name, None)
            for name in methods:
                installed = cls is not None and _wrap(cls, name)
                _emit(
                    "hook",
                    module=module.__name__,
                    method=name,
                    installed=installed,
                    note="inherited or unavailable" if not installed else "",
                )

    for module in targets:
        register_post_import_hook(on_import, module)
