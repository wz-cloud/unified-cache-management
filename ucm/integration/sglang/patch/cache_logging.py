"""Request-level logging for the SGLang Linker and HiCache backends."""

import importlib
import re
import sys
from functools import wraps

from wrapt import register_post_import_hook

from ucm.logger import init_logger

logger = init_logger(__name__)


def _wrap_hicache_request(original, lookup_request):
    @wraps(original)
    def prefetch(self, req, *args, **kwargs):
        controller = getattr(
            getattr(self, "tree_cache", None), "cache_controller", None
        )
        if _get_ucm_connector(controller) is None:
            return original(self, req, *args, **kwargs)
        token = lookup_request.set(req)
        try:
            return original(self, req, *args, **kwargs)
        finally:
            lookup_request.reset(token)

    return prefetch


def _wrap_hicache_operation_init(original, lookup_request):
    @wraps(original)
    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        req = lookup_request.get()
        if req is None:
            return
        try:
            # Preserve the same prompt length as CacheMatch before async lookup.
            input_ids = getattr(req, "origin_input_ids", None)
            self._ucm_total_tokens = (
                len(input_ids) if input_ids is not None else "unknown"
            )
            # The scheduler has refreshed the match before constructing the operation.
            device = getattr(req, "prefix_len", None)
            if device is None:
                device = len(req.prefix_indices)
            self._ucm_lookup_tiers = (device, req.host_hit_length)
        except (AttributeError, TypeError):
            logger.warning_once(
                "HiCache prefetch match fields unavailable; lookup tiers are unknown."
            )

    return init


def _hicache_lookup_source(controller, operation):
    if not hasattr(operation, "_ucm_total_tokens"):
        # PP workers reconstruct operations from broadcast tickets.
        states = getattr(controller, "pp_prefetch_states", None) or {}
        state = states.get(getattr(operation, "request_id", None))
        if state is not None and state.operation is operation:
            return state.ticket
    return operation


def _log_cache_match(req, ranks, device, external, host=None):
    # Chunked prefill may revisit the request after KV has moved into HBM.
    if getattr(req, "_ucm_cache_match_logged", False):
        return
    message = (
        "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] [CacheMatch] "
        "request_id=%s total_tokens=%d hit_hbm_tokens=%d hit_external_tokens=%d"
    )
    values = (*ranks, req.rid, len(req.origin_input_ids), device, external)
    if host is not None:
        message += " hit_host_tokens=%d"
        values += (host,)
    req._ucm_cache_match_logged = True
    logger.info(message, *values)


def install_cache_match_logging() -> None:
    try:
        module = importlib.import_module(
            "sglang.srt.mem_cache.unified_cache.unified_cache_linker"
        )
        wrapper = module.UnifiedCacheLinkerWrapper
        original = wrapper.match
    except (ImportError, AttributeError):
        logger.warning("SGLang match wrapper unavailable; cache-match logging skipped.")
        return
    if getattr(original, "_ucm_cache_match_logging", False):
        return
    linker_type = importlib.import_module(
        "ucm.integration.sglang.ucm_direct_linker"
    ).UcmDirectLinker
    get_parallel = importlib.import_module("sglang.srt.runtime_context").get_parallel
    original_init = wrapper.__init__

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        linker = getattr(self, "cache_linker", None)
        load_mode = getattr(self, "load_mode", None)
        if (
            load_mode is None
            or not isinstance(linker, linker_type)
            or linker._tp_rank != 0
        ):
            return
        lookup_mode = "sync"
        if load_mode == "prefetch" and getattr(self, "prefetch_async_lookup", False):
            lookup_mode = "async"
        logger.info(
            "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] [CacheConfig] "
            "load_mode=%s lookup_mode=%s",
            linker._dp_rank,
            linker._attn_dp_rank,
            linker._tp_rank,
            load_mode,
            lookup_mode,
        )

    def log_match(linker, req, result=None, matched=None):
        if isinstance(linker, linker_type):
            try:
                parallel = get_parallel()
                if (
                    linker._tp_rank != 0
                    or parallel.attn_cp_rank != 0
                    or parallel.pp_rank != 0
                ):
                    return
                if result is None:
                    # Prefetch admission already includes restored KV in the prefix.
                    start = req.storage_hit_start
                    external_tokens = 0
                    if start is not None:
                        external_tokens = max(
                            0, min(req.storage_hit_length, req.prefix_len - start)
                        )
                    device_tokens = req.prefix_len - external_tokens
                else:
                    device_tokens = result.device_prefix_len
                    external_tokens = (
                        0 if matched is result else matched.host_hit_length
                    )
                _log_cache_match(
                    req,
                    (linker._dp_rank, linker._attn_dp_rank, linker._tp_rank),
                    device_tokens,
                    external_tokens,
                )
            except (AttributeError, TypeError):
                # Logging must not invalidate a successful match on API drift.
                logger.warning_once(
                    "SGLang request/match fields unavailable; cache-match log skipped."
                )

    @wraps(original)
    def match(self, key, req, result):
        matched = original(self, key, req, result)
        # An unchanged result means no external prefix was accepted.
        log_match(self.cache_linker, req, result, matched)
        return matched

    match._ucm_cache_match_logging = True
    wrapper.match = match
    wrapper.__init__ = init
    if hasattr(wrapper, "_finish_prefetch"):
        _install_prefetch_match_logging(log_match)


def _install_prefetch_match_logging(log_match):
    for module_name in (
        "sglang.srt.managers.scheduler_components.prefill_admission",
        "sglang.srt.managers.schedule_policy",
    ):
        try:
            adder = importlib.import_module(module_name).PrefillAdder
            original = adder.add_one_req
            break
        except (ImportError, AttributeError):
            continue
    else:
        logger.warning(
            "SGLang prefill admission unavailable; prefetch match logging skipped."
        )
        return

    @wraps(original)
    def add_one_req(self, req, *args, **kwargs):
        count = len(self.can_run_list)
        result = original(self, req, *args, **kwargs)
        if len(self.can_run_list) == count or self.can_run_list[-1] is not req:
            return result
        wrapper = getattr(self.tree_cache, "linker", None)
        if getattr(wrapper, "load_mode", None) == "prefetch":
            # Admission follows the post-prefetch match.
            log_match(wrapper.cache_linker, req)
        return result

    adder.add_one_req = add_one_req


def _get_ucm_connector(controller):
    store = getattr(controller, "storage_backend", None)
    connector = getattr(store, "connector", None)
    # Don't import the UCM backend when another provider is in use.
    module = sys.modules.get("ucm.integration.sglang.ucm_connector")
    connector_type = getattr(module, "SglangUcmConnector", None)
    if connector_type is not None and isinstance(connector, connector_type):
        return connector
    return None


def _should_log_cache_match(controller, connector):
    return (
        connector.tp_rank == 0
        and connector.pp_rank == 0
        and getattr(controller.storage_config, "attn_cp_rank", 0) == 0
    )


def _hicache_log_ranks(controller, connector):
    from ucm.integration.sglang.ucm_connector import get_parallel

    parallel = get_parallel() if get_parallel is not None else None
    dp = getattr(parallel, "dp_rank", None) or 0
    # Before 0.5.22 attention DP was held on the controller only.
    attn_dp = getattr(controller.storage_config, "dp_rank", None)
    if attn_dp is None:
        attn_dp = getattr(controller, "dp_rank", 0)
    return dp, attn_dp or 0, connector.tp_rank


def _wrap_hicache_extend(original):
    @wraps(original)
    def prepare_for_extend(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        controller = getattr(
            getattr(self, "tree_cache", None), "cache_controller", None
        )
        connector = _get_ucm_connector(controller)
        if connector is None or not _should_log_cache_match(controller, connector):
            return result
        ranks = _hicache_log_ranks(controller, connector)
        for req in getattr(self, "reqs", ()):
            # After prefetch, HiCache splits the usable prefix into three tiers.
            if not getattr(req, "_cache_breakdown_computed", True):
                continue
            try:
                _log_cache_match(
                    req,
                    ranks,
                    req.cached_tokens_device,
                    req.cached_tokens_storage,
                    req.cached_tokens_host,
                )
            except (AttributeError, TypeError):
                logger.warning_once(
                    "HiCache cache breakdown unavailable, skipping match log."
                )
        return result

    return prepare_for_extend


def _log_lookup_skip(controller, rid, reason):
    connector = _get_ucm_connector(controller)
    if connector is None:
        return
    logger.info(
        "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] [CacheLookup] "
        "request_id=%s skipped=True reason=%s "
        "prefetch_tokens_occupied=%s prefetch_capacity_limit=%s",
        *_hicache_log_ranks(controller, connector),
        rid,
        reason,
        getattr(controller, "prefetch_tokens_occupied", None),
        getattr(controller, "prefetch_capacity_limit", None),
    )


def _wrap_prefetch_limit(original, lookup_request):
    @wraps(original)
    def rate_limited(self):
        limited = original(self)
        req = lookup_request.get()
        # Buffer mode checks capacity after lookup and can park a known hit.
        if limited and req is not None and self.host_memory_mode != "buffer_only":
            _log_lookup_skip(self, req.rid, "rate_limited")
        return limited

    return rate_limited


def _wrap_lookup_sync(original):
    @wraps(original)
    def sync(self, operation, *args, **kwargs):
        # Even a skipped query participates in the rank collective. A real
        # zero-hit query or a failed query must not be classified as skipped.
        skipped = not getattr(operation, "_ucm_lookup_started", False)
        result = original(self, operation, *args, **kwargs)
        if skipped and _get_ucm_connector(self) is not None:
            if operation.is_terminated():
                _log_lookup_skip(self, operation.request_id, "terminated_before_lookup")
            elif self.storage_stop_event.is_set():
                _log_lookup_skip(self, operation.request_id, "storage_stopped")
        return result

    return sync


def _wrap_hicache_prefetch(original, method, release):
    is_lookup = method == "_storage_hit_query"
    event = "[CacheLookup] lookup_failed" if is_lookup else "[CacheLoad] load_failed"

    @wraps(original)
    def prefetch(self, operation, *args, **kwargs):
        connector = _get_ucm_connector(self)
        if connector is None:
            return original(self, operation, *args, **kwargs)
        if is_lookup:
            operation._ucm_lookup_started = True
        dp, attn_dp, tp = _hicache_log_ranks(self, connector)
        rid = getattr(operation, "request_id", None)
        ranks = f"[dp_rank={dp} attn_dp_rank={attn_dp} tp_rank={tp}]"
        prefix = f"{ranks} {event} request_id={rid}"
        # In 0.5.21 only the PP query worker catches and logs these errors.
        controller_logs_traceback = release >= (0, 5, 22) or (
            release == (0, 5, 21) and kwargs.get("pp_rank") is not None
        )
        token = connector.request_log_context.set((prefix, controller_logs_traceback))
        try:
            result = original(self, operation, *args, **kwargs)
        finally:
            connector.request_log_context.reset(token)
        if not is_lookup:
            return result

        # Local prefix before rank synchronization and prefetch admission.
        try:
            _, hit_tokens = result
        except (AttributeError, TypeError, ValueError):
            logger.warning_once(
                "HiCache lookup fields unavailable, skipping lookup log."
            )
            return result
        source = _hicache_lookup_source(self, operation)
        tiers = getattr(source, "_ucm_lookup_tiers", None)
        if tiers is None:
            device = host = total_hit_tokens = "unknown"
        else:
            device, host = tiers
            total_hit_tokens = device + host + hit_tokens
        logger.info(
            "%s [CacheLookup] request_id=%s total_tokens=%s total_hit_tokens=%s "
            "hit_hbm_tokens=%s hit_external_tokens=%d hit_host_tokens=%s "
            "assume_stored=%s",
            ranks,
            rid,
            getattr(source, "_ucm_total_tokens", "unknown"),
            total_hit_tokens,
            device,
            hit_tokens,
            host,
            getattr(operation, "assume_stored", False),
        )
        return result

    return prefetch


def install_hicache_logging(version: str) -> None:
    from contextvars import ContextVar

    lookup_request = ContextVar("ucm_hicache_lookup_request", default=None)
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    release = tuple(map(int, match.groups())) if match else ()

    def patch(cls, method):
        # Inherited methods are already wrapped on the base controller.
        original = vars(cls).get(method)
        if original is None or getattr(original, "_ucm_hicache_logging", False):
            return
        if method == "_prefetch_kvcache":
            wrapped = _wrap_hicache_request(original, lookup_request)
        elif method == "prefetch_rate_limited":
            wrapped = _wrap_prefetch_limit(original, lookup_request)
        elif method == "_sync_prefetch_hit_query":
            wrapped = _wrap_lookup_sync(original)
        elif method == "__init__":
            wrapped = _wrap_hicache_operation_init(original, lookup_request)
        elif method == "prepare_for_extend":
            wrapped = _wrap_hicache_extend(original)
        else:
            wrapped = _wrap_hicache_prefetch(original, method, release)
        wrapped._ucm_hicache_logging = True
        setattr(cls, method, wrapped)

    def on_import(module):
        try:
            scheduler = getattr(module, "Scheduler", None)
            if scheduler is not None:
                patch(scheduler, "_prefetch_kvcache")
            elif getattr(module, "PrefetchOperation", None) is not None:
                register_post_import_hook(on_import, "sglang.srt.managers.scheduler")
            for name in ("PrefetchOperation", "PPPrefetchTicket"):
                cls = getattr(module, name, None)
                if cls is not None:
                    patch(cls, "__init__")
            for name in ("HiCacheController", "HybridCacheController"):
                cls = getattr(module, name, None)
                if cls is not None:
                    if name == "HiCacheController":
                        patch(cls, "prefetch_rate_limited")
                    patch(cls, "_sync_prefetch_hit_query")
                    patch(cls, "_storage_hit_query")
                    patch(cls, "_page_transfer")
            batch = getattr(module, "ScheduleBatch", None)
            if batch is not None:
                patch(batch, "prepare_for_extend")
        except Exception:
            logger.exception(
                "Failed to install UCM HiCache logging in %s; continuing.",
                module.__name__,
            )

    # The opt-in entry point may run before the scheduler is imported.
    for path in (
        "sglang.srt.managers.schedule_batch",
        "sglang.srt.managers.cache_controller",
        "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller",
    ):
        register_post_import_hook(on_import, path)
