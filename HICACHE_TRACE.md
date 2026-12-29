# HiCache backup diagnostics / 备份诊断

Base / 基线: upstream/0.11.0-release, 849a4285.

Enable before starting the SGLang server / 启动服务前设置:

```bash
export ENABLE_UCM_PATCH=1
export UCM_HICACHE_TRACE=1
```

Use the UCM Python package from this checkout. Keep the existing model, storage
and write policy configuration. Set UCM_HICACHE_TRACE=0 to disable tracing.
使用本目录的 UCM Python 代码，保留原有模型、存储和写策略配置。设为 0 关闭。

Collect all ranks' logs from before warmup until after the test and backup queue
drain. Search for `[HiCacheTrace]`; records are JSON. Tracing logs every page key
in groups of 64, but never token contents or KV bytes. This increases log volume
and can affect timing; use for diagnosis, not performance measurement.
收集所有 rank 从预埋前到测试后、备份队列处理完毕的日志。日志按每组 64 个记录
完整页 key，不记录 token 内容或 KV 数据。日志量及耗时会增加，不用于性能测量。

## L3 lookup / L3 查询

`ENABLE_UCM_PATCH=1` enables the following INFO log even when
`UCM_HICACHE_TRACE=0`. Each successful HiCache query on a UCM backend logs
one line per querying rank, including misses and retries.
只需启用 `ENABLE_UCM_PATCH=1`。使用 UCM 后端时，每个执行查询的 rank 每次正常返回
都会记录一条 INFO 日志，包括零命中和重试。

```text
[dp_rank=0 attn_dp_rank=0 tp_rank=0] [CacheLookup] request_id=r1 query_tokens=4096 hit_tokens=2048 pp_rank=0 attn_cp_rank=0 assume_stored=False
```

`query_tokens` measures the requested prefetch span. `hit_tokens` counts the
local matching prefix before rank synchronization. With `assume_stored=True`,
HiCache reused a prior result without querying storage again. Compare ranks
individually and correlate with `[CacheMatch]` by `request_id` for final reuse.
For replicated MLA KV, check TP rank 0 because other ranks may skip the KV lookup.
`query_tokens` 是本次预取的 token 数，`hit_tokens` 是跨 rank 同步前的本地命中前缀长度。
`assume_stored=True` 表示沿用已有结果，本次未重新查询存储。逐个比较各 rank 的结果，
不要累加。按 `request_id` 对照 `[CacheMatch]` 查看最终复用量。对于多卡复制的 MLA KV，
重点看 TP rank 0，其他 rank 可能跳过 KV 查询。

## Interpretation / 判读

- `hook`: installed hooks; missing or inherited methods are explicitly reported.
  Check these before interpreting an absent event. SGLang versions differ.
  启动时核实挂钩覆盖；不存在或继承的方法会标出，不能把没有日志直接当成没有备份。
- `(pid, call)` identifies an invocation; `parent` connects synchronous nested
  calls. `node_id` and `operation_id` connect the scheduler and background stages.
  request_id appears where the API supplies it; node sharing prevents assuming
  a one-to-one request-to-backup relationship.
  用 pid/call 和 parent 关联调用，用节点及操作 ID 关联后台任务。共享节点不等于独占请求。
- `_execute_kv_backup` ending with `result=null` means no host allocation was
  returned; compare requested device count, host availability and evict_host.
  此处返回 null 表示未拿到 host 分配结果，结合淘汰返回值判断空间不足。
- `write_storage` end result is the queued operation ID, NOT persistence success.
  `_page_backup` end reports completed_tokens. `_finish_backup_ack` reports
  requested_tokens and agreed_tokens when supported by the installed version.
  入队返回操作 ID 不代表落盘；后台完成数及回执约定完成数才是证据。
- `batch_set_v1` end reports successful pages after the connector's store wait.
  `batch_io_v2` reports per-pool booleans. A logical-anchor/replicated rank may
  deliberately skip physical IO; assess the actual writer rank and pool.
  dump 返回成功按 store.wait 的语义解释；逻辑锚点和复制数据的非写入 rank 可能跳过物理 IO。
- Compare dump and lookup `keys`, rank, and config_suffix. `batch_exists` returns
  continuous hit pages; `_storage_hit_query` returns local hit tokens before
  subsequent rank synchronization. Final reuse remains the existing CacheMatch.
  对比写入与查询 key 和分片配置；查询结果不等于最终接纳复用数。

This trace does not certify crash durability or that every generated token must
be stored: only eligible full cache pages can be compared. No behavior, retries,
allocation, eviction, or write policy is changed.
日志不能证明掉电持久性，也不能要求每个生成 token 都有存储；应对比符合缓存条件的完整页。
本改动不改变分配、淘汰、写策略或重试行为。
