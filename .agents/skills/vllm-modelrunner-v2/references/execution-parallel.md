# Execution modes, warmup, and distributed parallelism

Scope: `vllm/v1/worker/gpu/cudagraph_utils.py`, `vllm/v1/worker/gpu/warmup.py`,
`vllm/v1/worker/gpu/ubatch_utils.py`, `vllm/v1/worker/gpu/dp_utils.py`, `vllm/v1/worker/gpu/pp_utils.py`,
`vllm/v1/worker/gpu/cp_utils.py`, `vllm/v1/worker/gpu/pcp_manager.py`, and `vllm/v1/worker/gpu/eplb_utils.py`.

## CUDAGraph, warmup, and DBO ubatching

- **Boundaries & ownership**: `cudagraph_utils` never couples to `SchedulerOutput` or cross-DP negotiation
  (`dp_utils`). Ubatch static buffers never enter `InputBuffers`; child ubatch `InputBatch` never flows to
  sampling or speculators. `CudaGraphManager` owns `graphs`, pre-expanded lookup tables (`_decode_descs`,
  `_candidates`, `_lora_dispatch_map`), and `capture_stream`; `ModelCudaGraphManager` owns persistent FULL CG
  outputs (`hidden_states`, `aux_hidden_states`, `intermediate_tensors`); `warmup.py` is stateless;
  `UBatchRunner` owns per-ubatch static buffers, `comm_stream`/`capture_stream`, `ready_barrier`, and
  `sm_control`.
- **Dispatch, explicit contracts & capture order**: Immutable `BatchExecutionDescriptor` unifies capture and
  O(1) dispatch. `CudaGraphManager` dispatch/capture APIs require explicit no-default `num_active_loras: int`
  (just as `BlockTables.gather_block_tables` requires explicit `num_reqs_padded: int`). Capture strictly
  `PIECEWISE` (`for_capture=False`) first, then `FULL` (`for_capture=True`), descending by `num_tokens` within
  each mode.
- **Graph safety, workspace & memory profiling**: Fence offloader streams around `FULL` capture/replay
  (`sync_prev_onload`, `join_after_forward`); use `set_dcp_capture_context` with null blocks for DCP FULL
  capture; call `lock_workspace()` post-capture and `release_graphs()` before Elastic EP reallocation.
  `profile_cudagraph_memory()` captures the 2 largest FULL graphs in a temporary `throwaway_pool`, extrapolates
  `first + (N - 1) * max(second, 1 MiB)`, tears down in `finally`, and never replays profiled graphs.
- **Black-box warmup (`warmup.py`)**: `warmup_kernels()` runs before `capture_model()` inside `eplb.suppress()`,
  driving `worker.execute_model`/`sample_tokens` with identical step counts across all PP ranks. Because outputs
  are discarded, `_run_step()` calls `torch.accelerator.synchronize()` for `UvaBufferPool` safety. Synthetic
  block IDs start at `1` (preserving null block `0`), `kv_connector` is disabled during warmup, and `finally`
  releases synthetic requests and resets the speculator. `run_kv_cache_sizing_warmup()` measures
  `ExtensibleKVCache` peak memory.
- **DBO two-phase capture (`ubatch_utils.py`)**: Supports `FULL` CG or eager only (forbids `PIECEWISE`).
  `create_ubatch_slices` splits multi-token uniform decode on request boundaries (clamping tail ubatch
  `request_slice.start` to `num_reqs - 1`); all DP ranks use identical split parameters.
  `begin_capturable_run()` parks worker threads and warms cuBLAS/hipBLASLt outside capture, returning `finish()`
  to release `cpu_wait_event.set()` and merge inside capture; failures call `abort_pending_run()`.

## Distributed parallelism and EPLB

- **Boundaries & ownership**: `dp_utils` accepts neither `UBatchRunner` nor full `VllmConfig`; `PPHandler` does
  not manage mainline P2P and non-last PP ranks never sample; PCP never samples or broadcasts PP on
  `_local_batch`; `EPLBController` never mutates runner privates or adds a Mixin. `dp_utils`/`cp_utils` are
  stateless; `PPHandler` owns `broadcast_stream`, sibling group `pp_broadcast`, `PendingRecv` FIFO `queue`, and
  `req_idx_gen_np`; `PCPManager` owns 2x-capacity `_input_buffers`, `_local_block_tables`, and
  `_gathered_kv_write_mask`; `EPLBController` owns `EplbState` and `suppress()`.
- **`dp_utils.py`**: `sync_cudagraph_and_dp_padding` uses one `(7, dp_size)` CPU `int32` `all_reduce_` taking
  only `allow_ubatching: bool` and `ParallelConfig`. `DPSyncState` must be bit-identical across all ranks
  (forbid per-rank fields such as `num_active_loras`). If any rank selects `NONE`, every rank (including
  speculators reusing consensus) runs eager. Fault handling runs a TP CPU barrier before excluding
  `dead_dp_ranks`.
- **`pp_utils.py`**: Non-last ranks consume from a FIFO of depth `pp_world_size` (`1` on non-ubatched XPU).
  `broadcast`/`receive` masks, `_sample_len`, and `recv_drafts` must be strictly symmetric across ranks;
  cross-stream tensors require `record_stream`. Pack `(num_sampled, num_rejected)` in one `stack` transfer and
  check receiver `req_idx_gen_np` generation counters (marking `-1` on mismatch) to prevent ABA. Transmit only
  unpadded `[:num_tokens]` across stages.
- **`cp_utils.py`**: Computes per-rank local lengths zero-sync with zeroed tails; `cp_local_slot()` folds
  `CP_SIZE`/`CP_INTERLEAVE` at compile time and returns `PAD_SLOT_ID` for non-local tokens.
- **`pcp_manager.py`**: Injected via class parameter `cls=PCPManager` (never a string registry);
  `validate_config()` enforces MLA-only, forbids LoRA and encoder-decoder, and requires `separate_routine()` for
  FULL CG. After DualChunkSwap partitioning, duplicated rows write KV only on rank 0 (other ranks emit
  `PAD_SLOT_ID`). `partition_batch` must gather GPU-materialized `positions`; FULL CG forbids prefill; restore
  `_global_batch` before sampling or non-last PP broadcast, and call `sync_drafts()` from rank 0 after drafting.
- **`eplb_utils.py`**: Decorate `_dummy_run`, `sample_tokens`, and `pool` with `@step_eplb_after`. `suppress()`
  performs dual-layer suppression (Python flag + zeroing GPU `should_record_tensor`). `setup_from_mapping`
  updates `EplbState` in place (never recreate, preventing deadlock). Put Elastic EP isolation in module-level
  `eplb_utils.preserve_serving_state(model_runner)` (redirecting KV writes to null block `0`). Draft EPLB and
  Elastic EP are mutually exclusive. Shutdown stops `eplb_state.stop_async_loop()` before
  `torch.accelerator.synchronize()`.

## Cross-module contracts

- **`CUDAGraph / DBO <-> Forward`**: `BatchExecutionDescriptor` is decided before attention metadata prep;
  `model_runner.py` passes fixed-address `InputBuffers` slices explicitly; capture runs `PIECEWISE` then
  descending `FULL`; DBO parks outside capture, releases inside capture, and forbids sampling on child ubatches.
- **`DP / PP / CP / PCP <-> Global Batch`**: `DPSyncState` carries zero per-rank fields; PP transfers unpadded
  `[:num_tokens]` with auxiliary-stream FIFO + generation counters; PCP stays partitioned strictly between
  `partition_batch` and `restore_for_sampling`, keeping `_global_batch` at both ends.
