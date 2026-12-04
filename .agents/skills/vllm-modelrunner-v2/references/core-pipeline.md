# Core pipeline, states, buffers, block tables, attention, and async output

Scope: `vllm/v1/worker/gpu_worker.py`, `vllm/v1/worker/gpu/model_runner.py`, `vllm/v1/worker/gpu/states.py`,
`vllm/v1/worker/gpu/input_batch.py`, `vllm/v1/worker/gpu/buffer_utils.py`, `vllm/v1/worker/gpu/block_table.py`,
`vllm/v1/worker/gpu/attn_utils.py`, `vllm/v1/worker/gpu/async_utils.py`, `vllm/v1/worker/gpu/shutdown.py`,
and `vllm/utils/gpu_sync_debug.py`.

## Host worker and minimal orchestrator (`gpu_worker.py`, `model_runner.py`)

- **Responsibilities & boundaries**: `Worker` manages distributed groups, CuMem pools (`weights`, `kv_cache`,
  `runtime`, `workspace`), sleep/reload (`WeightTransferEngine`), mainline PP P2P (`isend/irecv`, `PPTransport`,
  `AsyncIntermediateTensors`), Profiler, and `@with_gpu_sync_check`; `Worker` never touches slots, batches,
  attention, or sampling. `GPUModelRunner` handles only generic two-phase orchestration (`execute_model` ->
  `sample_tokens` / `pool`); forbid new `*Mixin` classes (only existing `LoRAModelRunnerMixin`), model/algorithm
  branches, private feature fields, and lengthy feature comments.
- **State ownership**: `Worker` owns distributed context, CuMem pools, PP transport handles, and Profiler.
  `GPUModelRunner` owns `ExecuteModelState`, `decode_query_len`, non-first-PP persistent `intermediate_tensors`,
  `output_copy_stream` / `main_stream`, dynamic `dp_size` / `dp_rank` properties (never cache—needed for Elastic
  EP), and `draft_context()`.
- **Startup order**: `load_model` -> `determine_available_memory` -> `get_kv_cache_layer_configs` /
  `update_max_model_len` -> `initialize_from_config` -> `compile_or_warm_up_model` -> `enable_gpu_sync_check()`.
  GPU runners require Triton (non-Triton hardware implements an independent runner).
- **Init & step-start order**: Call `set_default_max_concurrency(vllm_config.max_concurrent_batches)` before
  constructing any `UvaBufferPool`. Step-start executes 6 serial steps strictly in order:
  `update_pp_decode_requests` -> `finish_requests` -> `free_states` -> `add_requests` -> `update_requests` ->
  `block_tables.apply_staged_writes`.
- **Shutdown order**: `Worker.shutdown()` calls `model_runner.shutdown()` before
  `CuMemAllocator.release_pools()`. Inside `model_runner.shutdown()`, call `eplb_state.stop_async_loop()`
  BEFORE `torch.accelerator.synchronize()`, unload graphs, and call `free_before_shutdown` before deleting
  `model` and running `gc.collect()`.
- **Sorting, reclamation & exceptions**: `sort_batch_req_ids()` orders verification/decode -> `short_extend` ->
  prefill. `_remove_request` runs `model_state.remove_request` before `req_states.remove_request`.
  `finish_requests` notifies `pooling_runner`/`speculator` only for `finished_req_ids`, then frees
  `sorted(finished | preempted)` so TP `free_indices` stay identical. `sample_tokens()`/`pool()` clear
  `execute_model_state` on entry and return `None` if already `None` (letting `EngineCore` rethrow). Pooling
  invokes `pool()` inline at the end of `Worker.execute_model()`.
- **PP rank split**: First PP owns `EncoderCache`/`ECConnector`; last PP owns `Sampler`, `RejectionSampler`,
  `Speculator`, `PromptLogprobsWorker`, `StructuredOutputsWorker`, and `PoolingRunner`.

| Step Phase | Strict Non-Reversible Execution Order |
| :--- | :--- |
| **`execute_model()`** | 6-step state update -> `gather_batch_req_state` (sort) -> `dispatch_cg_and_sync_dp` -> Triton input/block-table/slot kernels -> `preprocess_state` -> LoRA/DCP/DBO/PCP -> `ec_connector(prepare_inputs_embeds)` -> `prepare_inputs` -> `kv_connector.pre_forward` -> Forward -> stash `ExecuteModelState` |
| **`sample_tokens()`** | Clear `execute_model_state` -> optional PCP `restore_for_sampling` -> `compute_logits` (+ `BatchSharder`) -> `StructuredOutputsWorker` -> `Sampler`/`RejectionSampler` (+ `get_num_nans`) -> optional PP broadcast -> **construct `AsyncOutput` to start `copy_stream` D2H first** -> `kv_connector.post_forward(defer_finalize=has_spec)` -> optional `model_state.gather_mm_embeddings(..., draft_lookahead=1)` -> `postprocess_sampled` -> `speculator.propose` (+ PCP/PP sync) -> `kv_connector.finalize_step` -> `@step_eplb_after` |

## Core states, buffers, block tables, attention, and async output

- **`buffer_utils.py`**: `UvaBufferPool` rotates across `max_concurrency` slots with in-place power-of-2 growth
  (enhance in place; forbid parallel variants like `GrowableUvaBufferPool`); callers ensure GPU readers retire
  before slot reuse. `StagedWriteTensor.stage_write` holds zero-copy views of 1D `ndarray`/`array` (never mutate
  before `apply_write()`). `FusedStagedWriter` is `int32`-only. NVIDIA CC falls back to `NonUvaBuffer`.
- **`states.py`**: `RequestState` owns `req_id <-> req_idx`, `free_indices`, and minimal shared tensors
  (`all_token_ids`, `prompt_len`, `prefill_len`, `total_len`, `num_computed_tokens` + `num_computed_tokens_np`
  optimistic upper bound, `num_computed_prefill_tokens`, `last_sampled_tokens`, `max_seq_len`, `draft_tokens`,
  `next_prefill_tokens`). Forbid derived or feature-private fields. Invariants: `prefill_len >= prompt_len`;
  never treat `num_computed_tokens_np` as exact GPU length; `all_token_ids` defaults to `uva_instead_of_gpu=True`
  (`use_dense_all_token_ids=True` for retrieval speculators); `remove_request()` does not clear slots, so
  `add_request()` overwrites consumed fields and pairs with `apply_staged_writes()`.
- **`input_batch.py`**: `InputBuffers` owns fixed-address forward buffers written in place for FULL CG stability
  (forbid ubatch, Mamba, Encoder-Only, or single-model state). Contains 7 generic Triton kernels:
  `_prepare_prefill_inputs_kernel`, `_prepare_pos_seq_lens_kernel`, `_combine_sampled_and_draft_tokens_kernel`,
  `_get_num_sampled_and_rejected_kernel`, `_post_update_kernel`, `_post_update_num_computed_tokens_kernel`, and
  `_expand_idx_mapping_kernel`. `prepare_pos_seq_lens` uses `(num_reqs + 1,)` trailing CTA to zero padded
  `seq_lens`; `num_new_sampled_tokens in {0, 1}` and `num_scheduled_tokens >= num_logits`; `post_update`
  silently skips `idx_mapping == -1`.
- **`block_table.py`**: Owns persistent `block_tables`, `FusedStagedWriter`, `input_block_tables`,
  `slot_mappings`, `uint64` pointer tables, and `_num_dirty_rows`; never allocates/zeroes physical blocks or
  handles CoW. Block `0` is reserved Null Block. `data_ptr()` tables require `uint64`. `slot_mappings` aligns
  rows to 16x`int64` (128B), uses `+1` CTA for `PAD_SLOT_ID (-1)`, and emits `-1` for `idx_mapping == -1`, Mamba
  `slot_mapping_enabled=False`, and non-local DCP tokens. Gather clears dirty rows and masks out-of-window SWA
  blocks when `cp_size == 1` to prevent NaN.
- **`attn_utils.py`**: Owns `AttentionGroup`, `FastPrefillHelper`, and one shared `attn_backend_workspace`
  across KV groups and ubatches (relies on single-stream serial launch). `init_attn_backend` must precede
  `init_kv_cache`. Disable `FastPrefillHelper` when there is no prefill, under `FULL` CG, DBO, or active LoRA.
  Homogeneous Mamba groups reuse metadata.
- **`async_utils.py` & `shutdown.py`**: `output_copy_stream` must NEVER launch compute kernels (`query_fault()`
  stays on `main_stream`). `AsyncOutput`/`AsyncPoolingOutput` retain source tensors during D2H and use
  per-instance `torch.Event(blocking=True)` to avoid multi-GPU spin-wait. `get_output()` is single-use and runs
  KV result collection plus NaN/EP fault checks in `finally`.

## Cross-module contracts (`Scheduler <-> Runner` & `AsyncOutput`)

- `SchedulerOutput` transmits incremental deltas only; `EngineCore` must not dispatch the next deferred
  `execute_model()` until the prior `sample_tokens()` completes.
- `AsyncOutput.get_output()` is consumed once; exception paths rescue KV connector state via
  `get_kv_connector_output()`.
