# Connectors, LoRA, structured outputs, and logits metrics

Scope: `vllm/v1/worker/gpu/kv_connector.py`,
`vllm/v1/worker/gpu/ec_connector.py`, `vllm/v1/worker/gpu/lora_utils.py`,
`vllm/v1/worker/gpu/structured_outputs.py`, and
`vllm/v1/worker/gpu/metrics/logits.py`.

## Responsibilities, boundaries, and state ownership

- **Boundaries**: `ActiveKVConnector` must remain 100% backend-agnostic—forbid
  type checks or custom hooks for NIXL, Mooncake, HiSparse, LMCache, or any
  specific backend. `StructuredOutputsWorker` neither compiles grammar FSMs nor
  computes variable-length mappings on CPU. `metrics/logits.py` is strictly
  read-only and zero-allocation.
- **Ownership**:
  - `ActiveKVConnector` owns the background polling lock and `taker` queue.
  - `ActiveECConnector` shares the `EncoderCache.encoder_outputs` reference.
  - `LoraState` owns CPU `lora_ids` / `lora_requests` (weights and Punica live
    in `LoRAModelRunnerMixin`; multimodal LoRA lives in `mm/lora.py`).
  - `StructuredOutputsWorker` owns pre-allocated static `logits_indices` /
    `grammar_bitmask` buffers and its dedicated `copy_stream`.

## Module invariants

- **KV connector (`kv_connector.py`)**:
  - Every backend integrates strictly through `build_connector_meta` behind the
    monomorphic `NO_OP_*` null-object facade.
  - `has_sync_kv_loads=True` executes synchronous KV loading in `pre_forward`;
    asynchronous loads defer to `post_forward`.
  - When speculative decoding is active, `defer_finalize=True` moves
    `wait_for_save` and `clear_connector_metadata` into `finalize_step()` after
    `speculator.propose()`.
  - `taker` enforces causal attribution (`<= taker`); on synchronization
    failure, anchor `first_taker` so later outputs cannot overtake failed steps.
  - `set_disabled(True)` clears the global `_KV_CONNECTOR_AGENT` and emits no
    `taker`. Zero-token steps call `no_forward()` to avoid transfer starvation.
    Background polling (`0.4 ms` interval / `1.0 s` window) runs only for
    `pp_size == 1` non-pooling workers.
- **EC connector (`ec_connector.py`)**:
  - Active only on the first PP rank for non-encoder-decoder models.
  - `maybe_get_output()` is an RAII context wrapping `prepare_inputs_embeds()`:
    on exit it automatically calls `save_caches()` for keys added to
    `encoder_cache`, and in `finally` it unconditionally collects
    `ECConnectorOutput` and clears connector metadata.
  - Non-last PP ranks must propagate `ECConnectorOutput` via
    `ExecuteModelState`.
- **LoRA (`lora_utils.py`)**:
  - Mixed batches (requests with and without LoRA) add `+1` to the LoRA
    dispatch count.
  - Repeat `prompt_lora_mapping` by `np.diff(cu_num_logits_np)` to align
    multi-row speculative `lm_head` outputs.
  - Capture-hook dummy length distribution must match `InputBatch.make_dummy`.
  - Currently mutually exclusive with PCP.
- **Structured outputs & metrics (`structured_outputs.py`, `metrics/logits.py`)**:
  - Instantiate `StructuredOutputsWorker` only when
    `is_last_pp_rank and not is_pooling_model`; guard execution with
    `logits.shape[0] > 0`.
  - Auxiliary `copy_stream` writes pre-allocated static buffers with symmetric
    fences: `current_stream.wait_stream(copy_stream)` before the bitmask kernel
    and `copy_stream.wait_stream(current_stream)` after it.
  - The Triton kernel uses fixed `mask_stride = decode_query_len` and reads GPU
    `cu_num_logits` to verify `position_idx < num_req_logits`.
  - `get_num_nans` runs a single-pass `BLOCK_SIZE=8192` kernel returning
    `int32[num_reqs]`.

## Cross-module contracts

- **`KV / EC Connector <-> AsyncOutput`**: Dual `NO_OP_*` facades keep the main
  loop branch-free; `ActiveKVConnector` preserves causal order via `taker` /
  `first_taker`; `ActiveECConnector` uses entry/exit `encoder_cache` key diffs
  for automatic RAII offload and cleanup.
- **`StructuredOutputs <-> Sampler <-> RejectionSampler`**:
  `StructuredOutputsWorker` masks `logits` in place prior to sampling using GPU
  `cu_num_logits` as source of truth; `LogitBiasState` (`restore_when_all_masked`)
  prevents all-`-inf` deadlocks downstream.
