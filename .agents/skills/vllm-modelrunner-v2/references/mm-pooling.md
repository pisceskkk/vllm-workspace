# Multimodal encoding, unified RoPE, EPD, and pooling

Scope: `vllm/v1/worker/gpu/mm/encoder_cache.py`,
`vllm/v1/worker/gpu/mm/encoder_runner.py`, `vllm/v1/worker/gpu/mm/lora.py`,
`vllm/v1/worker/gpu/mm/rope.py`, `vllm/v1/worker/mm_encoder_model_runner.py`,
and `vllm/v1/worker/gpu/pool/pooling_runner.py` (composing cross-runner
`vllm/v1/pool/late_interaction_runner.py`).

## Responsibilities, boundaries, and state ownership

- **Boundaries**:
  - Cross-runner pooling logic belongs in `vllm/v1/pool/`, never duplicated into
    `vllm/v1/worker/gpu/`.
  - `PoolingRunner` is mutually exclusive with generative sampling (`sample/`)
    and never manages bidirectional attention metadata (owned by
    `EncoderOnlyModelState` in `model_states/encoder_only.py`).
  - Never place all-PP `mm_prefix_ranges` inside first-PP-only `EncoderCache`;
    it stays on `DefaultModelState`.
- **Ownership**:
  - `EncoderCache`: created only when `supports_mm_inputs and is_first_pp_rank`.
  - `EncoderRunner`: owned by `ModelState`, holding fixed-address
    `inputs_embeds`.
  - `RopeState`: owns UVA `prefill_positions` and step-level `positions`.
  - `MMEncoderModelRunner`: owns the `_input_events` semaphore ring.
  - `PoolingRunner`: created only when `is_pooling_model and is_last_pp_rank`,
    owning `pooling_params`, `pooling_states`, and `prompt_token_ids`.

## Multimodal cache, encoder runner, LoRA, and unified RoPE

- **Encoder cache & runner (`encoder_cache.py`, `encoder_runner.py`)**:
  - `EncoderCache.add_request()` shallow-copies input lists to guard against
    uniprocess mutation; `update_encoder_inputs()` uses `dataclasses.replace`.
  - Clear `encoder_outputs` after both `reload_weights()` and `profile_run()`.
  - `model_state.gather_mm_embeddings(..., draft_lookahead=1)` short-circuits
    pure-decode steps and falls back to text embeddings without raising if
    `draft_lookahead` touches an unencoded multimodal feature.
  - `get_inputs_embeds()` copies results into fixed-address `self.inputs_embeds`
    so FULL CUDAGraph input pointers remain constant.
- **Multimodal LoRA (`mm/lora.py`)**:
  - Item filtering (excluding `prompt_embeds`, empty `data`, and already-cached
    items) and ordering by `modality` MUST stay strictly isomorphic with
    `EncoderRunner`.
- **Unified multi-dimensional RoPE (`mm/rope.py`)**:
  - `RopeState` unifies M-RoPE and XD-RoPE via `num_dims`
    (`model_config.mrope_num_dims`) and permanently allocates `prefill_delta`
    (never copy-paste per-variant classes).
  - Allocate `positions` with shape `(num_dims, max_num_tokens + 1)` so token
    slices retain non-contiguous views with static strides required by
    `torch.compile`.

## EPD encoder-only runner and non-generative pooling

- **EPD encoder-only node (`mm_encoder_model_runner.py`)**:
  - Asserts `dp_size == 1` and holds no LLM, KV cache, or Sampler.
  - Because EPD has no `AsyncOutput.get_output()` synchronization barrier, it
    MUST guard `UvaBufferPool` with a blocking `torch.Event` ring of depth
    `max_concurrent_batches` (`input_tensor_semaphore()`) so host writes never
    overwrite in-flight GPU reads.
- **Non-generative pooling (`pool/pooling_runner.py` & `vllm/v1/pool/`)**:
  - Supports 5 task modes: `embed`, `classify`, `token_embed`, `token_classify`,
    and `embed&token_classify`.
  - `on_requests_finished()` releases state only for truly finished requests so
    preempted requests retain Late Interaction query caches.
  - Because pooling never produces speculative tokens, `seq_lens_cpu_upper_bound`
    is exact; CPU buffers must set `pin_memory`; sub-configurations must use
    strongly typed `LateInteractionParams` rather than `extra_kwargs`.

## Cross-module contract (`EncoderCache <-> EncoderRunner / mm_lora / DefaultModelState`)

- `EncoderCache` lives strictly on the first PP rank while all-PP
  `mm_prefix_ranges` stays on `DefaultModelState`.
- `mm/lora.py` filtering and modality sorting stay strictly isomorphic with
  `EncoderRunner`.
- `MMEncoderModelRunner` enforces `UvaBufferPool` safety via
  `input_tensor_semaphore()`.
