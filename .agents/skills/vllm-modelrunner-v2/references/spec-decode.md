# Pluggable speculative decoding (`spec_decode/`)

Scope: 64 files in `vllm/v1/worker/gpu/spec_decode/` covering 5 paradigms across
16 implementation subdirectories plus core modules (`speculator_config.py`,
`speculator.py`, `rejection_sampler.py`, `rejection_sampler_utils.py`, `fly.py`,
`draft_logits.py`, `utils.py`, `adaptive_verification.py`,
`acceptance_estimator.py`, `extract_hidden_states.py`,
`extract_hidden_states_config.py`).

## Boundaries and state ownership

- **Strict isolation**: Instantiated exclusively on `is_last_pp_rank`. Zero
  algorithm-name branches in `model_runner.py`. Exactly **7 functional
  `isinstance(..., DraftModelSpeculator)` sites (8 checks)** are allowed in
  `model_runner.py`: loading, `BatchSharder`, `get_draft_model()`, draft-layer
  `dcp_sharded` override, KV layer grouping & `no_attn_metadata`, draft
  attention binding, and `prepare_propose()`.
- **Forbidden**: Mismatched inheritance (`RejectionSampler(Sampler)`,
  `StandaloneAR(TargetDependentAR)`), out-of-kernel gathering of vocab-sized
  `draft_logits`, and instantiation on non-last PP ranks.
- **Ownership**: `DraftModelSpeculator` owns the draft model, draft
  `InputBuffers`, `draft_tokens`, `max_model_len_gpu`, dedicated CG manager,
  `DraftLogitsCache`, and `OnlineAcceptanceEstimator`. Physical KV pools and
  `BlockTables` are shared with the target, with draft layers tagged
  `is_draft_layer=True` (Gemma4 Q-only physical alias exception) and logical
  metadata isolated.

## Capability over identity, Import-Light, and `draft_context()`

- **Import-Light config & 4-level resolution**: Per-subdir `config.py` must
  never import execution classes—declare `speculator_class` as a string path.
  Resolution order: `register_speculative_method()` (cannot override built-ins)
  -> 11 built-in methods/model families -> 5 checkpoint auto-detectors ->
  `specialize()`.
- **Capability queries only**: Callers inspect semantic capability properties on
  `SpeculatorConfig` (`uses_target_hidden_states`,
  `uses_separate_workspace_lane`, `prefer_dense_token_history`,
  `parallel_drafting`, `projects_context_kv`, `proposes_draft_tokens`,
  `uses_aux_hidden_states`); never leak internal draft implementation details
  such as quantization.
- **Base classes & `draft_context()`**: Retrieval speculators inherit
  `BaseSpeculator` (`prefer_dense_token_history=True`; `suffix` inserts
  deterministically in `on_requests_finished` via `sorted(...)` to avoid TP
  comms). AR models share sibling base `AutoRegressiveSpeculator`. Draft
  loading, CG capture, and forward MUST run inside `draft_context()`
  (`single_pp_stage` + optional separate workspace lane). `prepare_propose()`
  executes strictly in order: `observe_verification()` ->
  `prepare_watermarking()` -> `draft_logits.assign()`.

## Rejection verification, FLy, async transfer, and adaptive verification

- **Rejection sampling (`rejection_sampler.py`, `rejection_sampler_utils.py`, `fly.py`)**:
  `RejectionSampler` composes `Sampler` and keeps Triton launchers as stateless
  module-level functions. Call `gather_draft_sampled` first to mask unfinished
  prefill placeholders to `-1`; chunk on request boundaries by
  `MAX_CHUNK_BYTES = 1 GiB` (single chunk forced under adaptive verification);
  index `draft_logits` in-kernel via `idx_mapping` (compatible with Block
  Verification and `FLy` entropy gating).
- **Async draft token return**: `DraftTokensHandler` returns `[-1] * width`
  zero-copy when structured outputs are absent; when structured outputs are
  active, transfer via auxiliary-stream async D2H with deferred sync (never
  main-thread `synchronize()`).
- **Lossless adaptive verification (`acceptance_estimator.py`, `adaptive_verification.py`)**:
  `OnlineAcceptanceEstimator` uses feature `logit(max q)` computed strictly from
  draft distributions (independent of target sampling, guaranteeing exact
  losslessness) with all-GPU arrowhead-matrix Newton-IRLS converging every 100
  steps with zero comms. `AdaptiveVerificationManager.reallocate_drafts()`
  (invoked from `GPUModelRunner.prepare_inputs()`) launches
  `_assign_draft_token_budget_kernel` for IEEE-754 bitcast-`int32`
  order-preserving binary-search quota allocation and in-place recomputation of
  `cu_num_logits` / `query_start_loc`.

## Five paradigms across 16 implementation directories

| Paradigm | Base Class & Directories | Key Invariants |
| :--- | :--- | :--- |
| **A. Model-free GPU retrieval** | `BaseSpeculator`: `ngram`, `suffix` | `prefer_dense_token_history=True` keeps `all_token_ids` in HBM; no weights/KV/CG; deterministic `sorted` insertion in `suffix`. |
| **B. Single-model AR** | `AutoRegressiveSpeculator` (`autoregressive`): `standalone_ar`, `target_dependent_ar`, `eagle`, `mtp`, `gemma4` | Fused multi-step FULL CG (`_fused_multi_step_decode`); `TargetDependentAR` step 0 reuses target `attn_metadata`/`slot_mappings`; `Gemma4` Q-only physical KV alias. |
| **C. Multi-module chained MTP** | `DraftModelSpeculator`: `multi_module_mtp` | Selected via `MTPSpeculatorConfig.specialize()`; chains K modules in one `propose()`, right-aligned refill window `cached_draft_*` + `pad_trailing_draft_slots`. |
| **D. Parallel diffusion / semi-AR** | `DraftModelSpeculator`: `dflash`, `dflash2`, `dspine`, `lilicorr`, `dspark`, `xpress`, `dfly` | `parallel_drafting=True`, `projects_context_kv=True`; `DFlashCudaGraphManager` captures context KV projection + non-causal block forward + sampling; `DSpark` separate workspace lane; `XPress` in-graph K-round Jacobi. |
| **E. Hidden-state extraction** | `ExtractHiddenStatesSpeculator(DraftModelSpeculator)` (`extract_hidden_states.py`) | `proposes_draft_tokens=False`, `uses_aux_hidden_states=True`; writes multi-layer target hidden states to KV cache for offline training. |

## Cross-module contract (`Runner <-> Speculator`)

- Step-end order is immutable: `sample` -> `AsyncOutput` (start D2H) -> optional
  `model_state.gather_mm_embeddings(..., draft_lookahead=1)` ->
  `postprocess_sampled` -> `prepare_propose` + `propose` ->
  `kv_connector.finalize_step`.
