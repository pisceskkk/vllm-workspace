---
name: vllm-modelrunner-v2
description: Enforce vLLM ModelRunner V2 architecture boundaries, state ownership, GPU-native zero-sync invariants, and three-stage PR review gates across vllm/v1/worker/gpu/, vllm/v1/worker/gpu_worker.py, and vllm/v1/worker/mm_encoder_model_runner.py. Use when designing features, implementing GPU worker changes, or reviewing PRs—including requests such as "设计 ModelRunner V2 方案", "评审 vllm/v1/worker/gpu PR", "检查 MRV2 模块边界与编码约束", "design an MRV2 change", or "review a GPUModelRunner PR".
---

# vLLM ModelRunner V2 engineering guidelines

Scope: `vllm/v1/worker/gpu/` (122 files), `vllm/v1/worker/gpu_worker.py`, and
`vllm/v1/worker/mm_encoder_model_runner.py`.

## Progressive loading protocol

- Identify the target domain and touched paths first; load **only** the 1–2
  matching reference files from the routing table below.
- Never bulk-load all `references/*.md` files into context.
- Load [code-patterns.md](./references/code-patterns.md) **only** when writing
  or refactoring GPU hot-path, cross-stream, Triton kernel, or plugin-interface
  code.
- Load [review-gates.md](./references/review-gates.md) **only** at design
  sign-off, pre-PR self-check, or code review.

## Workflow by task phase

- **Design**: Pick the exact extension point from the routing table, load the
  1–2 matching domain references, then validate with the Design Gate in
  [review-gates.md](./references/review-gates.md).
- **Implement**: Follow the owning domain reference plus
  [code-patterns.md](./references/code-patterns.md) for hot-path, cross-stream,
  Triton, or plugin code, then run the Pre-PR Self-Check.
- **Review**: Map changed files to their domain reference(s) and check diffs
  against the Reviewer Quick-Reject Triggers in
  [review-gates.md](./references/review-gates.md).

## Core non-negotiables (G1–G10)

- **G1 Thin orchestrator & anti-sprawl**: Keep `model_runner.py` a thin
  two-phase orchestrator; sink feature state/comments into owning modules and
  cross-component helpers into `*_utils.py` functions (`TYPE_CHECKING`) instead
  of loose `*_state.py` files.
- **G2 Zero implicit GPU sync on hot path**: Forbid scalar GPU writes, `.item()`,
  `.nonzero()`, dynamic boolean indexing, unpinned async copies, unconditional
  `seq_lens_cpu`, and main-thread `synchronize()` in `execute_model` /
  `sample_tokens`; pass `@with_gpu_sync_check` cleanly.
- **G3 Cross-stream safety & single stream duty**: Never run compute kernels
  (including `.any()`) on `output_copy_stream`; write auxiliary streams to
  pre-allocated static buffers (or `record_stream`) with symmetric `wait_stream`
  fences, keep source tensors alive in `AsyncOutput`, use per-instance
  `torch.Event(blocking=True)`, and enforce causal order with `taker`.
- **G4 Full CUDAGraph first-class & explicit inputs**: Decide CG mode and
  padding via `BatchExecutionDescriptor` before attention metadata prep, and
  pass fixed-address `InputBuffers` slices explicitly to `self.model(...)`—never
  hide them in opaque wrapper objects.
- **G5 Composition, No-Op, decorators & sibling base classes**: Prefer
  composition, `NO_OP_*` null objects, `@step_eplb_after`, and orthogonal
  sibling base classes (`AutoRegressiveSpeculator`); never add new `*Mixin`
  classes to `GPUModelRunner` or force semantically mismatched inheritance.
- **G6 Polymorphism & capability queries over identity branches**: Sink model,
  speculator, and connector differences into `ModelState` subclasses,
  `SpeculatorConfig` capabilities, and `build_connector_meta`; forbid model-,
  method-, or backend-name branches in shared layers.
- **G7 GPU source of truth & native Triton**: Index large vocab tensors in-kernel
  via `idx_mapping`, read GPU `cu_num_logits`/`prefill_len`, and write native
  Triton kernels with stateless launchers; never gather `draft_logits` outside
  kernels, materialize `[B, V]` temporaries, or guess variable lengths on CPU.
- **G8 GPU-native & restrained extensibility**: Permit only high-level class
  injection (`cls=PCPManager`, `get_model_state_cls`); forbid hot-path Layer-3
  hooks, string DI registries, and non-Triton hardware subclasses of
  `GPUModelRunner`.
- **G9 Explicit contracts, narrow interfaces & Import-Light**: Pass `vllm_config`
  or minimal sub-configs (`ParallelConfig`) and layout/padding parameters
  explicitly with no hidden defaults; replace `getattr`/`extra_kwargs` with
  strong types; keep `spec_decode/*/config.py` and `sample/logits_processor/`
  top-level free of `torch`/`triton`.
- **G10 Disciplined admission, common-path first & anti-overengineering**: Only
  add features whose value outweighs complexity in a GPU-native design; early
  return with zero allocation when disabled, fast-path common cases at entry,
  precompute lookup tables at init, enhance primitives in place, and avoid scope
  creep or decode regressions.

## Change-placement and progressive routing

| Change Domain / Paths | Allowed Extension Point | Never Pollute | Read Reference |
| :--- | :--- | :--- | :--- |
| Core pipeline, states, buffers, block tables, attention, async output (`gpu_worker.py`, `model_runner.py`, `states.py`, `input_batch.py`, `buffer_utils.py`, `block_table.py`, `attn_utils.py`, `async_utils.py`, `shutdown.py`) | Enhance existing primitives in place; sink feature state out of `model_runner.py` | Parallel primitive classes (e.g. `GrowableUvaBufferPool`), `RequestState` private/derived fields, `InputBuffers`/`attn_utils` model hacks | [core-pipeline.md](./references/core-pipeline.md) |
| Model architecture, attention & forward hooks (`model_states/*`, external `get_model_state_cls()`) | New `ModelState` subclass or model-side `get_model_state_cls()`; `ModelSpecificAttnMetadata` | `model_runner.py`, `model_states/default.py`, `attn_utils.py`, `states.py`, `EncoderCache` | [model-states.md](./references/model-states.md) |
| CUDAGraph, warmup, DBO ubatching, DP/PP/DCP/PCP/EPLB (`cudagraph_utils.py`, `warmup.py`, `ubatch_utils.py`, `dp_utils.py`, `pp_utils.py`, `cp_utils.py`, `pcp_manager.py`, `eplb_utils.py`) | `BatchExecutionDescriptor`, `UBatchRunner`, `*_utils.py` helpers, `cls=PCPManager`, `@step_eplb_after` | `model_runner.py` (no Mixins), `input_batch.py` (no ubatch/local-batch state), `dp_utils.py` (no `UBatchRunner`/`VllmConfig`), loose `*_state.py` | [execution-parallel.md](./references/execution-parallel.md) |
| KV/EC connectors, LoRA, structured outputs, logits metrics (`kv_connector.py`, `ec_connector.py`, `lora_utils.py`, `structured_outputs.py`, `metrics/logits.py`) | Connector-side `build_connector_meta`, `NO_OP_*` facades, `LoraState`, `StructuredOutputsWorker` | `ActiveKVConnector` (no backend branches/hooks), `model_runner.py` main loop, `model_states/` | [connectors-extensions.md](./references/connectors-extensions.md) |
| GPU sampling, logprobs, batch sharding & logits processors (`sample/*`, `sample/logits_processor/*`) | Built-in `sample/` state in `Sampler.apply_sampling_params`; external `vllm.logits_processors` plugin | `states.py`, `structured_outputs.py`, `model_runner.py`, `[B, V]` temporaries, `.nonzero()` | [sampling.md](./references/sampling.md) |
| Speculative decoding & rejection verification (`spec_decode/*`) | New `spec_decode/{algo}/` with Import-Light `config.py` + `BaseSpeculator`/`AutoRegressiveSpeculator`/`DraftModelSpeculator` | `model_runner.py` (zero method-name branches), `sample/sampler.py`, `states.py`, out-of-kernel `draft_logits` gather | [spec-decode.md](./references/spec-decode.md) |
| Multimodal encoding, RoPE, MM LoRA, EPD & pooling (`mm/*`, `mm_encoder_model_runner.py`, `pool/pooling_runner.py`) | `mm/` helpers, `mm_encoder_model_runner.py`, `pool/pooling_runner.py` (cross-runner logic in `vllm/v1/pool/`) | `sample/`, `model_states/default.py` (bidirectional attn belongs in `EncoderOnlyModelState`), `EncoderCache` (`mm_prefix_ranges`) | [mm-pooling.md](./references/mm-pooling.md) |
| Writing hot-path GPU, cross-stream, Triton, or plugin code | Canonical DO patterns (slice `fill_`, static buffers, in-kernel `idx_mapping`, Import-Light, zero-alloc disable) | Copy-pasting anti-patterns into GPU worker code | [code-patterns.md](./references/code-patterns.md) |
| Design sign-off, pre-PR self-check & code review | Design Gate, Pre-PR Self-Check, Reviewer Quick-Reject Triggers | Skipping parallel-mode invariants or `@with_gpu_sync_check` | [review-gates.md](./references/review-gates.md) |
