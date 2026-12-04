# Three-stage engineering review gates

Load this file at design sign-off, pre-PR self-check, or code review. For
concrete code examples, see [code-patterns.md](./code-patterns.md).

## 1. Design gate

- [ ] **Value & GPU-native first principles**: Feature delivers clear production
  value without eroding module boundaries; designed GPU-native and async-first
  with zero per-request Python hot-path loops or sync assumptions.
- [ ] **Exact module placement**: Placed in its owning directory per the routing
  table; `model_runner.py` diff is minimal with no new `*Mixin`, no Layer-3
  hot-path hooks, no string DI registry, and no non-Triton subclassing of
  `GPUModelRunner`.
- [ ] **Single state ownership**: Zero feature-private fields or identity
  branches added to `RequestState`, `InputBuffers`, `DefaultModelState`,
  `attn_utils.py`, or `ActiveKVConnector`; no parallel primitive classes.
- [ ] **Capabilities & narrow interfaces**: Exposes only semantic capability
  properties (`SpeculatorConfig`, `ModelState`) or read-only narrow views;
  passes minimal sub-configs (`ParallelConfig` instead of `VllmConfig`); never
  relies on `get_current_vllm_config_or_none()`.
- [ ] **CUDAGraph & GPU source of truth**: CG mode and padding are decided
  before attention metadata prep; forward core tensors remain fixed-address and
  explicitly visible; variable-length masking/slicing derives from GPU tensors.
- [ ] **Parallelism & mutual-exclusion closure**: Verified against PP (first vs.
  last rank split, `-1` sentinel rows), DP (`DPSyncState` bit-identical across
  ranks), PCP (partitioned forward, `_global_batch` at both ends), DBO (`FULL`
  or eager only, no child-ubatch sampling), and Elastic EP / Pooling exclusions.

## 2. Pre-PR self-check

- [ ] **Disciplined scope**: Single PR solves one cohesive problem—no unrelated
  refactors, redundant user boolean flags, unneeded enums, or defensive "slop"
  validation.
- [ ] **Zero implicit GPU sync**: Hot path has no scalar GPU writes, `.item()`,
  `.nonzero()`, dynamic boolean indexing, unpinned async copies, unconditional
  `seq_lens_cpu`, or main-thread `synchronize()`; `@with_gpu_sync_check` passes
  with zero warnings after warmup.
- [ ] **Cross-stream & pointer safety**: Zero compute kernels on
  `output_copy_stream`; auxiliary streams write pre-allocated static buffers
  (or call `record_stream`) with symmetric `wait_stream` fences; `AsyncOutput`
  uses per-instance `torch.Event(blocking=True)` and retains source tensors;
  `data_ptr()` tables use `uint64`.
- [ ] **Triton & large-tensor discipline**: Dynamic scans/filters/updates use
  native Triton kernels + stateless launchers + unit tests; vocab-sized tensors
  index in-kernel via `idx_mapping` with no out-of-kernel gather or `[B, V]`
  materialization; trailing `+1` CTA zeroes/fills `-1` on padded slots.
- [ ] **Zero-alloc disabled & fast common paths**: Disabled features return at
  `__init__` with zero allocation; text-only / 1D RoPE / no-LoRA / non-PP paths
  short-circuit at function entry; static lookup tables are precomputed at init.
- [ ] **Explicit contracts & Import-Light**: Layout/padding arguments have no
  hidden defaults; `assert isinstance` replaces `getattr`;
  `spec_decode/*/config.py` and `sample/logits_processor/` have zero top-level
  `torch` / `triton` imports.
- [ ] **Capture, warmup, shutdown & evidence**: Capture runs `PIECEWISE` then
  descending `FULL`; warmup runs inside `eplb.suppress()` with per-step
  `synchronize()`; new global state hooks into `shutdown.py`; perf PRs include
  reproducible benchmarks and end-to-end profiler data.

## 3. Reviewer quick-reject triggers

| Diff Smell | Rule | Required Fix | Precedent PRs |
| :--- | :---: | :--- | :--- |
| Private feature state/comments added to `model_runner.py`, or a new `*Mixin` | **G1 / G5** | Sink state/comments into owning module; move cross-component helpers to `*_utils.py` functions; use composition/`NO_OP`/decorators. | `#37488`, `#38390`, `#50721`, `#50945`, `#53934` |
| Hot-path `gpu[i] = v`, `.item()`, `.nonzero()`, unpinned copy, unconditional `seq_lens_cpu`, or main-thread `synchronize()` | **G2** | Use `gpu[i:i+1] = v`, fixed-size Triton bit-packing, `pin_memory=True`, lazy reads, or auxiliary-stream deferred sync. | `#37028`, `#39833`, `#48791`, `#49577`, `#64531` |
| Compute kernel (incl. `.any()`) on `output_copy_stream`, or aux-stream temp alloc lacking bidirectional `wait_stream` | **G3** | Move all compute back to `main_stream`; write pre-allocated static buffers (or `record_stream`) with symmetric `wait_stream`. | `#33059`, `#42187`, `#59981` |
| Opaque wrapper hiding `input_ids`/`positions`/`inputs_embeds` passed to `self.model(...)` | **G4** | Unwrap and explicitly pass fixed-address `InputBuffers` slices in `model_runner.py` so FULL CG addresses stay auditable. | `#33960`, `#34724` |
| `if is_mamba` / `if method == ...` / `if is_hisparse` in shared layers, or backend hooks bypassing `ActiveKVConnector` | **G6** | Add a `ModelState` subclass, query `SpeculatorConfig` capabilities, or route through `build_connector_meta`. | `#35520`, `#49331`, `#53781`, `#63205`, `#68798` |
| `RejectionSampler(Sampler)`, `StandaloneAR(TargetDependentAR)`, or CPU runner subclassing `GPUModelRunner` | **G5 / G8** | Use composition or extract an orthogonal sibling base (`AutoRegressiveSpeculator`); keep non-Triton hardware separate. | `#35461`, `#60989`, `#61995` |
| Out-of-kernel gather of `draft_logits`, `[B, V]` mask materialization, or derivable fields added to `RequestState` | **G7** | Index in-kernel via `idx_mapping` with a stateless Triton launcher reading GPU `prefill_len` / `cu_num_logits`. | `#35461`, `#40704`, `#52477`, `#58784` |
| Cross-process `get_current_vllm_config_or_none()`, or top-level `torch` import in `config.py` / `logits_processor/` | **G9** | Pass `vllm_config` / minimal sub-config explicitly; guard `torch`/`numpy` under `if TYPE_CHECKING:`. | `#51718`, `#56497`, `#63205` |
| Hidden defaults on `num_reqs_padded` / `num_active_loras`, or `getattr` / `extra_kwargs` magic strings | **G9** | Drop defaults so callers decide explicitly; replace with typed parameter dataclasses and `assert isinstance`. | `#35536`, `#35959`, `#36159`, `#61452` |
| Disabled feature allocates GPU/UVA tensors, or niche logic runs before common-path early exit | **G10** | Guard `__init__` with `if not enabled: return`; put text-only / 1D RoPE / no-LoRA fast exits at function entry. | `#36817`, `#46727`, `#33960` |
| Hot-path Layer-3 hooks, string DI registries, parallel primitive classes, or loose `*_state.py` files | **G1 / G8 / G10** | Inject high-level class parameters (`cls=...`); enhance existing primitives (e.g., `UvaBufferPool`) in place. | `#50066`, RFC `#51212`, `#53934`, `#55819` |
| Unrelated refactors, redundant flags/enums, "slop" checks, or micro-optimizations that regress decode | **G10** | Strip unrelated diffs, replace always-better flags with capabilities, and revert complexity that slows decode. | `#38831`, `#46849`, `#53781` |
