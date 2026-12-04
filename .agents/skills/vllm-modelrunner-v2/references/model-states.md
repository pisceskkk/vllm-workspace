# Model-specific polymorphism layer (`model_states/`)

Scope: all 9 files in `vllm/v1/worker/gpu/model_states/` (`__init__.py`,
`interface.py`, `default.py`, `mamba_hybrid.py`, `recoverssm.py`,
`encoder_only.py`, `encoder_decoder.py`, `mm_pruning.py`, `prompt_embeds.py`)
plus external model hook `model.get_model_state_cls()`.

## Responsibilities and boundaries

- **Owns**: All model-architecture specialization—M-RoPE, EVS multimodal
  pruning, prompt embeddings, cross-attention, encoder-only bidirectional
  attention, Mamba/GDN/ShortConv/RecoverSSM state management, and Diffusion LLM
  overrides.
- **Forbidden**: Never assume generic slot scheduling or primary sampling; never
  pollute `model_runner.py`, `DefaultModelState`, `attn_utils.py`, or
  `states.py` with model-specific branches or fields; forbid two-phase
  `set_model()`; never place all-PP `mm_prefix_ranges` inside first-PP-only
  `EncoderCache`.

## State ownership

- **`ModelState` (base in `interface.py`)**: Holds `EncoderRunner` and
  `EncoderCudaGraphManager` on the first PP rank.
- **`DefaultModelState` (`default.py`)**: Composes `RopeState`,
  `PromptEmbedsState` (`prompt_embeds.py`), `MultiModalPruner`
  (`mm_pruning.py`), and `mm_prefix_ranges`.
- **`EncoderDecoderModelState` (`encoder_decoder.py`)**: Holds `encoder_outputs`
  and `encoder_seq_lens_gpu`.
- **`EncoderOnlyModelState` (`encoder_only.py`)**: Holds KV-free
  `encoder_attn_groups` and `token_type_ids`.
- **`MambaHybridModelState` (`mamba_hybrid.py` + `recoverssm.py`)**: Holds
  `num_accepted_tokens_gpu`, `MambaSpecDecodeGPUContext`, ReplaySSM, and
  `RecoverSSMState`.

## Atomic resolution and extension hooks

- **5-level atomic construction**: `init_model_state()` constructs the exact
  subclass atomically right after `load_model()` in strict priority order:
  1. External `model.get_model_state_cls()`
  2. `CrossAttention` -> `EncoderDecoderModelState`
  3. `ENCODER_ONLY` -> `EncoderOnlyModelState`
  4. Hybrid / attention-free -> `MambaHybridModelState`
  5. Fallback -> `DefaultModelState`
- **Fast-fail admission**: Validate `cls.supports_prompt_embeds` before
  instantiating when prompt embeddings are requested.
- **Polymorphic hooks**:
  - `prepare_inputs()` returns a kwargs dict unpacked via `**` to override model
    forward inputs.
  - `ModelSpecificAttnMetadata` injects model-specific attention parameters via
    two-stage callbacks without branching in `attn_utils.py`.
  - Declaring `positions_depend_on_encoder = True` automatically enables
    `pp_handler.relay_positions`.
  - Specialized models (e.g., Diffusion LLMs) may override
    `num_new_sampled_tokens_per_step = 0`, `custom_sampler()`,
    `compute_sample_logits()`, and `capture_inner_cudagraphs()`.

## Subclass coding invariants

- **`DefaultModelState`, `mm_pruning.py`, `prompt_embeds.py`**:
  - Keep a top-of-function fast exit in `prepare_inputs()` when
    `self.rope_state is None` (text-only / 1D RoPE common path).
  - For empty PCP batches (`num_tokens == 0`), `prepare_inputs_embeds()` returns
    zeroed dummy embeddings.
  - After triggering EVS `recompute()`, immediately call `apply_staged_writes()`.
  - `PromptEmbedsState` executes H2D transfer offline during `add_request()` and
    applies embeddings on the hot path via 3 `UvaBackedTensor`s plus a single
    `_apply_prompt_embeds_kernel` launch with zero Python loops.
- **`EncoderDecoderModelState` & `EncoderOnlyModelState`**:
  - `EncoderDecoder` asserts `encoder_cache is not None` and `ubatch_idx == 0`,
    transfers `encoder_outputs` once and immediately clears its reference, and
    sets `skip_compiled=True` on encoder steps.
  - `EncoderOnly` constructs its own `causal=False` attention groups and reports
    CUDAGraph compatibility constraints through `get_additional_cg_support()`.
- **`MambaHybridModelState` & `RecoverSSM`**:
  - `preprocess_state()` runs zero-sync on real batches only, strictly before
    `prepare_attn()`.
  - `add_request()` initializes column indices with
    `cache_config.mamba_block_size`.
  - `MambaHybridAttnMetadata` injects only into `Mamba2`, `GDN`, `ShortConv`,
    and `PleShortConv` backends.
  - Postprocess kernels must skip `idx_mapping == -1` sentinel rows and clamp
    accepted token count lower bound to `1`.

## Cross-module contract (`Runner <-> ModelState`)

- Construct atomically after `load_model()`; never mutate model binding later.
- `prepare_inputs()` overrides forward inputs via `**` unpacking.
- `preprocess_state()` executes strictly after `gather_block_tables` and before
  `prepare_attn`.
- `postprocess_state()` must tolerate PP `-1` sentinel rows without syncing or
  out-of-bounds writes.
