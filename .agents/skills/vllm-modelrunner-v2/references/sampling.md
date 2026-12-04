# GPU-native sampling stack and logits processors (`sample/`)

Scope: 18 non-empty files in `vllm/v1/worker/gpu/sample/` (`sampler.py`,
`states.py`, `gumbel.py`, `greedy_argmax.py`, `logit_bias.py`, `penalties.py`,
`bad_words.py`, `thinking_budget.py`, `min_p.py`, `trace_replay.py`,
`logprob.py`, `prompt_logprob.py`, `output.py`, `batch_shard.py`,
`watermark.py`, plus `logits_processor/__init__.py`, `interface.py`,
`loader.py`; `sample/__init__.py` is empty).

## Responsibilities, boundaries, and ownership

- **Boundaries**: No write permission to `RequestState`; never performs grammar
  pre-masking (`structured_outputs.py`), speculative rejection
  (`spec_decode/`), or pooling (`pool/`). Never materializes `[B, V]` temporary
  tensors or invokes implicit-sync ops (`.nonzero()`, `.item()`, dynamic
  boolean indexing).
- **Ownership**: Instantiated exclusively when
  `is_last_pp_rank and not is_pooling_model`. Owns `SamplingStates`
  (`UvaBackedTensor`), built-in processor states, `PromptLogprobsWorker`, and
  `BatchSharder`. External plugins receive only the frozen read-only 4-tensor
  view `LogitsProcRequestState`.

## Non-commutative 8-step `Sampler.apply_sampling_params` pipeline

Shared by `Sampler` and `RejectionSampler`; external `masked_token_ids` and
`StructuredOutputs` run before step 1:

1. `LogitBiasState` — handles logit bias, `allowed_token_ids`, and `min_tokens`,
   with `restore_when_all_masked=1` to prevent all-`-inf` deadlocks.
2. `PenaltiesState` — accumulates speculative draft tokens in-kernel via
   `expanded_local_pos`.
3. `BadWordsState` — matches across `all_token_ids` and `input_ids`.
4. `*custom_logits_processors` — user plugins registered under
   `vllm.logits_processors`.
5. `ThinkingBudgetState` — boosts target stop token to `1.0e9` once over budget.
6. `apply_temperature`
7. `apply_min_p`
8. `apply_top_k_top_p`

- **Original logits preservation**: Return original `logits` zero-copy when no
  step modifies them; when any modification occurs, copy into a fresh FP32
  tensor so original `logits` stay intact for `raw_logprobs`.

## Sampling kernels, RNG, zero-alloc, and sharding invariants

- **Fused sampling admission**: `flashinfer_sample` / `xpu_sample` activates
  only when all 5 conditions hold: hardware support without
  `return_sampling_mask`, active `top_k` / `top_p`, not in
  `PROCESSED_LOGPROBS_MODES`, no greedy requests, and no explicit `seed`.
- **Stateless RNG & watermarking**:
  - `gumbel.py` computes `murmur3_hash32(seed, pos, token_id)` with
    `_DRAFT_NOISE_SALT = 1 << 30` to decouple draft vs. residual noise and
    preserve first-NaN semantics; `greedy_argmax.py` maps `NaN` to `-inf`.
  - `watermark.py` implements stateless 10-round Philox4x32-10 kernels.
  - `TraceReplayState` computes step index on GPU from `total_len - prompt_len`.
- **Zero-alloc disabled, zero-sync & chunked logprobs**:
  - Optional states (such as `ThinkingBudgetState`) return immediately at
    `__init__` when disabled with zero GPU/UVA allocation.
  - `output.py` uses fixed-size bit-packed Triton kernel
    `_compact_sampling_mask_kernel` (falling back to a little-endian full-vocab
    bitmask when support width exceeds `2048`) instead of `.nonzero()`.
  - `logprob.py` computes row-wise FP32 `max` / `logsumexp` without `[B, V]`
    materialization.
  - `PromptLogprobsWorker` runs after primary sampling in `CHUNK_SIZE=1024` /
    `TOPK_MAX_ELEMENTS=64M` chunks and skips preemption recovery
    (`prompt_len < prefill_len`).
  - `BatchSharder` exploits TP-identical `req_idx` plus
    `all_to_all_vocab_shards` to avoid full-vocabulary `AllGather`.

## Plugin Import-Light contract (`sample/logits_processor/`)

- `logits_processor/__init__.py`, `interface.py`, and `loader.py` must keep top
  level free of `torch`, `triton`, and worker state imports (confine the
  `RequestState` adapter strictly to `if TYPE_CHECKING:`).
- Never expose `RequestState` to plugins; expose only read-only
  `LogitsProcRequestState`.
- `loader.py` loads `vllm.logits_processors` inside
  `guard_cuda_initialization()`, validates `LogitsProcessor` subclassing, and
  explicitly rejects pooling models.
