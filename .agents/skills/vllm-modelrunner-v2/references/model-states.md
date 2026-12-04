# Model-specific state and forward inputs

Scope includes `worker/gpu/model_states/` and the model-side
`get_model_state_cls()` hook.

- Construct the chosen state with the model once loaded. The model's explicit
  override takes priority. Use the existing encoder-decoder, encoder-only,
  hybrid, or default state when it fits the model's execution semantics.
  [ModelState interface review](https://github.com/vllm-project/vllm/pull/35621#discussion_r2867780774)
- Keep feature-specific request state in the owning model state. Compute
  shared batch facts once during input preparation. Persistent model state
  uses the request-slot index, which survives changes to the batch order.
  [Shared batch fields](https://github.com/vllm-project/vllm/pull/35520#discussion_r3166832313) ·
  [Mamba state-copy slot mapping](https://github.com/vllm-project/vllm/pull/60210/files)
- `prepare_inputs()` supplies model-specific forward argument overrides.
  Match the real path's input semantics in dummy and capture paths.
  `prepare_inputs_embeds()` and encoder helpers own model-specific embedding
  preparation. Anything needed across PP stages must be available there,
  even when the encoder cache lives only on the first stage.
- `ModelSpecificAttnMetadata` supplies extra inputs to builders that accept
  them. The builder owns backend-derived state and any capture/replay update.
  Mamba alignment preprocessing uses resolved block mappings before metadata
  consumes the adjusted state. Reuse cross-group metadata only where its
  dependencies are shared. Derive group-local state indices from that group's
  block table.
  [Builder parameter review](https://github.com/vllm-project/vllm/pull/35520#discussion_r3046112422) ·
  [GDN per-group checkpoint fix](https://github.com/vllm-project/vllm/pull/59536/files)
- `postprocess_state()` consumes committed step results. Preserve sentinel
  handling for masked PP rows. Convert shared counts at the model boundary
  when a backend uses a different convention, such as Mamba's neutral accepted
  count for a step with no sampled token.
  [Mamba count review](https://github.com/vllm-project/vllm/pull/35520#discussion_r3052675607)
