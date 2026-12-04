# Connectors, LoRA, structured outputs, and logits metrics

Scope includes `kv_connector.py`, `ec_connector.py`, `lora_utils.py`,
`structured_outputs.py`, and `metrics/logits.py` under `worker/gpu/`.

- **KV connector**. Scheduler-side connectors construct metadata through
  `build_connector_meta()`. The worker facade owns the step lifecycle and
  delegates backend policy to the connector implementation. Process preemptions
  before referenced blocks can be overwritten. Loads needed by the current
  forward run before it. Other loads can be submitted after forward. Preserve
  causal result attribution when polling or handling transfer failures.
  `no_forward()` services transfers on zero-token steps. When drafting defers
  finalization, complete save and metadata cleanup after the draft phase.
  [Block-level preemption](https://github.com/vllm-project/vllm/pull/34805/files)
- **EC connector**. Select transfer roles from configuration and use the
  connector facade for optional behavior. The connector coordinates encoder
  cache transfer and cleanup around embedding preparation. Preserve EC output
  when the worker or PP stage produces no final samples.
  [EC facade review](https://github.com/vllm-project/vllm/pull/38390#discussion_r3706829595)
- **LoRA**. `LoraState` owns request-to-adapter state and the model-side
  code owns weights and kernel dispatch. Align mapping with the view consuming
  it, including batches with mixed base and adapter requests and speculative
  logits with more than one row per request. Capture and dispatch must agree
  on the adapter count convention.
  [LoRA graph matching](https://github.com/vllm-project/vllm/pull/35536/files) ·
  [Logits-row alignment](https://github.com/vllm-project/vllm/pull/59341/files)
- **Structured outputs**. The control side owns the grammar state. The worker
  applies the step's bitmask before sampling and uses the current device logits
  mapping for variable-length rows. When the copy stream overwrites a reused
  grammar buffer, fence both copy-to-read and read-to-next-copy. Handle steps
  without logits before launching the mask kernel.
- **Logits metrics**. Keep collection observational and optional. Compute
  per-request diagnostics on device when possible, and deliver them with the
  corresponding output rather than adding a wait to the forward path.
