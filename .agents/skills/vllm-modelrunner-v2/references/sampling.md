# Sampling, logprobs, and logits processors

Scope includes `worker/gpu/sample/` and the runner's sampling entry points.

- The last generation PP stage owns sampling. The runner computes and selects
  logits, applies the grammar mask, dispatches sampling or verification, then
  commits the returned tokens. Keep sampler-owned parameter and processor
  state separate from persistent runner request progress.
- Preserve the order of existing logit transformations. Built-in and custom
  processors operate before final sampling transforms. Keep input logits
  available for raw logprobs and apply processed-logprob semantics to the
  transformed values. Reuse the original tensor on paths that skip processing.
  If transforms need a working copy, count that allocation when assessing peak
  memory. Preserve the defined handling of rows whose logits are all masked.
- Use per-request sampling parameters through the relevant batch or logits
  mapping. With batch-sharded sampling, preserve TP-consistent slot ownership.
  When verification changes the layout on GPU, choose index sources that match
  the updated layout. Preserve RNG independence between draft and target
  sampling when changing their shared helpers.
- Compute logprobs only when requested. Keep the selection context with the
  sampler and score computation in the logprob helper. Chunk long prompts and
  bound vocab-sized intermediates so warmup and profiling cover the worst
  relevant case.
  [Sampling and logprob ownership](https://github.com/vllm-project/vllm/pull/40559#issuecomment-4292213982) ·
  [Chunking and warmup](https://github.com/vllm-project/vllm/pull/64914#discussion_r4436490828)
- Keep logits processor discovery import-light. External processors receive the
  narrow `LogitsProcRequestState` view. Validate processors after discovery,
  including entry-point plugins, and preserve the no-op validator when the
  discovered set is empty.
  [Entrypoint validation review](https://github.com/vllm-project/vllm/pull/57728#discussion_r4068360865)
