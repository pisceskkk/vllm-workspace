# Multimodal encoding, RoPE, EPD, and pooling

Scope includes `worker/gpu/mm/`, `mm_encoder_model_runner.py`, and
`worker/gpu/pool/`.

- **Encoder state and inputs**. Keep first-stage encoder cache state separate
  from data needed by every PP stage, such as multimodal prefix ranges.
  `EncoderRunner` encodes and gathers embeddings. Preserve the captured
  `inputs_embeds` storage and input semantics when updating graph paths.
  Keep multimodal LoRA item filtering and ordering aligned with the encoder.
  For RoPE changes, preserve the expected position shape, stride, and token
  order in both eager and captured execution.
  [Encoder graph inputs](https://github.com/vllm-project/vllm/pull/42288/files)
- **EPD encoder-only worker**. The encoder-only path has its own lifecycle.
  Protect the UVA input slots with the encoder runner's input event ring.
  A slot can be reused only after the GPU has finished reading it. Preserve
  this guarantee even when the path produces no normal generation output.
- **Pooling**. Reuse the forward path, then let `PoolingRunner` consume hidden
  states and produce the task result and finished mask. Put reusable scoring
  and late-interaction logic in `vllm/v1/pool/`. Keep encoder-only attention
  metadata in its `ModelState`. Preserve request completion semantics across
  chunks and any reserved query-cache state across preemption.
  [Sequence pooling and encoder-only attention](https://github.com/vllm-project/vllm/pull/48791/files)
