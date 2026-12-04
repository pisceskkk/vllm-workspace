---
name: vllm-modelrunner-v2
description: Design, implement, and review vLLM Model Runner V2 changes. Use for state ownership, hot-path GPU execution, CUDA Graph, or interface changes in vllm/v1/worker/gpu/, gpu_worker.py, and mm_encoder_model_runner.py.
---

# vLLM Model Runner V2 engineering guidelines

Identify the target vLLM revision and affected paths. Start with the owning
domain below, then read adjacent references when the change crosses an interface.
Use [code patterns](./references/code-patterns.md) for GPU, cross-stream, or
plugin implementation. Use [review checks](./references/review-gates.md) for the
requested stage and affected paths.

## Core contracts

- **Separate lifetimes.** Use `RequestState` for active request slots, `InputBatch`
  for per-step order and layout, and `ExecuteModelState` for the forward handoff.
  Keep slot, batch, token, and logits indices explicit.
- **Keep the hot path asynchronous.** Use scheduling facts already available on
  CPU. Consume device-dependent results directly on GPU and avoid new host
  waits. When crossing streams, prove execution order and storage lifetime
  independently. Keep computation off the output copy stream.
- **Keep graph inputs auditable.** Make the forward arguments and execution
  mode visible. Distinguish actual batch sizes from padded capacity. FULL replay
  reads capture-time storage, including any metadata buffers used by the graph.
- **Keep orchestration and ownership explicit.** Route model, backend, transport,
  and algorithm policy to its owner. Prefer composition and semantic
  capabilities in shared code. Justify changes to hot-path interfaces or
  storage with their effect on supported paths.

## Route by affected boundary

| Area | Start with |
| --- | --- |
| Worker, runner, request state, batch buffers, block tables, async output | [Core pipeline](./references/core-pipeline.md) |
| Model-specific input, attention metadata, lifecycle hooks, Mamba state | [Model states](./references/model-states.md) |
| CUDA Graph, warmup, DBO, DP, PP, DCP, PCP, EPLB | [Execution and parallelism](./references/execution-parallel.md) |
| KV/EC transfer, LoRA, grammar masks, logits metrics | [Connectors and extensions](./references/connectors-extensions.md) |
| Sampling, logprobs, batch sharding, logits processors | [Sampling](./references/sampling.md) |
| Draft models, rejection sampling, adaptive verification | [Speculative decoding](./references/spec-decode.md) |
| Multimodal encoder, RoPE, EPD, pooling | [Multimodal and pooling](./references/mm-pooling.md) |
