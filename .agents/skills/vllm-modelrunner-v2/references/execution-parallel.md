# Execution modes, warmup, and distributed parallelism

Scope includes the graph, warmup, DBO, DP, PP, DCP, PCP, and EPLB modules in
`worker/gpu/`.

## Dispatch, capture, and replay

- The runner and DP helpers select a `BatchExecutionDescriptor` before its
  padded sizes are used to prepare attention metadata. Keep valid lengths
  distinct from graph capacity. `CudaGraphManager` owns graph candidates,
  capture, and replay. DP negotiation stays with the parallel helper.
- Keep the actual forward arguments visible. Eager and PIECEWISE receive
  explicit `model_inputs`. FULL stages values into the captured input and
  metadata storage, then calls `run_fullgraph()`. Match capture-time shapes,
  layout, and argument semantics with normal execution. Use the buffers owned
  by the active path, including PCP or per-ubatch storage when applicable.
  [Explicit forward inputs](https://github.com/vllm-project/vllm/pull/33960#discussion_r2789852284) ·
  [Graph dispatch](https://github.com/vllm-project/vllm/pull/35959/files) ·
  [PCP capture buffers](https://github.com/vllm-project/vllm/pull/53515/files) ·
  [Capture input parity](https://github.com/vllm-project/vllm/pull/69795/files)
- Keep dummy execution, memory profiling, warmup, and persistent capture
  distinct. Dummy work can share the forward path. Warmup may deliberately
  wait before reusing inputs discarded by the caller. Temporary profiling
  graphs have a separate lifetime. Apply offloader and workspace ordering when
  it affects the captured execution.
- Check DBO mode support at the target revision. Keep per-microbatch buffers
  with `UBatchRunner` and merge microbatch outputs before sampling. Preserve
  split compatibility across ranks and clean up parked worker threads if
  capture fails.
  [DBO compatibility review](https://github.com/vllm-project/vllm/pull/50945#discussion_r3926782868)

## Parallel and load-balancing boundaries

- **DP** coordinates graph mode, padding, and microbatch admission across ranks.
  Keep collective arguments and shared decisions compatible even when ranks
  have different local workloads or an empty batch.
- **PP** keeps activation transport with Worker and sampling-result relay with
  `PPHandler`. The last PP rank samples. Corresponding sends and receives
  must agree on request order, valid lengths, and draft participation. Guard
  deferred updates against recycled request slots.
  [PP relay ownership](https://github.com/vllm-project/vllm/pull/50514#discussion_r3834297813)
- **DCP and PCP** own rank-local layout, valid lengths, padding slots, and
  output restoration. Keep rank-local forward inputs distinct from the global
  batch used for sampling and PP results. `PCPManager` owns its persistent
  buffers and exposes its construction through a class parameter.
  [PCP manager extension](https://github.com/vllm-project/vllm/pull/50066#discussion_r3717341955)
- **EPLB** owns its registration, load-recording, and step state through the
  controller. Keep tracking isolated during warmup or profiling as required
  by the active lifecycle. Preserve background-loop, graph, and collective
  shutdown ordering when changing elastic execution.
  [EPLB controller review](https://github.com/vllm-project/vllm/pull/37488#discussion_r2963368248)
