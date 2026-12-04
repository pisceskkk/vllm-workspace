# Review checks by stage

Choose checks based on the interfaces and execution paths the change affects.
Use the target revision and merged PRs as evidence. Maintainer preferences help
choose between correct implementations. Proposed RFC interfaces describe design
options until they land.

## Design

- Identify the state owner, index space, readers, writers, and lifetime. Describe
  where the change enters `execute_model()`, `sample_tokens()`, or `pool()` and
  which handoff or connector phase it affects.
- State the model or backend capability needed by shared code. Prefer an
  existing component or narrow interface. Explain the cost of a new hook,
  shared field, or inheritance relationship on the common path.
  [EPLB composition](https://github.com/vllm-project/vllm/pull/37488#discussion_r2963368248) ·
  [Speculator capabilities](https://github.com/vllm-project/vllm/pull/68798#discussion_r4636653330)
- Decide which execution modes and parallel layouts the change supports. Put
  combination validation at the configuration boundary when it can be decided
  there. Keep local assertions for runtime preconditions.
  [DBO compatibility review](https://github.com/vllm-project/vllm/pull/50945#discussion_r3926782868)

## Pre-PR validation

| If the change affects… | Verify… |
| --- | --- |
| Request lifecycle or input preparation | Relevant add, update, finish, preempt/resume, and zero-work cases. Check slot/batch/logits indexing and actual vs. padded lengths. |
| GPU hot path or data transfer | Check device-dependent shapes, host readbacks, and waits. Trace producer/consumer order and buffer reuse for each stream. Run the affected workload with `VLLM_GPU_SYNC_CHECK=error` after warmup when supported and report what actually ran. |
| Forward inputs or metadata | Compare eager with the applicable capture and replay modes. Check argument semantics, stable storage, padding, and metadata refresh on replay. |
| PP, DP, DCP, PCP, or DBO | Exercise affected ranks and modes. Check message order, empty ranks, index mapping across partitions, or microbatch boundaries as applicable. |
| Performance-sensitive code | Use a reproducible measurement of the affected workload and check any changed common path. Use a profile when needed to explain the result. |

## Review

- Treat a demonstrated incorrect handoff, unexpected hot-path host wait, race,
  stale replay buffer, or incompatible batch layout as a correctness finding.
- Treat `.item()`, dynamic indexing, new vocab-sized temporaries, private state
  in shared code, and new abstractions as inspection signals. Trace the actual
  device, shape, caller, and cost before assigning a finding. For an
  implementation example, see [code-patterns.md](./code-patterns.md).
- Check the actual platform path before flagging reuse of `GPUModelRunner`.
  The Triton-backed CPU runner shares the GPU implementation, while the
  non-Triton CPU worker selects the standalone runner.
  [CPU runner change](https://github.com/vllm-project/vllm/pull/61995/files)
