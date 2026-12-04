# GPU and interface patterns

Use these examples when implementing or debugging an affected path. Validate
behavior for actual devices, dtypes, and execution modes.

## CPU facts and GPU results

- Use host values already supplied by the scheduler for layout decisions they
  fully determine. Keep device-dependent values on device. GPU compaction can
  change the final layout while the CPU array still represents the scheduled
  layout.
- Inspect scalar extraction, data-dependent shapes, lazy CPU reads, and pageable
  copies for host waits. For host-known scalar updates into GPU storage, a
  fixed-size slice and `fill_()` can avoid scalar conversion. For device-derived
  data, use device-side tensor operations or a kernel and avoid fetching a
  Python scalar.
- Use pinned staging when the transfer relies on asynchronous host/device
  copying and the platform supports it. Keep the staging contents stable
  until the transfer completes.
  [Async-first buffers and staged writes](https://github.com/vllm-project/vllm/pull/32083/files)

## Stream ordering and lifetime

For one-way D2H of a GPU temporary, order the copy after production and record
the source tensor on the copy stream. Wait only when consuming the result.
`AsyncOutput` can keep a strong reference until its event completes instead.

```python
copy_stream.wait_stream(producer_stream)
copy_done = torch.Event(blocking=True)
with torch.cuda.stream(copy_stream):
    host_tokens = gpu_tokens.to("cpu", non_blocking=True)
    gpu_tokens.record_stream(copy_stream)
    copy_done.record(copy_stream)

# At the CPU consumer.
copy_done.synchronize()
```

A reusable H2D buffer needs both dependencies when the streams alternate
between writing and reading it. The compute stream waits for the copy before
using the buffer. The copy stream waits for the prior reader before overwriting
the buffer. Keep the lifetime of any captured buffer stable across replay.
[Cross-stream lifetime review](https://github.com/vllm-project/vllm/pull/25266#discussion_r2547870625)

## Large tensors and interfaces

- For a large state tensor such as draft logits, prefer in-kernel slot mapping
  when it avoids a second vocabulary-sized tensor. Use bounded chunks when a
  temporary is required. Preserve padding and any `-1` sentinel semantics.
  Native Triton and module-level launchers are useful for device-side dynamic
  indexing when supported. Follow the memory and correctness requirements of
  the chosen backend.
- Pass layout and padding decisions explicitly when they matter to the caller.
  Use a semantic capability for mode selection. Keep import-time config and
  plugin discovery lightweight, using `TYPE_CHECKING` for runtime-only type
  dependencies where appropriate. Avoid optional device allocations and extra
  common-path work when a feature is disabled.
  [Explicit padding review](https://github.com/vllm-project/vllm/pull/35959#discussion_r2887574374) ·
  [Capability review](https://github.com/vllm-project/vllm/pull/68798#discussion_r4636653330)
