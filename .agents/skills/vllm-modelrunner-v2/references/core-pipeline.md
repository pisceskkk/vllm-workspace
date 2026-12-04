# Core pipeline, request state, and async output

Scope includes `gpu_worker.py` and the core runner, state, batch, buffer,
block-table, attention, async output, and shutdown modules in `worker/gpu/`.

## Step and lifecycle interfaces

`Worker` owns device and distributed lifecycle, memory pools, and main PP
transport. The runner owns the local execution order and `ExecuteModelState`.
The scheduler owns the plan. The engine orders worker calls that consume it.

| Interface | Contract |
| --- | --- |
| `finish_requests()`, `_remove_request()`, `free_states()` | Notify the feature owners of genuine completion where required, then reclaim local slots for finished and preempted requests. Preserve a common slot release order across TP peers. `free_states()` handles encoder-cache entries. |
| `add_requests()`, `update_requests()` | New, resumed, or explicitly re-added requests carry the information required to rebuild a slot. Existing cached requests receive deltas. A request absent from one step can remain active. |
| `gather_batch_req_state()`, `prepare_inputs()` | Set this step's request order, build the slot and logits mappings, and prepare device inputs. Order must remain compatible with attention grouping. Staged request and block-table changes must be visible before their consumers run. |
| `prepare_attn()`, `ModelState.prepare_attn()` | The runner prepares block tables and slot mappings. The model-state hook supplies model-specific inputs to attention builders, which own backend-derived metadata. Apply model-specific preprocessing before metadata consumes the adjusted state. |
| `execute_model()` | Applies the schedule, dispatches the execution mode, runs the forward, and publishes the handoff. A normal last-stage forward returns `None` for follow-up. A non-last PP stage returns `IntermediateTensors` to the worker. A zero-token step still applies state changes and services connector work through `no_forward()` before returning output. |
| `sample_tokens()`, `pool()` | Consume and clear the single pending handoff. Engine call order must let the matching consumer run before a later forward can overwrite it. Pooling uses its own consumer. Non-last PP follows its receive/progress path. |
| `sample()`, `postprocess_sampled()` | `sample()` selects logits and runs the sampler or verifier. The submission path updates the persistent request slot using actual sampled and rejected counts. Start output D2H as soon as the copied results are ready, then preserve the dependencies among model-state update, drafting, and connector finalization. |

- Load weights before binding caches to the resolved KV configuration. Separate
  profiling and warmup from persistent graph capture. Keep shutdown dependencies
  explicit when adding graph, communication, or allocator-owned resources.
  Stop the EPLB background loop before the device wait, and release graphs
  before destroying the communications resources they retain.
- Apply any pending PP updates before recycling the slots they reference. Model
  state may need the old slot mapping during removal. Release synthetic warmup
  state using the corresponding warmup lifecycle.
  [Initial scheduler review](https://github.com/vllm-project/vllm/pull/25266#discussion_r2532075686) ·
  [PP relay review](https://github.com/vllm-project/vllm/pull/50514#discussion_r3834297813)

## Storage and transport

- `RequestState` owns persistent execution rows. A CPU mirror of computed
  tokens can be an upper bound. `InputBatch` holds step facts and views into
  reusable storage. Keep `idx_mapping` (batch to slot), `logits_indices`
  (logit to token), and `expanded_idx_mapping` (logit to slot) distinct.
- `UvaBufferPool` and `StagedWriteTensor` support reuse and incremental writes.
  Protect the previous reader before reusing a host buffer or changing a staged
  view. `BlockTables` owns device mirrors and step-level slot mappings.
  Scheduler-side KV ownership and allocation stay with the cache manager.
- `AsyncOutput` and `AsyncPoolingOutput` retain source storage across D2H and
  use per-output events. Keep result construction and necessary host waiting
  at the output consumer. In `AsyncOutput.get_output()`, the `finally` block
  collects KV transfer results if applicable. NaN and EP fault checks happen
  after the copy wait completes. Preserve connector output on failure.
  [Cross-stream lifetime review](https://github.com/vllm-project/vllm/pull/25266#discussion_r2547870625) ·
  [Per-output event change](https://github.com/vllm-project/vllm/pull/39115/files)
