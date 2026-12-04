# Speculative decoding and rejection verification

Scope includes `worker/gpu/spec_decode/` and its interfaces with the target
runner, sampler, Attention builders, and Scheduler.

## Placement and ownership

- Run proposal on the last PP stage. Keep proposal state with the speculator,
  verification with `RejectionSampler`, and accepted-token commitment with the
  runner. Keep method-specific behavior in the speculator and expose precise
  capabilities for interactions with shared paths.
- Extend the appropriate class. Retrieval uses `BaseSpeculator`, draft model
  execution uses `DraftModelSpeculator`, and autoregressive implementations
  share `AutoRegressiveSpeculator` where their execution semantics match.
  Use `draft_context()` for draft load, capture, and execution that require
  the draft PP and workspace context. Keep the draft's logical attention state
  explicit even when target and draft share physical storage.
- Put checkpoint or execution capabilities in the method's import-light config.
  Use `SpeculatorConfig` and the existing registration and specialization
  paths. Capabilities should describe the required contract rather than
  assuming it from an algorithm family.
  [Speculator configuration](https://github.com/vllm-project/vllm/pull/63205/files) ·
  [Backend capability review](https://github.com/vllm-project/vllm/pull/68798#discussion_r4636653330)

## Verification and batch layout

- `RejectionSampler` composes the sampler. Use request-boundary chunking and
  in-kernel slot mapping where they keep vocabulary-sized buffers bounded.
  Preserve target sampling semantics and distinguish scheduled, verified,
  accepted, and rejected tokens.
- Adaptive verification may reallocate the existing budget and recompute
  `cu_num_logits` and `query_start_loc` on device. Distinguish the final device
  layout from the pre-compaction CPU layout. Use the latter only when it is
  valid for the decision being made.
- Start result copying while later device work can overlap it. Preserve the
  required order among token commitment, next-draft proposal, and connector
  finalization. When the Scheduler needs draft values for grammar validation,
  enqueue D2H and wait when those values are consumed. If it only needs the
  width, retain the width and build host placeholders without D2H.

## Fused multi-step draft graphs

For a drafter that advances positions, fused replay requires every relevant
draft attention group to declare `supports_draft_decode_metadata_update`.
Its builder must update or invalidate derived state through
`update_draft_decode_metadata()` using capture-safe GPU operations and
persistent storage. Python in the hook runs at capture time. Replay runs the
recorded GPU work. Include inherited and auxiliary metadata in the audit.
When a group lacks support, rebuild metadata between draft steps. Drafters
with fixed positions do not need the per-step position update.
[Upstream draft graph contract](https://github.com/vllm-project/vllm/blob/85be8bbf5234a80618fd22ff7ff0cb3a751456c0/docs/design/model_runner_v2.md#fused-multi-step-draft-decoding) ·
[Fused metadata implementation](https://github.com/vllm-project/vllm/pull/58463/files)
