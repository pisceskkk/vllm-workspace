# Canonical GPU-native code patterns (anti-patterns vs. canonical)

Load only when writing or refactoring GPU hot-path, cross-stream, Triton, or plugin code.

## 1. Zero-sync and async state updates (G2)

```python
# ❌ Anti-pattern: scalar GPU write, data-dependent shape, unpinned async copy, unconditional D2H
self.last_sampled_tokens[req_idx] = all_token_ids[num_computed_tokens - 1]  # implicit host-device sync
keep = torch.isfinite(logits)[num_sampled_tokens.bool()]                    # data-dependent shape -> sync
token_ids = keep.flatten().nonzero(as_tuple=True)[0]                        # triggers cudaStreamSynchronize
buf_cpu = torch.zeros((num_reqs, max_len), dtype=torch.int64)               # unpinned -> fake async copy
_ = common_attn_metadata.seq_lens_cpu                                       # unconditional sync in shared path

# ✅ Canonical: slice fill_, fixed-size Triton bit-packing, pinned CPU buffer, lazy D2H
if num_computed_tokens > 0 and num_computed_tokens <= prefill_len:
    # Slice assignment dispatches fill_ without host-device sync.
    self.last_sampled_tokens[req_idx : req_idx + 1] = all_token_ids[num_computed_tokens - 1]
_compact_sampling_mask_kernel[grid](logits, token_ids, packed_mask, counts, ...)  # compact <=2048 / bitmask
buf_cpu = torch.zeros(
    (num_reqs, max_len), dtype=torch.int64, pin_memory=PIN_MEMORY and device.type != "cpu"
)
```

## 2. Cross-stream safety and CUDAGraph static addresses (G3, G4)

```python
# ❌ Anti-pattern: compute on copy_stream, un-fenced aux alloc, opaque wrapper hiding CG pointers
with stream(copy_stream, main_stream):
    copy_stream.wait_stream(main_stream)
    has_fault = get_ep_all2all_manager().query_fault()              # runs .any() compute on copy_stream
    self._has_fault = has_fault.to("cpu", non_blocking=True)
with torch.cuda.stream(self.copy_stream):
    indices_gpu = indices_cpu.to(self.device, non_blocking=True)    # temp aux alloc, missing trailing fence
model_inputs = self.pp_handler.prepare_model_inputs(input_ids, positions, ...)  # obscures CG static addresses

# ✅ Canonical: compute on main_stream, static buffers + symmetric wait_stream, explicit fixed-address slices
self._has_fault_gpu = get_ep_all2all_manager().query_fault() if check_ep_fault else None
with stream(copy_stream, main_stream):
    copy_stream.wait_stream(main_stream)
    if self._has_fault_gpu is not None:
        self._has_fault = self._has_fault_gpu.to("cpu", non_blocking=True)  # pure copy only
# Auxiliary H2D writes static buffers (or record_stream for non-static tensors) + symmetric fences:
current_stream.wait_stream(self.copy_stream)
_apply_grammar_bitmask_kernel[grid](..., self.grammar_bitmask, input_batch.cu_num_logits, ...)
self.copy_stream.wait_stream(current_stream)
# Pass fixed-address InputBuffers slices directly into self.model(input_ids=..., positions=..., ...)
```

## 3. Triton kernels, `uint64` pointers, and in-kernel `idx_mapping` (G7)

```python
# ❌ Anti-pattern: out-of-kernel vocab gather, derived flag in RequestState, int64 pointers
draft_logits = req_states.draft_logits[idx_mapping]             # huge O(B*V) copy
self.has_proposed_drafts[req_idx] = False                       # derivable from prefill_len
ptrs = torch.tensor([t.data_ptr() for t in tables], dtype=torch.int64, device=device)  # overflows high bits

# ✅ Canonical: uint64 pointers, stateless module-level launcher, in-kernel idx_mapping + GPU truth
ptrs = torch.tensor([t.data_ptr() for t in tables], dtype=torch.uint64, device=device)

def gather_draft_sampled(
    input_ids, positions, logits_indices, expanded_idx_mapping, expanded_local_pos, prefill_len
):  # Stateless module-level launcher for direct unit testing
    # Inside kernel: index via idx_mapping, skip idx == -1, read GPU prefill_len / cu_num_logits:
    # is_placeholder = (local_pos > 0) & (pos - local_pos < prefill_len)
    # token_id = tl.where(is_placeholder, -1, token_id)
    _gather_draft_sampled_kernel[grid](...)
```

## 4. Interface hygiene, Import-Light, zero-alloc disabled, and early exit (G6, G9, G10)

```python
# ❌ Anti-pattern: hidden layout default, implicit global config, alloc when disabled, method-name branch
def gather_block_tables(self, idx_mapping, num_reqs_padded: int | None = None): ...
layout = get_kv_connector_cache_layout()                        # returns None outside worker context
class ThinkingBudgetState:
    def __init__(self, max_num_reqs, enabled):
        self.budget = UvaBackedTensor(max_num_reqs, ...)        # allocates GPU/UVA even when disabled
use_dense = self.speculative_config.use_ngram()                 # hard-codes algorithm identity

# ✅ Canonical: explicit required args, zero-alloc guard, top-level fast path, Import-Light, capability query
def gather_block_tables(self, idx_mapping: torch.Tensor, num_reqs_padded: int): ...

class ThinkingBudgetState:
    def __init__(self, max_num_reqs: int, enabled: bool):
        self.enabled = enabled
        if not self.enabled:
            return                                              # zero GPU/UVA allocation when disabled

# DefaultModelState.prepare_inputs() entry: if self.rope_state is None: return {}
# spec_decode/*/config.py & sample/logits_processor/: import torch/numpy only under if TYPE_CHECKING:
use_dense = bool(
    self.speculative_config and self.speculative_config.speculator_config.prefer_dense_token_history
)
```
