# vLLM ModelRunner V2 架构、边界约束与维护者设计哲学深度解析

> **代码基线**：`vllm/`（`HEAD = 926791a3fec9371f7cf7b3c3858ceff576a81128`，简称 `926791a3fe`）  
> **覆盖范围**：`vllm/v1/worker/gpu/` 全部 **122 个文件（32,928 LOC）**，并涵盖直接上下游宿主与入口 [gpu_worker.py](../vllm/vllm/v1/worker/gpu_worker.py)、[mm_encoder_model_runner.py](../vllm/vllm/v1/worker/mm_encoder_model_runner.py) 及设计文档 [model_runner_v2.md](../vllm/docs/design/model_runner_v2.md)  
> **实证基础**：基于 `vllm/v1/worker/gpu/` 全部 **809 个历史提交**（2025-11-21 至 2026-11-30）、**807 个可解析 PR**（含 412 个核心层 PR 与 500 个子系统 PR）的全量 Git 与 GitHub GraphQL Review 审计，以及 **154 条经逐字核验的维护者 Review 引语**与 Before/After 源码对照。

---

## 一、总体定位、架构演进与核心设计原理

### 1.1 MRV2 定位与演进脉络

在当前 `HEAD`（`926791a3fe`）下，位于 [model_runner.py](../vllm/vllm/v1/worker/gpu/model_runner.py) 的 `GPUModelRunner`（即 **ModelRunner V2，简称 MRV2**）已彻底取代 ModelRunner V1，成为 vLLM 唯一的 GPU `ModelRunner`。从诞生到完成世代更替，MRV2 仅用时约 12 个月，却完成了从“7,285 行单体巨石 + CPU-First 状态表 + 多重继承 Mixin”向“GPU-Native 持久状态 + 零同步异步优先 + 多态与声明式微内核编排”的范式跃迁：

1. **起源与范式奠基（2025-08 – 2026-01）**：
   - RFC `#23446`（`@WoosukKwon`, `[RFC]: Redesigning Persistent Batch in vLLM`）提出将持久化请求状态与单步批次彻底解耦；奠基 PR `#25266`（`30b44a1598`, `2025-11-21`, `@WoosukKwon`）合入首批 8 个核心文件，引入 `RequestState`、GPU 常驻 `BlockTables`、Triton 原生采样器，并将 Full CUDA Graph 调度前移至 Attention Metadata 准备之前。
   - PR `#31965` / `#32083` / `#33055`（`@WoosukKwon`）创立 [buffer_utils.py](../vllm/vllm/v1/worker/gpu/buffer_utils.py)（`UvaBufferPool`、`UvaBackedTensor`、`StagedWriteTensor`），彻底消除昂贵的全局 `async_barrier`。
2. **契约成型与官方设计宣言（2026-01 – 2026-03）**：
   - PR `#32742`（`@njhill`）以 No-Op 空对象组合模式建立 [kv_connector.py](../vllm/vllm/v1/worker/gpu/kv_connector.py)；`#33960` → `#34724`（`@ZhanqiuHu`/`@WoosukKwon`）落地 PP 并确立“前向输入地址显式可见”铁律；`#34786`、`#35172`、`#37488` 依次抽离 `cp_utils.py`、`warmup.py`、`eplb_utils.py`；`#35959`（`@LucasWilkinson`）以 `BatchExecutionDescriptor` 重构可扩展 CUDA Graph 分发；`#35350`/`#35621`（`@WoosukKwon`/`@njhill`）确立 `model_states/` 多态层。
   - PR `#35819`（`4f85bae9d6`, `@WoosukKwon`）合入官方设计文档 [model_runner_v2.md](../vllm/docs/design/model_runner_v2.md#L202-L206)，写下所有 MRV2 PR 的最高审查门槛：
     > "MRV2 changes should meet a higher code quality bar. As feature gaps with V1 are filled, features should be reconsidered from first principles in the MRV2 design context instead of quickly porting V1 behavior.
     > A key requirement is preserving modularity and clean abstraction boundaries, even if that requires more upfront design iteration."
     > —— `@WoosukKwon`，[model_runner_v2.md](../vllm/docs/design/model_runner_v2.md#L202-L206)（PR `#35819`）
3. **生产大特性补齐与可插拔边界划线（2026-04 – 2026-08）**：
   - `#41286`（`@yewentao256`）与 `#47172`（`@njhill`）统筹 V1→V2 迁移，明确拒绝移植收益低于复杂度的历史债（如 shared-prefix cascade attention）；`#42187`（`@njhill`）实现零气泡异步 PP 广播；`#46570`（`@LucasWilkinson`）引入影子批设计的 `pcp_manager.py`；`#38390`（`@yewentao256`/`@njhill`）引入 `ec_connector.py`；`#51718`（`@LucasWilkinson`）与 `#53306`（`@njhill`）完成 KV 布局标准化与独立 throwaway pool 图显存估算。
   - RFC `#51212`（`[RFC]: Model Runner V2 Pluggable Design`）与后续 `#61995` 明确确立 **GPU-Native / Zero GPU Burden** 底线：保持高层模块化，拒绝在 `model_runner.py` 热路径插入侵入式 Layer-3 Hook 或跨硬件子类化继承。
4. **多维并发扩展与插件体系完善（2026-09 – 2026-10）**：
   - `#50945` & `#51700`（`@specture724`）落地 DBO 微批重叠与 FULL CG 捕获；`#53781`（`@MatthewBonanni`）接入 HiSparse 并以强硬 Review 守住 `ActiveKVConnector` 连接器无关契约；`#53934`（`@almogtavor`）落地 Elastic EP；`#56497` 落地全新 Import-Light `LogitsProcessor` 契约；`#60989` 与 `#63205`/`#68798` 统一自回归草稿基类与 `SpeculatorConfig` 能力声明体系。
5. **彻底移除 MRV1，成为唯一实现（2026-11）**：
   - PR `#63373`（commit `aac1b2a4f3`, `2026-11-07`, `@WoosukKwon`, `[Core] Remove Model Runner V1`）全仓库共变更 **435 个文件、`+1,693 / -40,769` LOC**，其中 `vllm/v1/worker/` 目录变更 **42 个文件、`+167 / -10,832` LOC**（彻底删除 7,285 行 `gpu_model_runner.py`、1,118 行 `gpu_input_batch.py`、439 行 `block_table.py` 及 V1 专属 Mixin 与采样器），并主动放弃不再移植的 V1 遗留项（`custom_class` speculator、`use_heterogeneous_vocab` TLI、`dflash`/`dspark` 之外的旧并行草稿、`NGramPerReqLogitsProcessor` 及 V1 `logits_processor` API）。

#### ModelRunner V1 (`aac1b2a4f3~1`) vs ModelRunner V2 (`HEAD 926791a3fe`) 六维范式切换

| 对比维度 | ModelRunner V1（`aac1b2a4f3~1`） | ModelRunner V2（`HEAD 926791a3fe`） |
| :--- | :--- | :--- |
| **代码规模与拓扑形态** | 单体巨石：`gpu_model_runner.py` 7,285 行 + `gpu_input_batch.py` 1,118 行 + `block_table.py` 439 行；多重继承 3 个 Mixin，内联全部模型特异逻辑 | 极简编排器 + 组合 + 多态：[model_runner.py](../vllm/vllm/v1/worker/gpu/model_runner.py) 仅 2,684 行（仅保留 `LoRAModelRunnerMixin`）；通用能力拆为 19 个平级模块，模型差异下沉 `model_states/` |
| **请求槽位与批次关系** | 强耦合紧凑数组：`InputBatch` 兼任持久表与当前 batch；退出须 `condense()` 搬移尾部填洞，重排须逐数组 `swap_states()` | 完全解耦槽位池 + 间接寻址：[RequestState](../vllm/vllm/v1/worker/gpu/states.py#L9-L134) 分配稳定 `req_idx` 直至结束/抢占；每步仅构造轻量 `idx_mapping`，所有 Triton kernel 核内间接寻址，彻底消灭 `condense()`/`swap_states()` |
| **状态权威来源** | CPU-First + 异步补丁：`token_ids_cpu`、`block_table.cpu` 为主拷贝，每步整段 `copy_to_gpu()`/`commit_block_table()`，异步模式叠双路径分支 | GPU-Native + 差量暂存写：`all_token_ids`、`total_len`、`num_computed_tokens`、`last_sampled_tokens`、`draft_tokens` 及 `block_tables` 均以 GPU/UVA 为权威；CPU 仅 `stage_write` 差量，CPU `num_computed_tokens_np` 仅作乐观上界 |
| **同步 / 异步路径** | 存在显式双分支（`if not self.use_async_scheduling:`）与步首 `prepare_inputs_event.synchronize()` 屏障 | 统一异步优先（Async-First）无分支主干：无条件返回 `AsyncOutput` / `AsyncPoolingOutput`；`UvaBufferPool` 按 `max_concurrent_batches` 轮转消除常规同步；`@with_gpu_sync_check` 强制门控热路径零意外同步 |
| **Block Table & Slot Mapping** | CPU 维护二维整表，每步全量提交，每次 `condense`/`swap` 移动整行 | [BlockTables](../vllm/vllm/v1/worker/gpu/block_table.py#L34-L290) 通过 `StagedWriteTensor` / `FusedStagedWriter` 增量融合写入；单次 Triton gather 兼做脏行清零与滑动窗口 Null-Block 屏蔽；单次 slot kernel 融合 DCP 交错坐标与 `PAD_SLOT_ID` 填充 |
| **抢占与流式输入语义** | 依赖 `CachedRequestState` 与 `resumed_from_preemption` 局部修补 | `SchedulerOutput.preempted_req_ids` 令 `finish_requests()` 立即回收 GPU 槽位；恢复时作为 `scheduled_new_reqs`（`prefill_len >= prompt_len`）干净重建；流式更新先 `_remove_request` 再重加 |

#### `vllm/v1/worker/gpu/` 全量 122 文件目录全景（32,928 LOC）

| 子目录 | 文件总数 | 非空文件 | 空 `__init__.py` | 代码行数（LOC） | 核心定位 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 根目录 `gpu/` | 21 | 20 | 1 | 10,684 | 核心编排与状态底座（8）、CG/Warmup/DBO（3）、并行与均衡（5）、连接器/LoRA/结构化输出（4） |
| `model_states/` | 9 | 9 | 0 | 1,994 | 模型架构差异多态封装层（`ModelState` 及内置子类与 EVS/PromptEmbeds/RecoverSSM 辅助） |
| `metrics/` | 2 | 1 | 1 | 42 | 零分配单 pass Triton logits NaN 统计 |
| `mm/` | 5 | 4 | 1 | 728 | 多模态编码缓存、分模态编码执行、多模态 LoRA、统一多维 RoPE 状态 |
| `pool/` | 2 | 1 | 1 | 210 | 非生成类池化/分类/Late-Interaction 独立执行子系统 |
| `sample/` | 19 | 18 | 1 | 5,800 | GPU 原生采样器、Gumbel-Max、内置/自定义 `LogitsProcessor`、Logprobs、TP 批分片与水印核 |
| `spec_decode/` | 64 | 60（含 12 非空 `__init__.py`） | 4 | 13,470 | 顶层 `__init__.py` + 47 个核心与实现文件 + 16 个子目录占位 `__init__.py`（5 大范式 16 实现目录） |
| **合计** | **122** | **113** | **9** | **32,928** | **完整覆盖 MRV2 全部运行时与子系统** |

---

### 1.2 全链路架构分层图与单步异步执行流

#### 图 1：ModelRunner V2 全链路分层架构

```mermaid
flowchart TD
    EC["EngineCore (step / step_with_batch_queue)\nSchedulerOutput + GrammarOutput"] --> W["gpu_worker.py: Worker\n(@with_gpu_sync_check, CuMem Pools, PP P2P)"]
    W -->|"is_mm_encoder_only=True"| MMER["mm_encoder_model_runner.py\nMMEncoderModelRunner (Semaphore Guard)"]
    W -->|"Standard GPU Runner"| MR["model_runner.py: GPUModelRunner\n极简两阶段编排器 (execute_model / sample_tokens / pool)"]

    subgraph CORE["核心状态与零拷贝基础设施"]
        BUF["buffer_utils.py\nUvaBufferPool / UvaBackedTensor / StagedWriteTensor / FusedStagedWriter"]
        ST["states.py\nRequestState (稳定 req_idx 槽位池)"]
        IB["input_batch.py\nInputBuffers + InputBatch + 6 Triton Kernels"]
        BT["block_table.py\nBlockTables (128B 对齐 / SWA 屏蔽 / DCP Slot)"]
        AT["attn_utils.py\nAttentionGroup / FastPrefill / build_attn_metadata"]
        AS["async_utils.py + shutdown.py\nAsyncOutput / AsyncPoolingOutput / free_before_shutdown"]
    end

    subgraph RUNTIME["运行时、并行与外部扩展层"]
        CG["cudagraph_utils.py + warmup.py + ubatch_utils.py\nBatchExecutionDescriptor / ModelCudaGraphManager / UBatchRunner"]
        PAR["dp_utils.py + pp_utils.py + cp_utils.py + pcp_manager.py + eplb_utils.py\nDPSyncState / PPHandler / PCPManager / EPLBController"]
        EXT["kv_connector.py + ec_connector.py + lora_utils.py + structured_outputs.py + metrics/logits.py\nNo-Op Connectors / LoraState / StructuredOutputsWorker"]
    end

    subgraph POLY["模型多态与四大专用子系统"]
        MS["model_states/ (9 files + get_model_state_cls)\nModelState / Default / MambaHybrid / EncoderOnly / EncoderDecoder"]
        SM["sample/ (19 files)\nSampler / Gumbel-Max / LogitsProcessor / BatchSharder / PromptLogprobs"]
        SP["spec_decode/ (64 files, 5 范式 16 目录)\nSpeculatorConfig / BaseSpeculator / RejectionSampler / AdaptiveVerification"]
        MM["mm/ (5 files) + pool/ (2 files)\nEncoderCache / EncoderRunner / RopeState / PoolingRunner"]
    end

    MR --> CORE
    MR --> RUNTIME
    MR --> POLY
    BUF -.-> ST
    BUF -.-> BT
    BUF -.-> SM
    BUF -.-> MM
    EXT -.->|"Grammar Bitmask"| SM
    SM -.->|"Composition: apply_sampling_params"| SP
    MM -.-> MS
```

#### 图 2：单步两阶段异步执行流水线（Two-Phase Async Step Pipeline）

```mermaid
sequenceDiagram
    participant EC as EngineCore (CPU)
    participant W as Worker (@with_gpu_sync_check)
    participant MR as GPUModelRunner
    participant GPU as GPU main_stream
    participant SIDE as copy_stream / pp_broadcast

    EC->>W: 1. execute_model(scheduler_output)
    par GPU 前向准备与执行
        W->>MR: execute_model(scheduler_output, intermediate_tensors)
        MR->>MR: Phase 1 - update_pp -> finish -> free -> add -> update -> apply_staged_writes
        MR->>MR: gather_batch_req_state (sort_batch_req_ids) + dispatch_cg_and_sync_dp
        MR->>GPU: Phase 2 - Triton prepare_prefill / pos_seq_lens / combine_sampled_draft / gather_bt / slot_mappings
        MR->>GPU: preprocess_state (Mamba) + LoRA + DCP/DBO/PCP + ec_connector(prepare_inputs_embeds) + prepare_inputs
        MR->>GPU: Phase 3 - kv_connector.pre_forward -> FULL/DBO/PW/Eager Forward -> finish_forward
        MR-->>W: 暂存 ExecuteModelState (非末 PP 返回 IntermediateTensors[:num_tokens]，末 PP 返回 None)
    and CPU 并行语法计算
        EC->>EC: scheduler.get_grammar_bitmask() -> GrammarOutput
    end

    EC->>W: 2. sample_tokens(grammar_output)
    W->>MR: sample_tokens(grammar_output)
    MR->>GPU: 可选 PCP restore_for_sampling -> compute_logits (+ BatchSharder)
    MR->>SIDE: StructuredOutputsWorker - copy_stream 异步 H2D bitmask
    SIDE-->>GPU: main_stream.wait_stream(copy_stream) -> _apply_grammar_bitmask_kernel
    MR->>GPU: Sampler / RejectionSampler (+ metrics.get_num_nans) + optional pp_handler.broadcast
    MR->>SIDE: 构造 AsyncOutput (copy_stream.wait_stream(main_stream) 入队 D2H + record blocking copy_event)
    par D2H 拷贝与 GPU 后处理/草稿重叠
        SIDE->>SIDE: 异步 D2H - sampled_tokens / logprobs / num_nans / prompt_logprobs
    and 主计算流继续推进
        MR->>GPU: kv_connector.post_forward(defer_finalize=has_spec) + 可选 gather_mm(draft_lookahead=1)
        MR->>GPU: postprocess_sampled() - Triton post_update + model_state.postprocess_state
        MR->>GPU: 可选 speculator.propose(draft_context) -> req_states.draft_tokens -> pcp.sync_drafts -> pp.broadcast_drafts
        MR->>MR: kv_connector.finalize_step() + @step_eplb_after -> eplb.step()
    end
    MR-->>EC: 立即返回 AsyncOutput 句柄
    EC->>SIDE: 稍后调用 async_output.get_output() - 同步 copy_event 并物化 ModelRunnerOutput
```

---

### 1.3 五大底层设计原理

1. **GPU-Resident 持久状态与 UVA / StagedWrite 零拷贝**：
   请求生命周期内的全部核心状态（`all_token_ids`、`total_len`、`num_computed_tokens`、`last_sampled_tokens`、`draft_tokens`、`block_tables`、采样超参）按固定 `req_idx` 驻留于 GPU 或 UVA 主机页锁内存，彻底废除 V1 的 `condense()` 与 `swap_states()`。正如官方设计文档所述：
   > "Instead of expanding per-request sampling states to match per-logit shapes, MRV2 uses indirection (`idx_mapping`) inside kernels to map each logits vector to the right request state. This simplifies support for complex sampling parameters and logits processors."
   > —— `@WoosukKwon`，[model_runner_v2.md](../vllm/docs/design/model_runner_v2.md#L161-L163)
   CPU 仅通过 `UvaBufferPool`（按 `max_concurrent_batches` 轮转槽位）与 `StagedWriteTensor` / `FusedStagedWriter` 发送差量更新，以单次 Triton scatter 写入 GPU，既消灭了每步整表 H2D 拷贝，又移除了粗粒度 `async_barrier`。
2. **零隐式 CPU-GPU 同步与异步优先（Async-First）两阶段执行**：
   MRV2 不再保留“同步 vs 异步”双路径分支。生成模型无条件返回 `AsyncOutput`，池化模型返回 `AsyncPoolingOutput`，将 D2H 拷贝与主计算流上的 `postprocess_sampled()`、`speculator.propose()` 及下一步调度完全重叠。`Worker` 在 warmup 结束后激活 [gpu_sync_debug.py](../vllm/vllm/utils/gpu_sync_debug.py#L1-L403) 的 `@with_gpu_sync_check`，不仅捕获显式 CUDA 同步，还通过 monkey-patch `Tensor.to`/`cuda`/`copy_` 精准拦截因 CPU 张量未 pinned 或非密集排布引发的静默驱动同步。同时，一切可能由 GPU 动态决定的长度（如投机接受数、自适应验证裁剪后的 `cu_num_logits`、chunked prefill 掩码）均遵循 **GPU-as-Source-of-Truth**，绝不在 CPU 侧猜测并同步。
3. **`model_runner.py` 极简编排宪法与组合模式**：
   [model_runner.py](../vllm/vllm/v1/worker/gpu/model_runner.py#L3-L17) 文件头明文立宪：*"Be paranoid about changing this file. It should remain stable. Be even more paranoid about adding new lines. It should remain minimal."* MRV2 坚决摒弃 V1 的多重继承 Mixin 模式（仅历史遗留 `LoRAModelRunnerMixin`），新特性一律采用**强类型组合 + No-Op 空对象单态**（`KVConnector`/`ECConnector`）、**声明式装饰器**（`@step_eplb_after`）或**模块级协同函数**（`warmup.py`、`eplb_utils.preserve_serving_state`），使核心编排器保持线性可读、常见路径零负担。
4. **基于 `ModelState` / `SpeculatorConfig` / `LogitsProcessor` 的多态与声明式扩展**：
   模型家族差异（M-RoPE、EVS 剪枝、PromptEmbeds、Encoder-Decoder、Encoder-Only、Mamba/GDN/RecoverSSM、Diffusion LLM）完全收拢到 `model_states/` 多态层与 `model.get_model_state_cls()`；投机解码通过 Import-Light 的 `SpeculatorConfig` 能力属性（而非 `method == ...` 字符串分支）驱动 `BaseSpeculator` / `DraftModelSpeculator`；自定义采样插件通过冻结只读窄视图 `LogitsProcRequestState` 接入。所有可选特性贯彻 **Pay-for-What-You-Use（禁用零分配）** 与 **常见路径顶层早退**。
5. **Triton 原生化与静态地址 CUDAGraph 一等公民**：
   动态索引、掩码打包、N-gram/Suffix 扫描、占位草稿过滤、DCP 交错映射、Grammar 位图应用与 NaN 计数全部以单 pass Triton kernel 实现，避免 PyTorch 零碎小算子发射开销与数据依赖形状引发的隐式 sync。Full CUDA Graph 升格为一等公民：先由 `BatchExecutionDescriptor` 决断图模式与 padding 尺寸，再构造 Attention Metadata；所有前向输入与图输出缓冲区（`InputBuffers`、`input_block_tables`、`slot_mappings` 128B 行对齐、`ModelCudaGraphManager` 持久输出、`UBatchRunner`/`PCPManager` 私有静态缓冲）地址恒定，并普遍采用 `+1` 尾随 CTA 顺手清零越界 padding 槽位（Padding Hygiene）。

---

## 二、关键模块深度拆解与边界范围

本节按 8 大模块群系统拆解 `vllm/v1/worker/gpu/` 全部 **122 个文件**（连同入口 `gpu_worker.py` 与 `mm_encoder_model_runner.py`），逐一厘清核心抽象、设计原理、状态所有权与不可触碰的硬性不变量。

### 2.1 核心编排与状态底座（`gpu_worker.py` + 核心 8 文件 + 根 `__init__.py`）

> 覆盖文件：[gpu_worker.py](../vllm/vllm/v1/worker/gpu_worker.py)（1,990 行）、[__init__.py](../vllm/vllm/v1/worker/gpu/__init__.py)（0 行）、[model_runner.py](../vllm/vllm/v1/worker/gpu/model_runner.py)（2,684 行）、[buffer_utils.py](../vllm/vllm/v1/worker/gpu/buffer_utils.py)（415 行）、[states.py](../vllm/vllm/v1/worker/gpu/states.py)（134 行）、[input_batch.py](../vllm/vllm/v1/worker/gpu/input_batch.py)（759 行）、[block_table.py](../vllm/vllm/v1/worker/gpu/block_table.py)（432 行）、[attn_utils.py](../vllm/vllm/v1/worker/gpu/attn_utils.py)（595 行）、[async_utils.py](../vllm/vllm/v1/worker/gpu/async_utils.py)（331 行）、[shutdown.py](../vllm/vllm/v1/worker/gpu/shutdown.py)（22 行）。

#### 1. 进程宿主与零同步门控：`gpu_worker.py`
- **核心职责与关键抽象**：`Worker`（[gpu_worker.py](../vllm/vllm/v1/worker/gpu_worker.py#L243-L1945)）托管设备分布式环境、CuMem 内存池（`weights`/`kv_cache`/`runtime`/`workspace`）、睡眠/唤醒与热重载（`WeightTransferEngine`）、PP 跨级 `IntermediateTensors` 收发（`isend/irecv`、`PPTransport` 与惰性同步包装 `AsyncIntermediateTensors` [L206-L235](../vllm/vllm/v1/worker/gpu_worker.py#L206-L235)）及 Profiler。`_make_model_runner()`（[L637-L645](../vllm/vllm/v1/worker/gpu_worker.py#L637-L645)）在 `WorkspaceManager` 初始化之后按 `vllm_config.is_mm_encoder_only` 构造 `MMEncoderModelRunner` 或 `GPUModelRunner`。
- **设计原理**：基础设施与模型执行解耦；启动期严格按 `load_model()` → `determine_available_memory()`（`profile_run` + `profile_cudagraph_memory`）→ `get_kv_cache_layer_configs()` / `update_max_model_len()` → `initialize_from_config()` → `compile_or_warm_up_model()` 顺序推进，并在 warmup 末尾调用 `enable_gpu_sync_check()`（[L1292](../vllm/vllm/v1/worker/gpu_worker.py#L1292)）将“零隐式同步”从口头约定升级为运行期强制门控。
- **状态归属与边界**：**独占**进程分布式状态、CuMem 池、PP 传输句柄、Profiler；**不负责**请求槽位、批次排序、Triton 输入准备、注意力元数据与采样。**硬约束**：非独立 CPU runner 必须具备 Triton（[L252-L253](../vllm/vllm/v1/worker/gpu_worker.py#L252-L253)）；`execute_model`/`sample_tokens` 均受 `@with_gpu_sync_check` 约束；Pooling 模型在 `execute_model()` 末尾直接内联触发 `model_runner.pool()`（[L1557-L1585](../vllm/vllm/v1/worker/gpu_worker.py#L1557-L1585)）；`shutdown()` 必须在解释器退出前依次调用 `model_runner.shutdown()` 与 `CuMemAllocator.release_pools()`（[L1931-L1942](../vllm/vllm/v1/worker/gpu_worker.py#L1931-L1942)）。

#### 2. 顶层极简编排器：`model_runner.py`
- **核心职责与关键抽象**：`GPUModelRunner(LoRAModelRunnerMixin)`（[model_runner.py](../vllm/vllm/v1/worker/gpu/model_runner.py#L209-L2638)）通过瞬态载荷 `ExecuteModelState`（[L2640-L2650](../vllm/vllm/v1/worker/gpu/model_runner.py#L2640-L2650)）衔接 `execute_model()` 与 `sample_tokens()`/`pool()`；`gather_batch_req_state()` 经 `sort_batch_req_ids()`（[L2672-L2684](../vllm/vllm/v1/worker/gpu/model_runner.py#L2672-L2684)，保证 verification/decode → short_extend → prefill 顺序以满足后端 `split_decodes_and_prefills`）产出 CPU 批次快照 `BatchReqState`（[L2653-L2669](../vllm/vllm/v1/worker/gpu/model_runner.py#L2653-L2669)）。
- **设计原理**：单步状态更新拆分为 6 个严格有序的短方法：`update_pp_decode_requests` → `finish_requests` → `free_states` → `add_requests` → `update_requests` → `block_tables.apply_staged_writes`（[L1876-L1888](../vllm/vllm/v1/worker/gpu/model_runner.py#L1876-L1888)）；前向输入张量（`input_ids`、`positions`、`inputs_embeds`、`intermediate_tensors`）显式透传给 `self.model(...)` 以便肉眼审计 CUDA Graph 地址一致性；`sample_tokens()` 刻意在 `postprocess_sampled()` 和 `speculator.propose()` **之前**创建 `AsyncOutput`（[L2376-L2452](../vllm/vllm/v1/worker/gpu/model_runner.py#L2376-L2452)），最大化 D2H 与 GPU 后处理的重叠。
- **状态归属与边界**：**独占**步进状态机、`ExecuteModelState`、`decode_query_len`、非首 PP rank 持久化 `intermediate_tensors`（[L590-L605](../vllm/vllm/v1/worker/gpu/model_runner.py#L590-L605)）、`output_copy_stream`/`main_stream`、动态属性 `dp_size`/`dp_rank`（不缓存以适配 Elastic EP，[L612-L620](../vllm/vllm/v1/worker/gpu/model_runner.py#L612-L620)）及 `draft_context()`（[L632-L636](../vllm/vllm/v1/worker/gpu/model_runner.py#L632-L636)）。**借用/组合**全部运行时、模型状态与采样/投机/池化组件。**硬约束**：
  1. `set_default_max_concurrency(vllm_config.max_concurrent_batches)`（[L263](../vllm/vllm/v1/worker/gpu/model_runner.py#L263)）必须先于一切 `UvaBufferPool` 持有者构造；
  2. `_remove_request` 必须先 `model_state.remove_request` 再 `req_states.remove_request`（[L1268-L1272](../vllm/vllm/v1/worker/gpu/model_runner.py#L1268-L1272)）；`finish_requests` 须先仅向 `finished_req_ids` 通知 `pooling_runner`/`speculator`，再对 `finished | preempted` 按 `sorted(...)` 释放槽位（[L1286-L1300](../vllm/vllm/v1/worker/gpu/model_runner.py#L1286-L1300)），保障全 TP 组 `free_indices` 严格一致；
  3. PP 角色分权：仅首 PP rank 持 `EncoderCache` 与 `ECConnector`，仅末 PP rank 持 `Sampler`/`RejectionSampler`/`Speculator`/`PromptLogprobsWorker`/`StructuredOutputsWorker`/`PoolingRunner`；
  4. `sample_tokens()`/`pool()` 入口即清空 `execute_model_state`，若其为 `None`（前序 `execute_model` 异常）直接返回 `None` 交由 `EngineCore` 重抛原始异常。

#### 3. 零拷贝与增量写入底座：`buffer_utils.py`
- **核心职责与关键抽象**：提供 5 个全 V2 共享原语：`UvaBuffer`（pinned CPU + 零拷贝设备视图 [L39-L48](../vllm/vllm/v1/worker/gpu/buffer_utils.py#L39-L48)）、`NonUvaBuffer`（无 UVA 或 NVIDIA Confidential Computing 回退，含 `register_inplace_h2d_target` [L51-L86](../vllm/vllm/v1/worker/gpu/buffer_utils.py#L51-L86)）、`UvaBufferPool`（按 `max_concurrency` 轮转、2 的幂动态扩容 [L89-L144](../vllm/vllm/v1/worker/gpu/buffer_utils.py#L89-L144)）、`UvaBackedTensor`（小规模 CPU 频繁读写 / GPU 只读状态 [L146-L166](../vllm/vllm/v1/worker/gpu/buffer_utils.py#L146-L166)）、`StagedWriteTensor`（大规模或 GPU 原地更新张量，支持 `uva_instead_of_gpu=True` 省显存与 1-D `ndarray`/`array` 零拷贝引用暂存，单次 2D Triton `_apply_write_kernel` scatter [L169-L299](../vllm/vllm/v1/worker/gpu/buffer_utils.py#L169-L299)）以及 `FusedStagedWriter`（多组 `StagedWriteTensor` 合并单核跨组写入 [L301-L367](../vllm/vllm/v1/worker/gpu/buffer_utils.py#L301-L367)）。
- **设计原理**：以环形多槽轮转替代主线程同步屏障；以差量 staging 消除整表 H2D 拷贝。
- **状态归属与边界**：**独占**环形缓冲槽位与暂存队列；**不负责**业务语义与 GPU reader 退休同步。**硬约束**：调用方必须保证轮转 `max_concurrency` 次回槽前上一次 GPU reader 已退休（[L92](../vllm/vllm/v1/worker/gpu/buffer_utils.py#L92)）；传入 `stage_write` 的 `ndarray`/`array` 在 `apply_write()` 前严禁原地修改（[L223-L225](../vllm/vllm/v1/worker/gpu/buffer_utils.py#L223-L225)）；`FusedStagedWriter` 仅支持 `int32`（[L308, L398](../vllm/vllm/v1/worker/gpu/buffer_utils.py#L308-L398)）。

#### 4. 持久化请求槽位池：`states.py`
- **核心职责与关键抽象**：`RequestState`（[states.py](../vllm/vllm/v1/worker/gpu/states.py#L9-L134)）以栈式 `free_indices` 管理容量 `max_num_reqs` 的稳定槽位，维护全模型最小公共张量：`all_token_ids`（默认 `uva_instead_of_gpu=True`，高频扫描投机器切 `use_dense_all_token_ids=True` 驻留 HBM [L37-L42](../vllm/vllm/v1/worker/gpu/states.py#L37-L42)）、`prompt_len`、`prefill_len`（含抢占恢复已生成 token，恒 `>= prompt_len` [L43-L53](../vllm/vllm/v1/worker/gpu/states.py#L43-L53)）、`total_len`、`num_computed_tokens`（GPU 权威 + CPU 乐观镜像 `num_computed_tokens_np`）、`num_computed_prefill_tokens`、`last_sampled_tokens`、`max_seq_len`、`draft_tokens`、`next_prefill_tokens`。
- **设计原理**：纯数据容器、零模型/特性污染；显式区分 `prompt_len` / `prefill_len` / `total_len` 根治抢占恢复、chunked prefill、prompt logprobs 与 penalty 语义冲突。
- **状态归属与边界**：**独占** `req_id <-> req_idx` 映射与通用请求级 token/长度/草稿状态；**不负责**单步排序、块表、采样超参、LoRA 或任何模型私有状态。**硬约束**：`num_computed_tokens_np` 仅作上界估算，严禁假定与 GPU 值相等；`remove_request()` 不清零历史张量，新入槽 `add_request()` 必须覆写消费字段并配合 `apply_staged_writes()` 生效。

#### 5. 静态输入缓冲与 GPU-Native 批处理核：`input_batch.py`
- **核心职责与关键抽象**：`InputBuffers`（[input_batch.py](../vllm/vllm/v1/worker/gpu/input_batch.py#L23-L39)）持有地址恒定的静态 GPU 缓冲（`input_ids`、`positions`、`is_padding`、`query_start_loc`、`seq_lens`、`dcp_local_seq_lens`）；`InputBatch`（`@dataclass(slots=True)`，[L42-L228](../vllm/vllm/v1/worker/gpu/input_batch.py#L42-L228)）封装单步切片视图与 `make_dummy()` / `set_dummy_context()`；内置 6 个核心 Triton Kernels：
  1. `prepare_prefill_inputs`（[L279-L353](../vllm/vllm/v1/worker/gpu/input_batch.py#L279-L353)）：搬运 prefill chunk 并前瞻预取 `next_prefill_tokens`；
  2. `prepare_pos_seq_lens`（[L356-L411](../vllm/vllm/v1/worker/gpu/input_batch.py#L356-L411)）：`(num_reqs + 1,)` 网格并行写 `positions`/`seq_lens`，尾随 `+1` CTA 顺手清零 `seq_lens[num_reqs:max_num_reqs]`；
  3. `combine_sampled_and_draft_tokens`（[L414-L513](../vllm/vllm/v1/worker/gpu/input_batch.py#L414-L513)）：单核计算 `logits_indices`、GPU 闭环回填 `last_sampled_tokens`（兼容 `NUM_NEW_SAMPLED_TOKENS=0` 扩散模型）与 `draft_tokens`；
  4. `get_num_sampled_and_rejected`（[L516-L562](../vllm/vllm/v1/worker/gpu/input_batch.py#L516-L562)）：GPU 判定 `seq_len < prefill_len` 将未完结 chunked prefill 采样数归零；
  5. `post_update`（[L565-L686](../vllm/vllm/v1/worker/gpu/input_batch.py#L565-L686)）：单 warp 原子推进 `last_sampled_tokens`/`total_len`/`all_token_ids`/`output_bin_counts`/`num_computed_tokens`（可选写入 PP 草稿，静默跳过 `idx_mapping == -1`）；
  6. `post_update_num_computed_tokens`（[L689-L718](../vllm/vllm/v1/worker/gpu/input_batch.py#L689-L718)）与 `expand_idx_mapping`（[L721-L759](../vllm/vllm/v1/worker/gpu/input_batch.py#L721-L759)）。
- **状态归属与边界**：**独占**静态前向缓冲、单步视图与通用输入/后更新 kernel；**不负责**槽位增删、块表、M-RoPE 覆写与 PCP 切分。**硬约束**：`num_new_sampled_tokens in (0, 1)` 且 `num_scheduled_tokens >= num_logits`；`make_dummy`/`set_dummy_context` 必须原地写入 `InputBuffers` 保 FULL CG 指针稳定。

#### 6. 多组块表与 Slot Mapping 引擎：`block_table.py`
- **核心职责与关键抽象**：`make_slot_mappings()`（[block_table.py](../vllm/vllm/v1/worker/gpu/block_table.py#L18-L31)）按 16×int64（**128 字节**）对齐每组行步长（满足 DeepSeek-V4 CuTe DSL 压缩器 64B 对齐）；`BlockTables`（[L34-L290](../vllm/vllm/v1/worker/gpu/block_table.py#L34-L290)）维护持久 `block_tables: list[StagedWriteTensor]`、`num_blocks`、`FusedStagedWriter`、前向定址 `input_block_tables`/`slot_mappings` 以及 `uint64` 指针数组 `block_table_ptrs`/`input_block_table_ptrs`。
- **设计原理**：**指针数组化多组融合（Pointer-of-Pointers Fusion）**——无论混合模型包含多少 KV/Mamba/CrossAttention/Draft 组，刷写（`apply_staged_writes`）、聚集（`_gather_block_tables_kernel`，[L292-L349](../vllm/vllm/v1/worker/gpu/block_table.py#L292-L349)）和槽位计算（`_compute_slot_mappings_kernel`，[L351-L432](../vllm/vllm/v1/worker/gpu/block_table.py#L351-L432)）各自仅需 **1 次 Triton kernel 发射**。
- **状态归属与边界**：**独占**按 `req_idx` 持久块表、按 `batch_idx` 前向块表、`_num_dirty_rows` 与 `slot_mappings`；**不负责**物理 KV 块分配/前缀缓存（Scheduler）与块显存清零/CoW。**硬约束**：块 0 恒为保留 Null Block；gather 清除历史脏行并在 `cp_size == 1` 时将滑动窗口外已释放块屏蔽为 0 防 NaN 泄漏；slot kernel 用尾随 `+1` CTA 填 `PAD_SLOT_ID (-1)`，遇 `idx_mapping == -1` 或 `slot_mapping_enabled == False`（Mamba）或非本地 DCP token 均安全输出 `PAD_SLOT_ID`；`get_dummy_*` 必返回持久缓冲地址。

#### 7. 注意力后端装配与元数据构建：`attn_utils.py`
- **核心职责与关键抽象**：`AttentionCGSupportInfo`（[attn_utils.py](../vllm/vllm/v1/worker/gpu/attn_utils.py#L56-L71)，带 `.narrow()` 合并外部能力）、`FastPrefillHelper`（[L74-L134](../vllm/vllm/v1/worker/gpu/attn_utils.py#L74-L134)，尾部连续 KV-sharing 层仅计算 logits 位置）、三阶段 `init_attn_backend()`（[L200-L311](../vllm/vllm/v1/worker/gpu/attn_utils.py#L200-L311)）、`init_kv_cache()` / `bind_kv_caches()`（[L397-L450](../vllm/vllm/v1/worker/gpu/attn_utils.py#L397-L450)，兼容普通/HiSparse/`ExtensibleKVCache`）及通用 `build_attn_metadata()`（[L464-L595](../vllm/vllm/v1/worker/gpu/attn_utils.py#L464-L595)）。
- **设计原理**：纯函数式适配桥，屏蔽上百种 Attention Backend 细节；跨 KV 组和跨 microbatch 共享单一 `attn_backend_workspace`（各 ubatch 在同一 compute stream 串行发射 attention，[L279, L301-L309](../vllm/vllm/v1/worker/gpu/attn_utils.py#L279-L309)）；同构 Mamba 组跨组复用 metadata（含 capture 期，[L508-L511, L565-L573](../vllm/vllm/v1/worker/gpu/attn_utils.py#L565-L573)），并缓存 `_token_to_req_indices_cache`。
- **状态归属与边界**：**独占** `AttentionGroup` 分组、builder 生命周期、`FastPrefillHelper` 静态 `logits_indices_buf` 与共享 workspace；**不负责** Encoder-Only 无 KV 组（归 `EncoderOnlyModelState`）及底层后端内核。**硬约束**：`init_attn_backend` 先于 `init_kv_cache`；`FastPrefillHelper` 在无 prefill、`FULL` CG、DBO 或 active LoRA 时强制禁用。

#### 8. 异步输出流水线与进程清理：`async_utils.py` & `shutdown.py`
- **核心职责与关键抽象**：
  - `AsyncOutput`（[async_utils.py](../vllm/vllm/v1/worker/gpu/async_utils.py#L117-L255)）与 `AsyncPoolingOutput`（[L257-L303](../vllm/vllm/v1/worker/gpu/async_utils.py#L257-L303)）在独立 `copy_stream` 上 `wait_stream(main_stream)` 后非阻塞入队全部 D2H 拷贝，记录睡眠等待事件 `torch.Event(blocking=True)`（防多卡 spin-wait 争锁），并强引用保活所有源 GPU 张量直至 `get_output()` 同步完成（并在 `finally` 中收取 KV 传输结果与校验 NaN / EP fault）。`StepTimingCollector`（[L29-L115](../vllm/vllm/v1/worker/gpu/async_utils.py#L29-L115)）支撑 `profile_adaptive_verification()` 单次末尾同步批量计时；`new_d2h_stream()` / `stream()` / `async_copy_to_np()` 兼顾低开销与 NVIDIA CC 兼容。
  - `free_before_shutdown(vllm_config)`（[shutdown.py](../vllm/vllm/v1/worker/gpu/shutdown.py#L9-L22)）一次性清理 `cache_config.num_gpu_blocks`、`static_forward_context`、`_ROPE_DICT`、`WorkspaceManager` 及全局 graph pool，支撑同进程多次重建 engine。
- **硬约束**：**`copy_stream` 纯拷贝红线**——严禁在 `copy_stream` 上发射任何计算 kernel（如 EP `query_fault()` 必须先在 `main_stream` 算完，[async_utils.py](../vllm/vllm/v1/worker/gpu/async_utils.py#L145-L147)）；`get_output()` 仅调用一次；`free_before_shutdown` 须在设备同步与卸载图之后、删除 `model` 与 `gc.collect()` 之前调用。

---

### 2.2 模型特化多态层（`model_states/` 全部 9 文件 + 外部扩展机制）

> 覆盖文件：[__init__.py](../vllm/vllm/v1/worker/gpu/model_states/__init__.py)、[interface.py](../vllm/vllm/v1/worker/gpu/model_states/interface.py)、[default.py](../vllm/vllm/v1/worker/gpu/model_states/default.py)、[encoder_decoder.py](../vllm/vllm/v1/worker/gpu/model_states/encoder_decoder.py)、[encoder_only.py](../vllm/vllm/v1/worker/gpu/model_states/encoder_only.py)、[mamba_hybrid.py](../vllm/vllm/v1/worker/gpu/model_states/mamba_hybrid.py)、[mm_pruning.py](../vllm/vllm/v1/worker/gpu/model_states/mm_pruning.py)、[prompt_embeds.py](../vllm/vllm/v1/worker/gpu/model_states/prompt_embeds.py)、[recoverssm.py](../vllm/vllm/v1/worker/gpu/model_states/recoverssm.py)（共 9 文件、1,994 LOC）。

```mermaid
flowchart TD
    FAC["model_states/__init__.py: init_model_state() & resolve_model_state_cls()\n5 级优先级: get_model_state_cls > CrossAttention > ENCODER_ONLY > Hybrid/AttnFree > Default"]
    ABC["interface.py: ModelState (ABC) + ModelSpecificAttnMetadata\n持有首 PP EncoderRunner / 能力标志 / 完整步生命周期钩子"]
    DEF["default.py: DefaultModelState (supports_prompt_embeds=True)\n组合 RopeState / PromptEmbedsState / MultiModalPruner / mm_prefix_ranges"]
    ED["encoder_decoder.py: EncoderDecoderModelState\nWhisper/ASR 跨注意力 encoder_outputs + encoder_seq_lens_gpu"]
    EO["encoder_only.py: EncoderOnlyModelState\nBERT/RoBERTa 自建无 KV 双向注意力组 + token_type_ids"]
    MH["mamba_hybrid.py: MambaHybridModelState\nMamba/GDN/ShortConv + Prefix Precopy + ReplaySSM + RecoverSSM"]
    EXT["External Custom ModelState (model.get_model_state_cls)\nDiffusion LLM (num_new_sampled=0, custom_sampler) / LongcatNgram / Qwen3_5Slot"]

    PE["prompt_embeds.py: PromptEmbedsState\nUVA 指针表 + 单 Triton Kernel 覆盖"]
    MP["mm_pruning.py: MultiModalPruner\nEVS 位置通道剥离与 M-RoPE 重算"]
    RS["recoverssm.py: RecoverSSMState\nKDA RecoverSSM 提交与列索引复位"]

    FAC --> ABC
    ABC --> DEF
    ABC --> ED
    ABC --> EXT
    DEF --> EO
    DEF --> MH
    DEF -.->|"组合"| PE
    DEF -.->|"组合"| MP
    MH -.->|"组合"| RS
```

- **工厂与能力准入（[__init__.py](../vllm/vllm/v1/worker/gpu/model_states/__init__.py#L13-L59)）**：按严格 5 级优先级解析 `ModelState` 类，并在实例化前校验 `if enable_prompt_embeds and not cls.supports_prompt_embeds: raise ValueError(...)`（快速失败，拒绝静默忽略）。
- **多态契约基类（[interface.py](../vllm/vllm/v1/worker/gpu/model_states/interface.py#L28-L285)）**：定义双层元数据扩展协议 `ModelSpecificAttnMetadata`（`get_extra_common_attn_kwargs` / `get_extra_attn_kwargs`）与 `ModelState(ABC)`。当 `encoder_cache is not None`（首 PP rank）时自动初始化 `EncoderRunner` 与可选 `EncoderCudaGraphManager`；暴露 `supports_prompt_embeds`、`positions_depend_on_encoder`（为真时驱动 `pp_handler.relay_positions = True` 跨 PP 接力位置）、`num_new_sampled_tokens_per_step = 1`、`custom_sampler()`、`compute_sample_logits()`、`dummy_sampler_run()`、`preprocess_state()`/`postprocess_state()`、`capture_inner_cudagraphs()` 与 `get_additional_cg_support()`。
- **默认通用实现与组合辅助**：
  - `DefaultModelState`（[default.py](../vllm/vllm/v1/worker/gpu/model_states/default.py#L33-L294)）：`supports_prompt_embeds = True`，组合 `RopeState`、`MultiModalPruner`、`PromptEmbedsState` 与 `mm_prefix_ranges`（**刻意不放入 `EncoderCache`**，因 `EncoderCache` 仅存于首 PP rank 而所有 PP rank 都需构建 MM Prefix-LM 双向注意力元数据，[L76-L83](../vllm/vllm/v1/worker/gpu/model_states/default.py#L76-L83)）。在 `prepare_inputs_embeds()` 中对 PCP 空批（`num_tokens == 0`）返回清零 dummy embeds 防非法 TP all-reduce（[L160-L165](../vllm/vllm/v1/worker/gpu/model_states/default.py#L160-L165)）；若触发 EVS `recompute()` 则**必须立即调用 `apply_staged_writes()`** 使紧随其后的 `prepare_inputs()` 读到最新 M-RoPE 位置（[L173-L177](../vllm/vllm/v1/worker/gpu/model_states/default.py#L173-L177)）。
  - `PromptEmbedsState`（[prompt_embeds.py](../vllm/vllm/v1/worker/gpu/model_states/prompt_embeds.py#L14-L152)）：`add_request` 时离线一次性 H2D 并于 `gpu_tensors` 保活，步热路径通过 3 张 `UvaBackedTensor` 指针/长度表发射单个 `_apply_prompt_embeds_kernel` 覆盖 `inputs_embeds`，零 Python 循环、零步内 H2D。
  - `MultiModalPruner`（[mm_pruning.py](../vllm/vllm/v1/worker/gpu/model_states/mm_pruning.py#L18-L151)）：服务 Qwen2.5/3-VL 与 Nemotron-Nano-VL 的 EVS 剪枝——目标前向走 `recompute()` 重算并写回 M-RoPE 位置，草稿前向仅走 `strip()` 剥离尾部通道；本地镜像窗口计数以避免污染通用 `EncoderRunner.gather_mm_embeddings` 签名。
- **三大内置特化子类与外部扩展**：
  - `EncoderDecoderModelState`（[encoder_decoder.py](../vllm/vllm/v1/worker/gpu/model_states/encoder_decoder.py#L26-L197)）：直接继承 `ModelState`（禁 `prompt_embeds`、断言 `encoder_cache is not None` 与 `ubatch_idx == 0`）；编码输出不落盘 `encoder_cache.encoder_outputs`，而是由 `prepare_inputs()` 一次性交出 `encoder_outputs` 直写跨注意力 KV cache 后即清空引用；`encoder_seq_lens_gpu` 仅注入 `CrossAttentionManager` 组；有编码器调度的步骤由 runner 强制 `skip_compiled = True`（[model_runner.py](../vllm/vllm/v1/worker/gpu/model_runner.py#L1927-L1931)）。
  - `EncoderOnlyModelState`（[encoder_only.py](../vllm/vllm/v1/worker/gpu/model_states/encoder_only.py#L31-L241)）：继承 `DefaultModelState`（禁 `prompt_embeds`、断言 `ubatch_idx == 0`）；自行扫描 `AttentionType.ENCODER_ONLY` 层绑定零元素占位 `layer.kv_cache`、构造 `causal=False` 的 `encoder_attn_groups` 与 dummy 块表，经 `get_additional_cg_support()` 回报 CG 约束，并管理 `token_type_ids`，对 `attn_utils.init_attn_backend` 与 `DefaultModelState` 零侵入。
  - `MambaHybridModelState`（[mamba_hybrid.py](../vllm/vllm/v1/worker/gpu/model_states/mamba_hybrid.py#L43-L514)）+ `RecoverSSMState`（[recoverssm.py](../vllm/vllm/v1/worker/gpu/model_states/recoverssm.py#L13-L101)）：管理 `num_accepted_tokens_gpu`、prefix-cache 跨块预拷贝 `MambaSpecDecodeGPUContext`（同时绑定持久 `block_tables[gid].gpu` 与 batch 序 `input_block_tables[gid]` 以兼容 PP 滞后 postprocess）、ReplaySSM ring trackers 与 KDA `RecoverSSMState`。核心硬约束：`preprocess_state()` 仅真实 batch 在 `prepare_attn()` 之前运行且全程 GPU 零同步；`add_request()` 用 `cache_config.mamba_block_size` 初始化列索引；`MambaHybridAttnMetadata` 仅向 `Mamba2`/`GDN`/`ShortConv`/`PleShortConv` 注入参数；postprocess 的 Triton kernel 必须忽略 `idx_mapping == -1` 并将接受数下限钳位为 `1`。
  - **外部 `model.get_model_state_cls()` 扩展**：Diffusion LLM（如 `nemotron_dllm.py`、`diffusion_gemma.py`）覆写 `num_new_sampled_tokens_per_step = 0`、`custom_sampler()`、`compute_sample_logits()`；专用模型（`longcat_flash_ngram.py`、`qwen3_5_slot.py`）覆写内部状态与 `capture_inner_cudagraphs()`，无需修改 `model_runner.py` 一行代码。

---

### 2.3 CUDAGraph、Warmup 与微批处理（3 文件）

> 覆盖文件：[cudagraph_utils.py](../vllm/vllm/v1/worker/gpu/cudagraph_utils.py)（1,175 行）、[warmup.py](../vllm/vllm/v1/worker/gpu/warmup.py)（798 行）、[ubatch_utils.py](../vllm/vllm/v1/worker/gpu/ubatch_utils.py)（635 行）。

#### 1. 统一图分发、捕获与显存估算：`cudagraph_utils.py`
- **核心职责与关键抽象**：
  - 不可变形状键 `BatchExecutionDescriptor`（[cudagraph_utils.py](../vllm/vllm/v1/worker/gpu/cudagraph_utils.py#L74-L89)：`cg_mode`、`num_tokens`、`num_reqs`、`uniform_token_count`、`max_query_len`、`num_active_loras`、`num_ubatches`）统一捕获与运行时分发。
  - 通用基类 `CudaGraphManager`（[L145-L630](../vllm/vllm/v1/worker/gpu/cudagraph_utils.py#L145-L630)）同时服务目标模型与各类 Speculator/Encoder：构造期在 `_init_candidates()` 预展开 `varlen_decode`、均匀 decode（`_decode_descs[(q, lora, ubatches)][n]`）、mixed/prefill（`_candidates[(num_tokens, lora)]` 按 `FULL` 优先于 `PIECEWISE`）及 `_lora_dispatch_map`，将运行时 `dispatch()` 压至 **O(1) 查表**。
  - 特化子类 `ModelCudaGraphManager`（[L633-L879](../vllm/vllm/v1/worker/gpu/cudagraph_utils.py#L633-L879)）独占 FULL 图持久化输出缓冲（`hidden_states`、`aux_hidden_states`、`intermediate_tensors`），重放后切片 `[:desc.num_tokens]` 返回。
  - 共享辅助 `prepare_inputs_to_capture()` / `set_dcp_capture_context()`（[L881-L990](../vllm/vllm/v1/worker/gpu/cudagraph_utils.py#L881-L990)）在 DCP FULL 捕获期往 null block 填入虚拟 KV 上下文，防止 host-side 跳过分支被固化进图；`profile_cudagraph_memory()`（[L993-L1175](../vllm/vllm/v1/worker/gpu/cudagraph_utils.py#L993-L1175)）将全局 graph pool 与所有 wrapper 重定向至临时 `throwaway_pool`，仅实测最大 2 个 FULL 图并按 `first + (N - 1) * max(second, 1 MiB)` 外推，在 `finally` 中彻底卸载临时状态，避免破坏正式全局池的 c10 引用计数。
- **状态归属与硬约束**：**独占** `graphs`、候选查表、持久输出缓冲与 `capture_stream`；**借用** `model`、`model_state`、`input_buffers`、`block_tables`、`ubatch_runner`、`pcp_manager`；**不负责**跨 DP 协商（`dp_utils.py`）与 KV 分配。**硬约束**：捕获必须严格按 **先 `PIECEWISE` 后 `FULL`、同模式内 `num_tokens` 降序**（最大化图池复用）；`PIECEWISE` 传 `for_capture=False`、`FULL` 传 `for_capture=True`；`FULL` 捕获与重放前后必须同步/汇合 offloader 流（`sync_prev_onload` / `join_after_forward`）；DBO 微批仅支持 `FULL` 图；`profile_cudagraph_memory` 产出的图严禁重放；捕获后 `lock_workspace()`，Elastic EP 重分配 workspace 前必须先 `release_graphs()`。

#### 2. 调度器拟真预热与可扩展 KV 峰值测量：`warmup.py`
- **核心职责与关键抽象**：`warmup_kernels()`（[warmup.py](../vllm/vllm/v1/worker/gpu/warmup.py#L543-L798)）在 `capture_model()` 之前、外层 `eplb.suppress()` 保护下，手造合法 `SchedulerOutput` 经由 `worker.execute_model()` / `worker.sample_tokens()` 黑盒驱动全链路：依次覆盖 prefill（含 cross-attention 虚拟特征与全 `-1` `GrammarOutput`）、多形态 decode（全 spec、2 请求混合 spec/non-spec、non-spec、单请求）、投机模式下的 non-greedy + greedy 双遍（覆盖原始 dtype logits）、以及 `kv_block_zeroer`/自适应验证/接受率估算器预热。`run_kv_cache_sizing_warmup()`（[L480-L540](../vllm/vllm/v1/worker/gpu/warmup.py#L480-L540)）为 `ExtensibleKVCache` 测量满预算混合步与 MLA 前缀缓存上投影的瞬时峰值显存。
- **状态归属与硬约束**：无持久化状态（纯函数 + `_fixed_draft_counts` / `_measure_sizing_step` 上下文）。**硬约束**：必须走 `worker` 回调且所有 PP rank 执行完全相同步数（防 P2P 死锁）；因 warmup 丢弃输出，`_run_step()` 必须显式 `torch.accelerator.synchronize()`（[L133-L140](../vllm/vllm/v1/worker/gpu/warmup.py#L133-L140)）防 `UvaBufferPool` 主机写覆盖在途 GPU 读；合成块 ID 严格从 `1` 开始保护 null block 0；期间禁用 `kv_connector` 并在 `finally` 中提交 cleanup 释放全部合成请求与重置 `speculator`。

#### 3. 双批重叠（DBO）微批执行器：`ubatch_utils.py`
- **核心职责与关键抽象**：`create_ubatch_slices()`（[ubatch_utils.py](../vllm/vllm/v1/worker/gpu/ubatch_utils.py#L57-L96)）对多 token 均匀 decode 在**请求边界**切分，并将落入 padding 区的尾微批 `request_slice.start` 钳位至 `num_reqs - 1`；`_slice_input_batch()` 全用 GPU 张量算子平移 `query_start_loc` 并仅截断超出 `tok_stop` 的跨界 `seq_lens`；`UBatchRunner`（[L308-L607](../vllm/vllm/v1/worker/gpu/ubatch_utils.py#L308-L607)）预分配每微批独立 `ubatch_query_start_loc` / `ubatch_seq_lens` / `ubatch_dcp_local_seq_lens` 与 `comm_stream`/`capture_stream`/`ready_barrier`/`sm_control`。
- **设计原理**：**两阶段可捕获线程执行（Pre-Park + In-Graph Release）**——`begin_capturable_run()` 在 CUDA Graph 捕获**之外**拉起微批线程、在计算/通信流预热 cuBLAS/hipBLASLt 句柄（ROCm 跑 1×1 `torch.mm`）并通过 `ready_barrier` 停泊线程；返回 `finish()` 在图**之内**触发 `cpu_wait_event.set()` 启动微批接力并 `merge_ubatch_outputs()`，异常时由 `abort_pending_run()` 释放停泊线程。
- **状态归属与硬约束**：**独占**每微批静态缓冲、双流与线程屏障；**不负责**是否启用的 DP 协商（`dp_utils.py`）与层内切换原语（`ubatching.py`）。**硬约束**：微批子 `InputBatch` 仅供前向使用，严禁读取采样/草稿字段（[L119-L121](../vllm/vllm/v1/worker/gpu/ubatch_utils.py#L119-L121)）；仅支持 `FULL` 图或 eager（禁 `PIECEWISE`）；所有 DP rank 必须按相同 `uniform_token_count` 与 padded token 数切分。

---

### 2.4 分布式并行与负载均衡（5 文件）

> 覆盖文件：[dp_utils.py](../vllm/vllm/v1/worker/gpu/dp_utils.py)（369 行）、[pp_utils.py](../vllm/vllm/v1/worker/gpu/pp_utils.py)（349 行）、[cp_utils.py](../vllm/vllm/v1/worker/gpu/cp_utils.py)（85 行）、[pcp_manager.py](../vllm/vllm/v1/worker/gpu/pcp_manager.py)（938 行）、[eplb_utils.py](../vllm/vllm/v1/worker/gpu/eplb_utils.py)（220 行）。

#### 1. 单次 CPU 规约与全局共识：`dp_utils.py`
- **核心职责与关键抽象**：不可变共识值对象 `DPSyncState`（[dp_utils.py](../vllm/vllm/v1/worker/gpu/dp_utils.py#L22-L46)）+ `sync_cudagraph_and_dp_padding()`（[L49-L229](../vllm/vllm/v1/worker/gpu/dp_utils.py#L49-L229)）+ 统一入口 `dispatch_cg_and_sync_dp()`（[L232-L369](../vllm/vllm/v1/worker/gpu/dp_utils.py#L232-L369)）。仅通过 **1 次 `(7, dp_size)` CPU int32 `all_reduce_`** 同步全部 7 项维度：`num_tokens`、`cg_mode`、`uniform_token_count`、`max_query_len`、`allow_ubatching`、`num_reqs`、`allow_skip_drafts`。支持容错模式（先跑 TP CPU barrier 再剔除 `dead_dp_ranks` 列）、全空短接、DBO 阈值/非空第二微批校验及 Speculator 免通信复用（传 `dp_sync_state` 经断言校验后零通信复用）。
- **状态归属与硬约束**：无持久状态；**不负责** dummy batch 填充与 MoE 通信。**硬约束**：`DPSyncState` 每一字段在全 DP rank 必须比特级一致，严禁添加 per-rank 值；任一 rank 为 `NONE`（eager）则全员（含复用共识的 drafter）必须走 eager；`num_active_loras` 不参与跨 rank 同步（前提是同 token 桶大小不变）。

#### 2. 零气泡副流 PP 广播与中继：`pp_utils.py`
- **核心职责与关键抽象**：纯 CPU 确定性判定 `compute_need_sampled_mask()`（[pp_utils.py](../vllm/vllm/v1/worker/gpu/pp_utils.py#L40-L54)）与 `PPHandler`（[L57-L349](../vllm/vllm/v1/worker/gpu/pp_utils.py#L57-L349)）。创建独立 `broadcast_stream` 与兄弟 NCCL 组 `pp_broadcast`，非尾 rank 维护深度为 `pp_world_size`（XPU 非微批时为 1）的 `PendingRecv` FIFO `queue`：第 `T` 步 `sample_tokens()` 发起异步 `receive()`（合并 `(num_sampled, num_rejected)` 为单次 `stack` 广播，可选接收 `draft_tokens`），第 `T + pp_size` 步在 `execute_model()` 顶部消费；通过槽位代际计数器 `req_idx_gen_np`（随 `on_req_idx_freed` 递增）防范 ABA 槽位复用污染，将过期条目在 `idx_mapping` 中标 `-1`。同时承担 EAGLE3 `aux_hidden_states` 跨级拼接与编码器依赖型 `pp_positions` 中继。
- **状态归属与硬约束**：**独占** `broadcast_stream`/`pp_broadcast`/`queue`/`req_idx_gen_np` 与中继配置；**不负责**持久化 `intermediate_tensors` 分配（`model_runner`）及主线 P2P send/recv（`gpu_worker`）。**硬约束**：非尾 rank 绝不采样；`broadcast`/`receive` 的触发掩码、宽度 `_sample_len`、`recv_drafts` 必须全 rank 严格对称；跨流张量必须 `record_stream`；PP 间仅传输未 pad 的 `[:num_tokens]` 实现各 stage CUDA Graph padding 解耦。

#### 3. 轻量 DCP 交错原语：`cp_utils.py`
- **核心职责与关键抽象**：85 行无状态 Triton 原语——`prepare_dcp_local_seq_lens()` / `_dcp_local_seq_lens_kernel`（[cp_utils.py](../vllm/vllm/v1/worker/gpu/cp_utils.py#L8-L63)）在轮询交错切分下零同步计算本 rank 局部 KV 长度并将 `[num_reqs, max_num_reqs)` 补 0；`@triton.jit cp_local_slot()`（[L66-L85](../vllm/vllm/v1/worker/gpu/cp_utils.py#L66-L85)）按 `CP_SIZE`/`CP_INTERLEAVE` 编译期特化计算局部槽位（非本地返回 `PAD_ID`，`CP_SIZE == 1` 编译期折叠），供主 runner、CG 捕获、微批及 DFlash speculator 零开销复用。

#### 4. 前向影子批隔离器：`pcp_manager.py`
- **核心职责与关键抽象**：`PCPManager`（[pcp_manager.py](../vllm/vllm/v1/worker/gpu/pcp_manager.py#L53-L905)）及工厂 `maybe_build_pcp_manager(..., cls=PCPManager)`（[L907-L938](../vllm/vllm/v1/worker/gpu/pcp_manager.py#L907-L938)，通过 `GPUModelRunner.pcp_manager_cls` 预留高层替换点）。启动期由 `validate_config()`（[L157-L222](../vllm/vllm/v1/worker/gpu/pcp_manager.py#L157-L222)）严格门禁（仅限 MLA、禁 LoRA/encoder-decoder、FULL 图须 `separate_routine()` 等）。运行时执行 DualChunkSwap 首尾配对切分 `(r, 2P-1-r)` 与规范排序（decodes 在前、prefills 在后），在私有 **2x 请求容量** `_input_buffers` 与 `_local_block_tables` 上构造 `_local_batch`，经 `_gathered_kv_write_mask` 强制**复制型行仅由 rank 0 写 KV**（其余置 `PAD_SLOT_ID`）。前向后由 `restore_for_sampling()` 对 `hidden_states`/`aux_hidden_states` 执行 `all_gather` 并还原为未改动的 `_global_batch`；支持 `sync_drafts()` 广播 rank 0 草稿消除浮点分歧。
- **设计原理与硬约束**：“前向分片、两头全局”——使 `RequestState`、采样、Grammar、PromptLogprobs 与 PP 广播对 PCP 完全透明。**硬约束**：严禁在 `_local_batch` 上采样或发起 PP 广播（非尾 PP rank 在 `sample_tokens` 也必须先切回 `pcp_manager.global_batch`，[model_runner.py](../vllm/vllm/v1/worker/gpu/model_runner.py#L2302-L2303)）；`partition_batch` 必须聚集 GPU 已物化 `positions` 而非 CPU cursor；FULL 图严禁含 prefill。

#### 5. 专家负载均衡与弹性 EP 保护：`eplb_utils.py`
- **核心职责与关键抽象**：`EPLBController`（[eplb_utils.py](../vllm/vllm/v1/worker/gpu/eplb_utils.py#L89-L220)）封装 `EplbState` 注册、异步循环、未 pad 真实 token 数前向准备（`prepare_forward`）与步进；`suppress()`（[L97-L113](../vllm/vllm/v1/worker/gpu/eplb_utils.py#L97-L113)）**双层抑制**——同步置位 Python 标志并清零 GPU `should_record_tensor`（因 MoE 路由 kernel 在前向期间直接累计 GPU 负载）；`@step_eplb_after`（[L47-L65](../vllm/vllm/v1/worker/gpu/eplb_utils.py#L47-L65)）装饰 `_dummy_run`/`sample_tokens`/`pool` 保证成功返回后一致步进；模块级上下文 `preserve_serving_state(model_runner)`（[L68-L86](../vllm/vllm/v1/worker/gpu/eplb_utils.py#L68-L86)）为 Elastic EP 扩容预热隔离在线请求并将 KV 写入重定向至 null block 0。
- **硬约束**：`setup_from_mapping` 只能原地更新现有 `EplbState`，严禁新建实例防通信组死锁；草稿模型 EPLB 与 Elastic EP 互斥；`shutdown()` 须先于设备同步停止异步线程。

---

### 2.5 外部连接器、LoRA、结构化输出与观测指标（6 文件）

> 覆盖文件：[kv_connector.py](../vllm/vllm/v1/worker/gpu/kv_connector.py)（378 行）、[ec_connector.py](../vllm/vllm/v1/worker/gpu/ec_connector.py)（111 行）、[lora_utils.py](../vllm/vllm/v1/worker/gpu/lora_utils.py)（124 行）、[structured_outputs.py](../vllm/vllm/v1/worker/gpu/structured_outputs.py)（130 行）、[metrics/logits.py](../vllm/vllm/v1/worker/gpu/metrics/logits.py)（42 行）、[metrics/__init__.py](../vllm/vllm/v1/worker/gpu/metrics/__init__.py)（0 行）。

#### 1. 异步调度感知的 KV 连接器门面：`kv_connector.py`
- **核心职责与关键抽象**：空对象单态 `KVConnector` / `NO_OP_KV_CONNECTOR`（[kv_connector.py#L58-L104](../vllm/vllm/v1/worker/gpu/kv_connector.py#L58-L104)、[L368-L378](../vllm/vllm/v1/worker/gpu/kv_connector.py#L368-L378)）+ 活跃适配器 `ActiveKVConnector`（[L107-L366](../vllm/vllm/v1/worker/gpu/kv_connector.py#L107-L366)）。
- **设计原理**：
  - **同步/异步加载分流**：`pre_forward()` 仅当 `scheduler_output.has_sync_kv_loads=True` 时暂停后台轮询并立即在前向前执行 `_start_load_kv()`；异步 KV 加载则延迟至 `post_forward()` 发射（[L173-L180, L226-L227](../vllm/vllm/v1/worker/gpu/kv_connector.py#L173-L180)），避免阻塞主前向。
  - **SpecDecode 重叠终结**：`post_forward(finished_req_ids, defer_finalize=has_speculator)` 先收集结果与 M-RoPE position deltas，将 `wait_for_save()` 与 `clear_connector_metadata()` 推迟到 `speculator.propose()` 之后的 `finalize_step()`（[L220-L259](../vllm/vllm/v1/worker/gpu/kv_connector.py#L220-L259)），让 KV 保存等待与草稿生成重叠。
  - **线程安全步间轮询与 Taker 因果保序**：以 0.4ms 间隔、1.0s 活跃窗口提供 `next_poll_time()`/`poll()`（异常缓存至 `_poll_error` 下步抛出）；`transfer_results_taker()` 为每个 `AsyncOutput` 分配递增序号 `taker`，GPU 完成时仅按 `<= taker` 合并归属结果；若存在同步加载失败，锚定 `first_taker` 严防后续轮询结果超车覆盖失败报告（[L276-L361](../vllm/vllm/v1/worker/gpu/kv_connector.py#L276-L361)）。
- **边界与硬约束**：**100% 连接器无关（Connector-Agnostic）**，严禁引入 NIXL/Mooncake/HiSparse/LMCache 类型特化；`set_disabled(True)` 必须同步清空全局 `kv_transfer_state._KV_CONNECTOR_AGENT` 且禁用时不发 `taker`；0-token 步须走 `no_forward()` 防传输饥饿；后台轮询仅限 `pp_size == 1` 且非 pooling 模型。

#### 2. RAII 集合差集 EC 连接器：`ec_connector.py`
- **核心职责与关键抽象**：空对象 `ECConnector` / `NO_OP_EC_CONNECTOR` 与 `ActiveECConnector`（[ec_connector.py](../vllm/vllm/v1/worker/gpu/ec_connector.py#L23-L111)）。`maybe_get_output(scheduler_output)` 上下文管理器包裹 `model_state.prepare_inputs_embeds()`（[model_runner.py](../vllm/vllm/v1/worker/gpu/model_runner.py#L2117-L2122)）：进入前加载远端缓存并拍下 `cached_hashes = set(self.encoder_cache)`，正常退出后对差集 `keys() - cached_hashes` 自动调用 `save_caches()`，`finally` 无条件收集 `ECConnectorOutput` 并调用 `clear_connector_metadata()`。
- **边界与硬约束**：仅在 `is_first_pp_rank` 且非 encoder-decoder 激活，但产出的 `ec_connector_output` 在非尾 PP rank 也必须经 `ExecuteModelState` 透传回 Scheduler；无需侵入 `ModelState` 或编码器回调。

#### 3. CPU 侧 LoRA 状态与图档位：`lora_utils.py`
- **核心职责与关键抽象**：`LoraState`（[lora_utils.py](../vllm/vllm/v1/worker/gpu/lora_utils.py#L84-L124)，维护 CPU `lora_ids[max_num_reqs]` 与 `lora_requests`）及 3 个图分发辅助函数：`get_lora_capture_cases()`、`get_num_active_loras_for_dispatch()`、`create_lora_capture_hook()`（[L20-L81](../vllm/vllm/v1/worker/gpu/lora_utils.py#L20-L81)）。
- **边界与硬约束**：权重加载与 Punica 激活仍归 `LoRAModelRunnerMixin`，多模态编码器 LoRA 归 `mm/lora.py`；**混批（含 LoRA + 无 LoRA）分发计数必须 `+1`**（将 base 请求视作额外槽位，[L46-L55](../vllm/vllm/v1/worker/gpu/lora_utils.py#L46-L55)）；`make_lora_inputs()` 中 `prompt_lora_mapping` 必须按 `num_logits`（`np.diff(cu_num_logits_np)`）重复以对齐投机解码多行 `lm_head` 输出；capture hook 的虚拟请求长度分布必须与 `InputBatch.make_dummy` 一致；当前与 PCP 互斥。

#### 4. 双流异步语法掩码器：`structured_outputs.py`
- **核心职责与关键抽象**：`StructuredOutputsWorker`（[structured_outputs.py](../vllm/vllm/v1/worker/gpu/structured_outputs.py#L12-L87)）仅在 `is_last_pp_rank and not is_pooling_model` 实例化，预分配静态 GPU 缓冲 `logits_indices`、`grammar_bitmask` 及专用 `copy_stream`。`apply_grammar_bitmask()` 在 `copy_stream` 上异步 H2D 拷贝位图的同时于 CPU 构建固定 stride（`mask_stride = decode_query_len`）的 `(req_idx, position)` 映射表并拷入 GPU，核前 `current_stream.wait_stream(copy_stream)`、核后 `copy_stream.wait_stream(current_stream)` 形成对称流护栏。
- **设计原理（GPU 真相源）**：`_apply_grammar_bitmask_kernel`（[L91-L130](../vllm/vllm/v1/worker/gpu/structured_outputs.py#L91-L130)）在 GPU 上直接读取 `input_batch.cu_num_logits` 判断 `position_is_active = position_idx < num_req_logits`，使自适应验证动态裁减草稿数量时无需任何 CPU 同步即可安全跳过多余位图行。
- **边界与硬约束**：位于 `Sampler`/`RejectionSampler` 之前原地改写 `logits`；调用前必须守卫 `logits.shape[0] > 0`（兼容 diffusion prefill）；不感知文法 FSM 编译（归 Scheduler）。

#### 5. 零分配 NaN 观测指标：`metrics/logits.py`（+ `metrics/__init__.py`）
- **核心职责与边界**：单 pass Triton kernel `_num_nans_kernel` + `get_num_nans(logits)`（[metrics/logits.py](../vllm/vllm/v1/worker/gpu/metrics/logits.py#L9-L42)），以 `BLOCK_SIZE = 8192` 按行规约返回 `int32[num_reqs]` GPU 张量，避免 `torch.isnan(logits).sum(-1)` 分配 `[B, V]` 巨型布尔中间张量，严格只读且零同步；由 `Sampler` 与 `RejectionSampler` 按 `compute_nans` 调用并随 `AsyncOutput` 异步回传。

---

### 2.6 GPU 原生采样全栈（`sample/` 19 文件：18 非空 + 顶层 `__init__.py`）

> 覆盖文件：[sample/__init__.py](../vllm/vllm/v1/worker/gpu/sample/__init__.py)（0 行）、[sampler.py](../vllm/vllm/v1/worker/gpu/sample/sampler.py)、[states.py](../vllm/vllm/v1/worker/gpu/sample/states.py)、[gumbel.py](../vllm/vllm/v1/worker/gpu/sample/gumbel.py)、[greedy_argmax.py](../vllm/vllm/v1/worker/gpu/sample/greedy_argmax.py)、[logit_bias.py](../vllm/vllm/v1/worker/gpu/sample/logit_bias.py)、[penalties.py](../vllm/vllm/v1/worker/gpu/sample/penalties.py)、[bad_words.py](../vllm/vllm/v1/worker/gpu/sample/bad_words.py)、[thinking_budget.py](../vllm/vllm/v1/worker/gpu/sample/thinking_budget.py)、[min_p.py](../vllm/vllm/v1/worker/gpu/sample/min_p.py)、[trace_replay.py](../vllm/vllm/v1/worker/gpu/sample/trace_replay.py)、[logprob.py](../vllm/vllm/v1/worker/gpu/sample/logprob.py)、[prompt_logprob.py](../vllm/vllm/v1/worker/gpu/sample/prompt_logprob.py)、[output.py](../vllm/vllm/v1/worker/gpu/sample/output.py)、[batch_shard.py](../vllm/vllm/v1/worker/gpu/sample/batch_shard.py)、[watermark.py](../vllm/vllm/v1/worker/gpu/sample/watermark.py)、[logits_processor/__init__.py](../vllm/vllm/v1/worker/gpu/sample/logits_processor/__init__.py)、[logits_processor/interface.py](../vllm/vllm/v1/worker/gpu/sample/logits_processor/interface.py)、[logits_processor/loader.py](../vllm/vllm/v1/worker/gpu/sample/logits_processor/loader.py)（共 19 文件、5,800 LOC）。

所有采样组件仅在 **`is_last_pp_rank and not is_pooling_model`** 上实例化（[model_runner.py](../vllm/vllm/v1/worker/gpu/model_runner.py#L510-L581)），构成“持久槽位状态 + Host 零同步剪枝 + 不可交换 Triton 变换管道 + Murmur3 Gumbel-Max + 可选 TP 批分片”全栈：

1. **核心编排与持久超参（[sampler.py](../vllm/vllm/v1/worker/gpu/sample/sampler.py#L131-L273)、[states.py](../vllm/vllm/v1/worker/gpu/sample/states.py#L17-L121)）**：
   - `SamplingStates` 按 `max_num_reqs` 预分配 `UvaBackedTensor`（`temperature`、`top_k`、`top_p`、`min_p`、`seeds`），`Sampler.add_request()` 汇总 Host 跳过位 `needs_logits_processing` / `may_mask_logits`（全批无需加工时零拷贝直接返回原始 logits；需修改时拷贝至新 FP32 Tensor 保留原始 `logits` 供 `raw_logprobs` 使用）。
   - **严格不可交换的 8 步管道（`Sampler.apply_sampling_params`，与 `RejectionSampler` 共享）**：（外置前置 `masked_token_ids` + `StructuredOutputsWorker.apply_grammar_bitmask`）→ ① `LogitBiasState` → ② `PenaltiesState` → ③ `BadWordsState` → ④ `*custom_logits_processors` → ⑤ `ThinkingBudgetState` → ⑥ `apply_temperature` → ⑦ `apply_min_p` → ⑧ `apply_top_k_top_p`。
   - 融合采样器（`flashinfer_sample` / `xpu_sample`）仅在同时满足 5 项准入条件时启用：硬件支持且无 `return_sampling_mask`、存在 `top_k`/`top_p`、非 `PROCESSED_LOGPROBS_MODES`、无 greedy 请求、无显式用户 `seed`。
2. **Gumbel-Max 与无状态确定性 RNG（[gumbel.py](../vllm/vllm/v1/worker/gpu/sample/gumbel.py#L80-L489)、[greedy_argmax.py](../vllm/vllm/v1/worker/gpu/sample/greedy_argmax.py#L9-L64)）**：
   - 彻底取代 `softmax -> cumsum -> multinomial`：沿词表维 `(num_tokens, ceil(V/1024))` 两阶段并行归约（无需全局归一化/前缀和，且严格对齐 `torch.argmax` 首个 NaN 优先语义）；`temp == 0` 同核合一退化为纯 argmax。
   - 自定义 32-bit `murmur3_hash32(seed, pos, token_id)` 消除有状态 RNG 跨批重排偏移；高低 16 位拆分转 FP32 保尾端 32-bit 精度 + 8 阶多项式 `_log1p_neg_stable` 脱离后端 `libdevice.log1p`；用 `_DRAFT_NOISE_SALT = 1 << 30` 与 `spec_step_seed` 将草稿噪声与验证残差噪声严格去耦合；单遍采样同时可将**温度缩放前**的 logits 写入 `logits_cache`（并支持 DSpark `HAS_BIAS` 融合偏置）。`greedy_argmax.py` 将 `NaN` 映射为 `-inf`，避免 Triton `tl.argmax` 越界索引。
3. **内置处理器、思考预算与轨迹回放**：
   - `LogitBiasState`（[logit_bias.py](../vllm/vllm/v1/worker/gpu/sample/logit_bias.py#L20-L288)）：单核融合 `allowed_token_ids`、`logit_bias`（因加法与乘法不可交换必先于 Penalties）、`min_tokens` 停用词屏蔽；当与 `structured_outputs` 组合导致整行全 `-inf` 时，按 `restore_when_all_masked=1` 恢复有限停用词防死锁。
   - `PenaltiesState`（[penalties.py](../vllm/vllm/v1/worker/gpu/sample/penalties.py#L40-L295)）：位压缩 `prompt_bin_mask` + `output_bin_counts`（`post_update` 步尾增量更新）；`_penalties_kernel` 利用 `expanded_local_pos` 在寄存器内临时累加同一步前序草稿 token，无须改写持久表即可精确惩罚验证批次。
   - `BadWordsState`（[bad_words.py](../vllm/vllm/v1/worker/gpu/sample/bad_words.py#L101-L166)）：扁平 CSR 缓冲，核内跨越已提交 `all_token_ids` 与当前投机草稿 `input_ids` 边界做前缀匹配。
   - `ThinkingBudgetState`（[thinking_budget.py](../vllm/vllm/v1/worker/gpu/sample/thinking_budget.py#L156-L366)）：禁用态零分配；两核增量标记缓存 + 独立置于所有自定义 `LogitsProcessor` 之后、温度缩放之前，超预算时将下一个 `reasoning_end_token_ids` 置 `1.0e9` 确保持最高优先级且避免 `O(V)` 覆写。
   - `min_p.py`（[min_p.py](../vllm/vllm/v1/worker/gpu/sample/min_p.py#L9-L60)）：两遍扫描单核 `_min_p_kernel`；`TraceReplayState`（[trace_replay.py](../vllm/vllm/v1/worker/gpu/sample/trace_replay.py#L136-L213)）：UVA 存轨迹、纯 GPU `total_len - prompt_len` 算步号，在 `compute_topk_scores` 前覆写结果并支持投机验证前缀比对。
4. **Import-Light 可插拔 `logits_processor/` 契约（[__init__.py](../vllm/vllm/v1/worker/gpu/sample/logits_processor/__init__.py#L3-L8)、[interface.py](../vllm/vllm/v1/worker/gpu/sample/logits_processor/interface.py#L27-L133)、[loader.py](../vllm/vllm/v1/worker/gpu/sample/logits_processor/loader.py#L38-L210)）**：
   - 顶层严禁导入 `torch`/`triton`/worker 状态（供前端进程做 `SamplingParams` 校验）；通过冻结只读窄视图 `LogitsProcRequestState`（仅 4 张基础张量，不暴露内部 `RequestState`）与 `LogitsContext` 交互；`loader.py` 在 `guard_cuda_initialization()` 下加载 `vllm.logits_processors` entry points，明确拒绝 V1 插件与 Pooling 模型。
5. **无全词表物化 Logprobs、输出载体、TP 批分片与水印核**：
   - `logprob.py`（[logprob.py](../vllm/vllm/v1/worker/gpu/sample/logprob.py#L17-L320)）逐行算 FP32 `max`/`logsumexp` 仅写出目标 top-k 或自定义 `LogprobTokenIdsState` 列，永不物化 `[B, V]`；`PromptLogprobsWorker`（[prompt_logprob.py](../vllm/vllm/v1/worker/gpu/sample/prompt_logprob.py#L20-L340)）在 `sample_tokens()` 主采样之后独立按需运行，采用 `CHUNK_SIZE=1024` + `TOPK_MAX_ELEMENTS=64M` 双重分块，并跳过抢占恢复请求（`prompt_len < prefill_len`）。
   - `output.py`（[output.py](../vllm/vllm/v1/worker/gpu/sample/output.py#L17-L239)）承载 `SamplerOutput` 与零同步 Triton 打包的 `SamplingMaskTensors`（支撑宽度超 `2048` 时自动回退小端全词表位图）。
   - `BatchSharder`（[batch_shard.py](../vllm/vllm/v1/worker/gpu/sample/batch_shard.py#L58-L777)）借助全 TP 一致的 `req_idx` 分配（或 `DraftLogitsCache` 归属），用 `compute_logits_local()` + `pynccl` `all_to_all_vocab_shards` 消除 TP 全词表 `AllGather`，本地独立完成 grammar mask 与采样后再打包 `AllGather` 收敛。
   - `watermark.py`（[watermark.py](../vllm/vllm/v1/worker/gpu/sample/watermark.py#L56-L1120)）提供纯无状态 GPU 重复上下文检测与 10 轮 Philox4x32-10 密钥化 Gumbel-Max 核，供 `GPUWatermarkSampler`、草稿水印与 `RejectionSampler` 共同复用。

---

### 2.7 插件化投机解码架构（`spec_decode/` 64 文件：5 大范式 16 实现目录）

> 覆盖文件：顶层 12 文件（[spec_decode/__init__.py](../vllm/vllm/v1/worker/gpu/spec_decode/__init__.py)、[speculator_config.py](../vllm/vllm/v1/worker/gpu/spec_decode/speculator_config.py)、[speculator.py](../vllm/vllm/v1/worker/gpu/spec_decode/speculator.py)、[rejection_sampler.py](../vllm/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py)、[rejection_sampler_utils.py](../vllm/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py)、[fly.py](../vllm/vllm/v1/worker/gpu/spec_decode/fly.py)、[draft_logits.py](../vllm/vllm/v1/worker/gpu/spec_decode/draft_logits.py)、[utils.py](../vllm/vllm/v1/worker/gpu/spec_decode/utils.py)、[adaptive_verification.py](../vllm/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py)、[acceptance_estimator.py](../vllm/vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py)、[extract_hidden_states.py](../vllm/vllm/v1/worker/gpu/spec_decode/extract_hidden_states.py)、[extract_hidden_states_config.py](../vllm/vllm/v1/worker/gpu/spec_decode/extract_hidden_states_config.py)）+ 16 个算法子目录的 52 个文件（36 个 `config.py`/`speculator.py`/`utils.py`/`cudagraph*.py`/`kernels.py` + 16 个子目录占位 `__init__.py`，合计 64 文件、13,470 LOC）。

#### 1. 声明式配置注册与双层执行基类
- **Import-Light `SpeculatorConfig`（[speculator_config.py](../vllm/vllm/v1/worker/gpu/spec_decode/speculator_config.py#L3-L529)、[spec_decode/__init__.py](../vllm/vllm/v1/worker/gpu/spec_decode/__init__.py#L18-L49)）**：各子目录 `config.py` 严禁导入执行期 speculator 类，仅用全限定类名 `speculator_class` 声明；通过声明式能力属性（`uses_target_hidden_states`、`uses_aux_hidden_states`、`uses_separate_workspace_lane`、`prefer_dense_token_history`、`parallel_drafting`、`projects_context_kv`、`proposes_draft_tokens`、`supports_pcp`、`supports_watermarking`、`max_num_draft_seqs()` 等）彻底消灭外部代码按 `method` 字符串做 `if/elif` 分支。支持四级解析：`register_speculative_method()` 第三方扩展（禁止覆盖内置）→ 11 个内置方法与目标模型族映射 → checkpoint 自动检测序列 `("eagle", "eagle3", "dflash", "dspark", "mtp")` → `specialize()` 二次特化（如多模块 MTP）。
- **`BaseSpeculator` vs `DraftModelSpeculator`（[speculator.py](../vllm/vllm/v1/worker/gpu/spec_decode/speculator.py#L74-L810)）**：
  - `BaseSpeculator` 定义最小多态契约（`propose()`、`init_cudagraph_manager()`、`capture()` 及默认 no-op 生命周期钩子）。
  - `DraftModelSpeculator` 提供模型类草稿公共基座：独占草稿 `InputBuffers` / `draft_tokens` / `max_model_len_gpu`（设备端标量兼容 auto-fit 后已捕获图）；`load_model()` 以加载前后 `AttentionLayerBase` 集合差自动标记 `is_draft_layer = True` 并初始化 `DraftLogitsCache` 与 `OnlineAcceptanceEstimator`；`set_attn()` 校验后端 `supports_draft_decode_metadata_update`；`sample_draft()` 统一编排本地 argmax 归约 / 水印 / Gumbel-Max + 缓存写入 / NaN 安全贪婪；`prepare_propose()` 严格按序执行 `observe_verification()` → `prepare_watermarking()` → `draft_logits.assign()`。
- **`model_runner.py` 的算法无关边界（精确 7 功能点 / 8 处类型检查）**：[model_runner.py](../vllm/vllm/v1/worker/gpu/model_runner.py) 全文零具体算法名称分支，绝大多数调用直接面向 `BaseSpeculator`，仅在 **7 个功能点（共 8 处 `isinstance(..., DraftModelSpeculator)` 检查）** 感知模型类草稿：① 模型加载（[L442](../vllm/vllm/v1/worker/gpu/model_runner.py#L442)）；② `BatchSharder` 获取 `draft_logits`（[L482](../vllm/vllm/v1/worker/gpu/model_runner.py#L482)）；③ `get_draft_model()` 对外暴露草稿模块（[L627](../vllm/vllm/v1/worker/gpu/model_runner.py#L627)）；④ `get_kv_cache_layer_configs()` 覆盖草稿层 `dcp_sharded`（[L680](../vllm/vllm/v1/worker/gpu/model_runner.py#L680)）；⑤ `initialize_kv_cache()` 划分草稿 KV 层集合与 `no_attn_metadata`（[L733](../vllm/vllm/v1/worker/gpu/model_runner.py#L733) 与 [L742](../vllm/vllm/v1/worker/gpu/model_runner.py#L742) 共 2 处）；⑥ 绑定草稿注意力（[L842](../vllm/vllm/v1/worker/gpu/model_runner.py#L842)）；⑦ `sample_tokens()` 触发 `prepare_propose()`（[L2429](../vllm/vllm/v1/worker/gpu/model_runner.py#L2429)）。

#### 2. 五大投机范式与 16 子目录全景

| 范式家族 | 子目录与核心实现 | 关键机制与架构特征 |
| :--- | :--- | :--- |
| **A. 无模型纯 GPU 检索** | [ngram/](../vllm/vllm/v1/worker/gpu/spec_decode/ngram/speculator.py)、[suffix/](../vllm/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py)（含各自 `config.py`） | 直接继承 `BaseSpeculator`，注入 `req_states` 并声明 `prefer_dense_token_history=True` 使 `all_token_ids` 驻留 HBM；无权重/KV/CG。`ngram` 用两阶段 Triton 核单次 max 选最长最右匹配；`suffix` 维护 GPU 环形语料库与 2/4-token 哈希表，在 `on_requests_finished` 按 `sorted` 确定性入库（免 TP 通信），自带分桶 Laplace 接受率统计。 |
| **B. 单模型自回归（AR）** | [autoregressive/](../vllm/vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py)（+ `cudagraph_utils.py`）、[standalone_ar/](../vllm/vllm/v1/worker/gpu/spec_decode/standalone_ar/speculator.py)、[target_dependent_ar/](../vllm/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py)、[eagle/](../vllm/vllm/v1/worker/gpu/spec_decode/eagle/speculator.py)（+ `utils.py`, `eagle3_utils.py`）、[mtp/](../vllm/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py)、[gemma4/](../vllm/vllm/v1/worker/gpu/spec_decode/gemma4/speculator.py) | 公共兄弟基类 `AutoRegressiveSpeculator` 托管 prefill/decode 图及 `_fused_multi_step_decode` 融合多步 FULL CG。`StandaloneAR`（`draft_model`）独立词表、step 0 扩展 +1 correction 槽位；`TargetDependentAR` step 0 保形复用目标 `attn_metadata` 与 `slot_mappings` 零同步；`Eagle`/`Eagle3` 共享目标 embed/lm_head 与跨 PP 辅助层中继；`MTP` 支持 PCP 与稀疏 top-k 索引步间复用；`Gemma4` Q-only 零额外 KV 显存共享并克隆目标 KV 缩放因子。 |
| **C. 多模块链式 MTP** | [multi_module_mtp/](../vllm/vllm/v1/worker/gpu/spec_decode/multi_module_mtp/speculator.py)（+ `config.py`） | 由 `MTPSpeculatorConfig.specialize()` 自动切入；单次 `propose()` 串联 K 个独立 MTP 模块，维护跨步右对齐重填窗口 `cached_draft_*` 修复被拒 KV 槽，并用 `pad_trailing_draft_slots` 防尾部脏写。 |
| **D. 并行 / 块扩散与半自回归** | [dflash/](../vllm/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py)（+ `cudagraph.py`, `utils.py`）、[dflash2/](../vllm/vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py)、[dspine/](../vllm/vllm/v1/worker/gpu/spec_decode/dspine/speculator.py)、[lilicorr/](../vllm/vllm/v1/worker/gpu/spec_decode/lilicorr/speculator.py)、[dspark/](../vllm/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py)（+ `utils.py`）、[xpress/](../vllm/vllm/v1/worker/gpu/spec_decode/xpress/speculator.py)（+ `kernels.py`）、[dfly/](../vllm/vllm/v1/worker/gpu/spec_decode/dfly/config.py) | `parallel_drafting=True` & `projects_context_kv=True`，将 context KV 预投影 + 非因果块前向 + 采样整体捕获进 `DFlashCudaGraphManager` FULL 图（`prefill_context_kv_only` 可 `free_unused_weights`）。`DFlash2`/`DSpine`/`LiLiCorr` 叠加 `CandidateSampler` / 转移打分 / 上下文锚点；`DSpark` 启用独立 workspace lane 与顺序 Markov 头（支持 TP 分片顺序采样与 PCP）；`XPress` 在 FULL 图内跑 K 轮融合 Jacobi 迭代；`DFly` 提供目标模型族（`hy_v4*`）挂载的抽象基配置。 |
| **E. 隐藏态提取伪投机器** | [extract_hidden_states.py](../vllm/vllm/v1/worker/gpu/spec_decode/extract_hidden_states.py)、[extract_hidden_states_config.py](../vllm/vllm/v1/worker/gpu/spec_decode/extract_hidden_states_config.py) | `proposes_draft_tokens=False`、`uses_aux_hidden_states=True`，借投机框架采集目标多层隐藏态写入 KV 缓存供离线训练草稿模型。 |

#### 3. 拒绝验证、草稿缓存与自适应验证子层
- **`RejectionSampler` 四阶段 Triton 核（[rejection_sampler.py](../vllm/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L82-L483)、[rejection_sampler_utils.py](../vllm/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L217-L1468)、[fly.py](../vllm/vllm/v1/worker/gpu/spec_decode/fly.py#L14-L49)）**：组合持有（而非继承）`Sampler` 复用 `apply_sampling_params()`；先以 `gather_draft_sampled` 屏蔽未完结 prefill 占位草稿为 `-1`，按 `MAX_CHUNK_BYTES = 1 GiB` 请求边界分块防 OOM（自适应验证强制单块）；依次跑本地统计 → 可选 Block Verification（Sun et al. 2024）累积联合对数比与残差质量 → 单 warp 顺序裁决（支持 Greedy / Standard Leviathan / Block / Synthetic + 熵门控延迟验证 FLy）→ 对数空间残差重采样（支持 `SKIP_MASKED_BLOCKS` 与 Philox 水印）与单 warp 写回。
- **`DraftLogitsCache`（[draft_logits.py](../vllm/vllm/v1/worker/gpu/spec_decode/draft_logits.py#L57-L201)）与 `DraftTokensHandler`（[spec_decode/utils.py](../vllm/vllm/v1/worker/gpu/spec_decode/utils.py#L52-L128)）**：前者存 pre-temperature 草稿分布并支持与 `BatchSharder` 对齐的 TP 分片缓存；后者在无结构化输出时零拷贝返回 `[-1] * width`，仅当 `has_structured_output_reqs=True` 时在独立 `copy_stream` 异步 D2H 并于 `take_draft_token_ids()` 延迟同步。
- **无损自适应验证（[acceptance_estimator.py](../vllm/vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py#L20-L547)、[adaptive_verification.py](../vllm/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L37-L659)）**：`OnlineAcceptanceEstimator` 选取仅依赖草稿分布（与具体采样结果无关，保拒绝采样**严格无损**）的 `logit(max q)` 特征，全 GPU 箭头矩阵 Newton-IRLS 每 100 步离线免通信自收敛；`AdaptiveVerificationManager` 在捕获期标定实测成本曲线，步间借多槽异步置信度环选择全局最优 `draft_budget`，并在 `prepare_inputs()` 中于 GPU 侧将非负生存概率按 IEEE-754 位模式 bitcast 为 int32 保序二分分配每请求草稿配额、原地重算 `cu_num_logits` 与 `query_start_loc`。

#### 4. 目标模型 vs 草稿模型资源共享与隔离边界

| 资源维度 | 共享 / 隔离策略 | 精确实现边界 |
| :--- | :--- | :--- |
| **KV Cache & BlockTables** | **物理池共享、逻辑层与元数据隔离**（Gemma4 物理别名特例） | `self.attn_groups + speculator.attn_groups` 统一纳入 `KVCacheConfig` 与 `BlockTables`，但草稿层标 `is_draft_layer=True` 且可独立覆盖后端/dtype/`dcp_sharded=False`。 |
| **CUDA Graph** | **管理器隔离、底层 Graph Pool 共享** | 目标用 `ModelCudaGraphManager`，草稿用各自管理器，紧随目标图在 `draft_context()` 下捕获。 |
| **Workspace Lane & PP** | **按需独立 Lane；严格收敛至末 PP Rank** | `draft_context()` 同时切入 `use_workspace_lane(self._draft_workspace_lane)`（如 DSpark）与 `single_pp_stage()`；草稿仅在 `is_last_pp_rank` 实例化。 |
| **Hidden States & 输入缓冲** | **只读消费目标输出；草稿独占缓冲** | 草稿独占 `InputBuffers`/`hidden_states`/`draft_tokens`；仅 `TargetDependentAR` step 0 复用目标 `attn_metadata` 与 `slot_mappings`。 |
| **步内异步时序** | **先发 D2H、再提状态、后跑草稿、末清 KV** | 铁律顺序：`sample` → `AsyncOutput`（启动 D2H）→ 可选 `gather_mm(draft_lookahead=1)` → `postprocess_sampled` → `prepare_propose` + `propose` → `kv_connector.finalize_step`。 |

---

### 2.8 多模态编码与池化子系统（`mm/` 5 文件 + `mm_encoder_model_runner.py` + `pool/` 2 文件）

> 覆盖文件：[mm/__init__.py](../vllm/vllm/v1/worker/gpu/mm/__init__.py)（0 行）、[mm/encoder_cache.py](../vllm/vllm/v1/worker/gpu/mm/encoder_cache.py)、[mm/encoder_runner.py](../vllm/vllm/v1/worker/gpu/mm/encoder_runner.py)、[mm/lora.py](../vllm/vllm/v1/worker/gpu/mm/lora.py)、[mm/rope.py](../vllm/vllm/v1/worker/gpu/mm/rope.py)（5 文件、728 LOC）；[mm_encoder_model_runner.py](../vllm/vllm/v1/worker/mm_encoder_model_runner.py)（175 行）；[pool/__init__.py](../vllm/vllm/v1/worker/gpu/pool/__init__.py)（0 行）、[pool/pooling_runner.py](../vllm/vllm/v1/worker/gpu/pool/pooling_runner.py)（210 行）。

#### 1. Multimodal 子系统（`mm/`）与 `MMEncoderModelRunner`
- **`EncoderCache`（[mm/encoder_cache.py](../vllm/vllm/v1/worker/gpu/mm/encoder_cache.py#L10-L50)）**：纯容器（`mm_features` 与 `encoder_outputs` 两张字典），仅在 `supports_mm_inputs and is_first_pp_rank` 创建；`add_request()` 浅拷贝列表防 uniprocess 共享篡改，`update_encoder_inputs()` 用 `dataclasses.replace` 保留原始负载；`reload_weights()` 与 `profile_run()` 后必须清空 `encoder_outputs` 防陈旧嵌入；`encoder_outputs` 字典引用共享给 `ECConnector`。
- **`EncoderRunner`（[mm/encoder_runner.py](../vllm/vllm/v1/worker/gpu/mm/encoder_runner.py#L56-L349)）**：归 `ModelState` 持有（可挂载 `EncoderCudaGraphManager`）。透传 `modality == "prompt_embeds"` 直接异步 H2D 写进 `encoder_outputs`；按模态稳定排序分批编码并 `np.argsort` 还原顺序；`profile_encoder_cache()` 预留编码器常驻显存；`gather_mm_embeddings()` 二分窗口切片，纯 decode 批零开销短路，且支持 `draft_lookahead` 前瞻容错（触及未编码特征时回退文本嵌入而非抛缺失异常）；`get_inputs_embeds()` 拷贝至定址 `self.inputs_embeds` 缓冲保障主模型 FULL CG 指针不变。
- **多模态 LoRA 路由（[mm/lora.py](../vllm/vllm/v1/worker/gpu/mm/lora.py#L14-L113)）**：分别为 `TOWER` 与 `CONNECTOR` 激活 LoRA；**绝对对称不变量**：过滤条件（排除 `prompt_embeds`/空 `data`/已缓存项）与按 `modality` 排序必须与 `EncoderRunner` 严格同构，否则 LoRA token 映射越界。
- **统一多维 RoPE 状态（[mm/rope.py](../vllm/vllm/v1/worker/gpu/mm/rope.py#L20-L213)）**：统一 M-RoPE 与 XD-RoPE（由 `num_dims` 与 `has_delta` 参数化），`prefill_positions` 以 `StagedWriteTensor(..., uva_instead_of_gpu=True)` 存 UVA 省显存；步级输出 `positions` 刻意分配 `(num_dims, max_num_tokens + 1)` 使切片保持非连续视图以适配 `torch.compile` 静态 stride 约束；单核 `_prepare_rope_positions_kernel` 全 GPU 生成位置，支持 P/D `position_delta` 迁移与 EVS `update_prefill_positions`。
- **EPD 纯编码器入口（[mm_encoder_model_runner.py](../vllm/vllm/v1/worker/mm_encoder_model_runner.py#L38-L175)）**：继承 `GPUModelRunner`，不持 LLM/KV/Sampler/Decoder CG（断言 `dp_size == 1`）。因无 `AsyncOutput.get_output()` 同步屏障回收 `UvaBufferPool` 槽位，额外维护深度 `max_concurrent_batches` 的阻塞 `torch.Event` 环，通过 `input_tensor_semaphore()` 严格保护在途 GPU 读不被覆盖。

#### 2. Pooling 子系统（`pool/pooling_runner.py`）
- **核心职责与抽象**：`PoolingRunner`（[pool/pooling_runner.py](../vllm/vllm/v1/worker/gpu/pool/pooling_runner.py#L20-L210)）与生成路径（`Sampler`/`Speculator`/`StructuredOutputsWorker`）完全正交互斥，仅在 `is_pooling_model and is_last_pp_rank` 实例化（静态 `get_supported_tasks(model)` 供首 PP rank 查询），严格限定 5 类任务 `_SUPPORTED_TASKS = {"embed", "classify", "token_embed", "token_classify", "embed&token_classify"}`。
- **状态归属与硬约束**：**独占**按 `req_index` 索引的 `pooling_params`/`pooling_states`/`prompt_token_ids` 及组合的 `LateInteractionRunner`（位于跨 runner 公共目录 `vllm/v1/pool/late_interaction_runner.py`）；`on_requests_finished()` 仅对真正完成请求释放状态（被抢占请求保留 Late Interaction query 缓存引用）。`pool()` 显式利用“Pooling 绝无投机 token，故 `seq_lens_cpu_upper_bound` 是精确序列长度”构建 `pooling_cursor`，仅消费最终 `hidden_states` 并完全解耦于 `EncoderOnlyModelState` 的非因果双向注意力实现。

---

## 三、全局模块边界矩阵与跨模块硬性约束总览

### 3.1 全局模块边界总表

| 模块 / 子系统 | 核心职责 | 独占状态 / 数据 | 明确不负责（越界红线） | 关键硬约束与不变量 |
| :--- | :--- | :--- | :--- | :--- |
| `gpu_worker.py` | GPU 进程宿主、分布式/内存池/热重载/睡眠唤醒与零同步门控 | 分布式上下文、CuMem 池、PP 传输句柄、`WeightTransferEngine`、Profiler | 请求槽位、批次排序、Triton 输入构建、Attention metadata、采样/投机 | 强制要求 Triton；warmup 后启用 `@with_gpu_sync_check` 拦截显式及非 pinned/非 dense 同步；`shutdown` 必释 CuMem 池 |
| `model_runner.py` | 全模型通用两阶段执行编排器（`execute_model` → `sample_tokens`/`pool`） | `ExecuteModelState`、`decode_query_len`、非首 PP `intermediate_tensors`、`output_copy_stream`、动态 `dp_size`/`dp_rank` | 任何模型特异分支、CG/DP/PP/PCP/DBO/Connector/Sampler/Speculator/Pooler 内部细节 | 严守文件头极简宪法；`set_default_max_concurrency` 最先执行；`finish_requests` 区分 `finished` vs `preempted` 且按 `sorted` 释放；`AsyncOutput` 先于 `postprocess_sampled` 与 `propose`；PP 首/末严格分权 |
| `buffer_utils.py` | UVA/NonUVA 零拷贝轮转池与差量 Triton scatter 原语 | `UvaBuffer`/`NonUvaBuffer`、`UvaBufferPool`、`UvaBackedTensor`、`StagedWriteTensor`、`FusedStagedWriter` | 请求/块业务语义、GPU reader 退休同步机制 | 轮转回槽前调用方保 GPU reader 退休；`stage_write` 对 `ndarray`/`array` 仅存引用不可原地改写；`FusedStagedWriter` 限 `int32`；NVIDIA CC 自动退化 `NonUvaBuffer` |
| `states.py` | 跨步持久化请求槽位池与最小公共请求状态 | `req_id <-> req_idx` 映射、`free_indices`、`all_token_ids`、`prompt_len`/`prefill_len`/`total_len`、`num_computed_tokens`（GPU+CPU）、`last_sampled_tokens`、`draft_tokens`、`next_prefill_tokens` | 单步批次顺序、KV 块表、采样超参、LoRA、模型私有状态 | `prefill_len >= prompt_len`；`num_computed_tokens_np` 仅作乐观上界；`all_token_ids` 默认 UVA、高频扫描投机器用 dense GPU；`add_request` 须配 `apply_staged_writes` |
| `input_batch.py` | 静态持久前向缓冲、单步 `InputBatch` 视图与 6 个通用 Triton 核 | `InputBuffers` 静态 GPU 张量、`InputBatch` 视图及核心输入/后更新 Triton kernels | 槽位增删、块表与 slot、M-RoPE 覆写、PCP 切分 | `InputBuffers` 地址恒定保 FULL CG；`+1` CTA 清零尾部 `seq_lens`；`num_new_sampled_tokens ∈ {0, 1}` 且 `scheduled >= num_logits`；`post_update` 跳过 `idx_mapping == -1` |
| `block_table.py` | 多 KV 组块表增量写入、前向行聚集与逐 token Slot Mapping | 持久 `block_tables`、`num_blocks`、`FusedStagedWriter`、前向 `input_block_tables`/`slot_mappings`、`uint64` 指针数组、`_num_dirty_rows` | 物理 KV 块分配与前缀缓存（Scheduler）、显存块清零/CoW、Attention metadata | 块 0 为保留 Null Block；`slot_mappings` 行 128B 对齐且 `+1` CTA 填 `PAD_SLOT_ID (-1)`；gather 清脏行并在 `cp_size==1` 屏蔽 SWA 窗外块；`idx_mapping == -1` 不读块表 |
| `attn_utils.py` | `AttentionGroup` 装配、KV 分配绑定、`FastPrefillHelper` 与 `build_attn_metadata` | `AttentionCGSupportInfo`、`FastPrefillHelper` 缓冲、跨组/跨微批共享 `attn_backend_workspace` | Encoder-Only 无 KV 组、底层 AttentionBackend 内核、块表/slot 计算 | `init_attn_backend` 先于 `init_kv_cache`；微批共享 workspace 依赖同流串行发射；FastPrefill 在 `FULL`/DBO/LoRA 禁用；同构 Mamba 组跨组复用 metadata |
| `async_utils.py` & `shutdown.py` | 独立 D2H 流异步输出物化、步级计时与进程级单例清理 | `AsyncOutput`/`AsyncPoolingOutput`（强引用保活 GPU 张量 + blocking `copy_event`）、`StepTimingCollector` | 采样/池化计算、KV 轮询实现、请求状态推进 | **`copy_stream` 严禁跑任何计算核**；必用 `torch.Event(blocking=True)`；`get_output()` 仅调一次且 `finally` 收取 KV 结果；`free_before_shutdown` 须在同步后、`gc.collect()` 前调用 |
| `model_states/` (9 文件) | 模型架构差异多态封装与外部 `get_model_state_cls()` 扩展 | 首 PP `EncoderRunner`、`RopeState`、`PromptEmbedsState`、`MultiModalPruner`、`mm_prefix_ranges`、`encoder_attn_groups`、`MambaHybrid`/`RecoverSSM` 状态 | 通用请求槽位管理、主执行环路调度、采样/投机主算法 | 5 级解析优先；`DefaultModelState` 与 `attn_utils` 零模型特化污染；`preprocess_state` 仅真实批且零同步；`MambaHybrid` 兼容 PP `-1` 哨兵；`supports_prompt_embeds` 启动快速失败 |
| `cudagraph_utils.py` & `warmup.py` & `ubatch_utils.py` | O(1) CG 分发/捕获/显存估算、拟真预热、DBO 微批两阶段捕获执行 | 图映射与查表、`ModelCudaGraphManager` 持久输出；`UBatchRunner` 微批缓冲、双流与屏障 | 跨 DP 协商（`dp_utils`）、KV shrink 策略、层内微批切换原语 | 先 `PIECEWISE` 后 `FULL` 且降序捕获；`FULL` 捕获/重放前后与 offloader 汇合；profiling 用 throwaway pool 禁重放；warmup 走 `worker` 回调且每步 `synchronize()`；DBO 仅 `FULL`/eager 且子批禁采样 |
| `dp_utils.py` & `pp_utils.py` & `cp_utils.py` & `pcp_manager.py` & `eplb_utils.py` | 跨 DP 共识、零气泡异步 PP 广播/中继、DCP 核、PCP 影子批隔离与 EPLB 生命周期 | `DPSyncState`；`PPHandler` 副流/兄弟组/FIFO/代际计数；`PCPManager` 2x 私有缓冲与还原索引；`EPLBController` 双层抑制 | 主线 P2P send/recv（`gpu_worker`）、MoE/EPLB 底层重排算法、采样逻辑 | `DPSyncState` 比特级全 rank 一致；PP 广播触发与宽度全 rank 对称且跨流 `record_stream`；PCP 严禁在局部批采样、复制行仅 rank 0 写 KV；`eplb.suppress()` 必清 GPU `should_record_tensor` |
| `kv_connector.py` & `ec_connector.py` & `lora_utils.py` & `structured_outputs.py` & `metrics/` | KV/EC No-Op 门面、CPU LoRA 状态与图档位、双流语法掩码与单 pass NaN 统计 | KV 轮询锁与 `taker` 队列；`LoraState`；`StructuredOutputsWorker` 缓冲与 `copy_stream` | 底层传输协议、LoRA 权重管理器、文法 FSM 编译、采样算法 | `ActiveKVConnector` 100% 连接器无关且同步失败防超车；EC 差集自动卸载 + RAII 清理；LoRA 混批 `+1`、`prompt_lora_mapping` 按 `num_logits` 重复；语法核读 GPU `cu_num_logits` + 双侧 `wait_stream` |
| `sample/` (19 文件) | 全 GPU 采样管道、Gumbel-Max、内置/自定义 `LogitsProcessor`、Logprobs、TP 批分片与水印核 | `SamplingStates`、`LogitBias`/`Penalties`/`BadWords`/`ThinkingBudget`/`TraceReplay`、`PromptLogprobsWorker`、`BatchSharder` | Grammar 掩码前置、投机拒绝裁决、`RequestState` 写权限、Pooling 模型 | 仅 `is_last_pp_rank and not pooling`；不可交换 8 步管道且保留原始 `logits`；`logits_processor` 须 **import-light**；禁数据依赖形状算子引发隐式 sync；禁用态零分配 |
| `spec_decode/` (64 文件) | 插件化声明配置、5 大范式 16 实现目录、4 阶段拒绝采样、分片缓存与无损自适应验证 | 草稿模型/独立 `InputBuffers`/独立 CG 管理器、`DraftLogitsCache`、`DraftTokensHandler`、`OnlineAcceptanceEstimator`、`AdaptiveVerificationManager` | 目标前向与权重、主调度与物理 KV 分配器、`Sampler` 超参存储 | `config.py` **import-light**；`model_runner.py` 零算法名分支（仅 7 处 `DraftModelSpeculator` 检查）；`RejectionSampler` 组合 `Sampler`；自适应特征 `logit(max q)` 仅依前缀分布保无损；全部驻留末 PP rank |
| `mm/` (5 文件) + `mm_encoder_model_runner.py` & `pool/` (2 文件) | 多模态缓存/分模态编码/多模态 LoRA/统一 RoPE、EPD 纯编码器 Runner、非生成 Pooling 执行 | `EncoderCache`、`EncoderRunner` 定址 `inputs_embeds`、`RopeState`（UVA 表）、`_input_events` 信号量；`PoolingRunner` 字典 + `LateInteractionRunner` | 生成采样组件、双向编码器注意力元数据（归 `EncoderOnlyModelState`）、`mm_prefix_ranges`（归 `DefaultModelState`） | `EncoderCache` 仅首 PP rank；`mm/lora.py` 过滤/排序必与 `EncoderRunner` 同构；`RopeState.positions` 多 1 列保非连续；`PoolingRunner` 仅末 PP rank 且抢占保留 query 缓存 |

---

### 3.2 八大核心跨模块边界契约

1. **`Scheduler <-> Runner` 契约**：`SchedulerOutput` 只下发增量（`NewRequestData` / `CachedRequestData` / `preempted_req_ids` / `free_encoder_mm_hashes`）；`EngineCore` 在未完成上一步 `sample_tokens()` 前绝不可为延迟步发射下一步 `execute_model()`（防止覆写 `execute_model_state`）；`AsyncModelRunnerOutput` 要求 `get_output()` 单次消费且 `get_kv_connector_output()` 在异常路径仍可抢救本步 KV 状态。
2. **`Runner <-> ModelState` 契约**：`ModelState` 在 `load_model()` 之后原子构造，绝不两阶段 `set_model()`；`prepare_inputs()` 返回字典通过 `**` 覆写默认 `model_inputs`；`ModelSpecificAttnMetadata` 以双层回调注入注意力参数而不污染 `attn_utils.py`；`preprocess_state()` 必在 `gather_block_tables` 之后、`prepare_attn` 之前，且 `postprocess_state()` 必须兼容 PP 过滤的 `-1` 哨兵行。
3. **`StructuredOutputs <-> Sampler <-> RejectionSampler` 契约**：`StructuredOutputsWorker` 独立于 `sample/`，在 `model_runner.sample()` 中先于采样器原地掩蔽 `logits`，其核内以 GPU `cu_num_logits` 为唯一真相源；`LogitBiasState` 通过 `restore_when_all_masked` 兜底停用词与文法全掩蔽冲突；`RejectionSampler` 以**组合**而非继承复用 `Sampler.apply_sampling_params()`，词表级 `draft_logits` 严禁核外 gather 拷贝。
4. **`Runner <-> Speculator` 契约**：`model_runner.py` 只能读取 `SpeculatorConfig` 声明的能力标志与 `BaseSpeculator`/`DraftModelSpeculator` 的最小 7 处检查点；草稿加载/捕获/前向必在 `draft_context()`（`single_pp_stage` + 可选独立 workspace lane）内运行；步尾严格遵守 `AsyncOutput`（启动 D2H）→ `gather_mm(draft_lookahead=1)` → `postprocess_sampled` → `prepare_propose` + `propose` → `kv_connector.finalize_step`。
5. **`CUDAGraph / DBO <-> Forward` 契约**：CG 模式与 padding 由 `BatchExecutionDescriptor` 在注意力准备之前决断；`model_runner.py` 显式透传固定地址的 `InputBuffers` 切片给 `self.model(...)`；捕获严格先 `PIECEWISE`（`for_capture=False`）后 `FULL`（`for_capture=True`）降序；DBO 仅支持 `FULL`/eager，微批线程在图外停泊、图内释放，且微批子 `InputBatch` 严禁流向采样层。
6. **`DP / PP / CP / PCP <-> Global Batch` 契约**：`DPSyncState` 严禁混入任何 per-rank 字段；PP 非尾 rank 绝不采样，借副流 FIFO + `req_idx_gen_np` 代际计数跨步无气泡消费，跨 stage 仅传未 pad 的 `[:num_tokens]`；PCP 将所有切分/复制/去重严格锁在 `partition_batch` 到 `restore_for_sampling` 之间，保证两头始终面对未污染的 `_global_batch`，草稿提议后须 `sync_drafts()` 广播 rank 0。
7. **`KV / EC Connector <-> AsyncOutput` 契约**：两类连接器均采用 `NO_OP` 空对象隔离主循环；`ActiveKVConnector` 严守连接器无关，仅在 `has_sync_kv_loads` 时前向前加载，异步加载推迟到 `post_forward`，并用 `taker` 序号把后台轮询结果因果锚定到对应 `AsyncOutput`；`ActiveECConnector` 通过集合差集在 `prepare_inputs_embeds` 出口自动卸载并由 `finally` 清理元数据。
8. **`EncoderCache <-> EncoderRunner / mm_lora / DefaultModelState` 契约**：`EncoderCache` 仅存于首 PP rank，故全 PP rank 需要的 `mm_prefix_ranges` 必须独立存于 `DefaultModelState`；`mm/lora.py` 的过滤与按模态排序必须与 `EncoderRunner` 完全同构；`MMEncoderModelRunner` 无 `AsyncOutput` 屏障，必须以阻塞事件环 `input_tensor_semaphore` 守护 `UvaBufferPool` 安全。

---

## 四、核心维护者图谱与 PR 检视实证（检视意见 × 改动对照）

### 4.1 实证核心维护者图谱

基于 `vllm/v1/worker/gpu/` 全部 **809 个历史提交（807 个可解析 PR）** 与 **412 个核心层 PR（410 个可解析）** 以及 **500 个子系统 PR** 的全量统计（已剔除自动化 Bot 与作者自评），MRV2 由 **“核心架构铁三角”（`njhill` + `WoosukKwon` + `LucasWilkinson`）** 协同各垂直领域守卫者共同治理（三人合计主导 412 个核心 PR 中的 161 个、39.1%，覆盖 237 人次核心评审与 379 条核心行内评论）：

| GitHub Handle | 实名 | 全目录 Authored | 全目录 Reviewed（App / CR / Inline） | 核心层 Authored | 核心层 Reviewed（App / CR / Inline） | 核心负责领域与典型 Review 关注点 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`njhill`** | Nick Hill | 108 | **190** (163 / 4 / **373**) | **73** | **109** (96 / 1 / **202**) | **MRV2 核心与子系统边界首席守门人**；主导 `kv_connector`、`warmup`、零气泡 PP、`ModelState`/`EncoderOnlyModelState`/`PromptEmbedsState`/`SpeculatorConfig`/`LogitsProcessor`；严守零同步、跨流安全、薄 `model_runner.py`、先审必要性（Deprecation-First）与禁用零分配 |
| **`WoosukKwon`** | Woosuk Kwon | **114** | **147** (139 / 5 / 117) | 69 | 79 (76 / 2 / 68) | **MRV2 奠基人与总架构师**；创立 `#25266`、`buffer_utils`、`pp_utils`、`cp_utils`、`shutdown` 并移除 MRV1（`#63373`）；严守前向输入地址显式可见、组合优于继承、Triton 表达力、禁外部 gather 大词表张量、常见路径早退与显式传参 |
| **`LucasWilkinson`** | Lucas Wilkinson | 25 | 71 (60 / 2 / 132) | 19 | 49 (40 / 2 / 109) | **CUDAGraph、KV Cache 布局与 PCP 架构师**；主导 `BatchExecutionDescriptor`、`pcp_manager`、KV 布局标准化与分配策略解耦；把控高层可插拔边界（驳回 RFC `#51212` Layer-3 Hook）、GPU 真相源与锁页异步拷贝，拒绝无关重构与冗余“Slop”校验 |
| **`yewentao256`** | Wentao Ye | 34 | 64 (53 / 0 / 50) | 18 | 24 (19 / 0 / 14) | **EPLB、E/P/D 与 MRV1→MRV2 迁移统筹者**；创建 `eplb_utils`、`ec_connector`，统筹 `#41286` 与 `#66661`；严守 `model_runner.py` 瘦身、控制单 PR Diff 规模与基准复现 |
| **`TheEpicDolphin`** | Giancarlo Delfin | 50 | 62 (53 / **15** / 106) | 6 | 14 (12 / **4** / 16) | **Spec Decode 架构主导与最严厉 `CHANGES_REQUESTED` 把关人（15 次）**；设计 `AutoRegressiveSpeculator` 兄弟基类、多步融合 CG capture-safe 契约、免 DP 同步草稿预填充与精确能力标志粒度 |
| **`benchislett`** | Benjamin Chislett | 7 | 51 (35 / 6 / 224) | 2 | 11 (7 / 2 / 46) | **高密度行内代码审查者（224 条行内评论）**；严查 `SpeculatorConfig` 抽象防泄漏、草稿器去重复、异步 Attention Metadata 契约与非侵入优化 |
| **`mgoin`** | Michael Goin | 20 | 44 (39 / 0 / 40) | 5 | 25 (23 / 0 / 20) | `model_runner`、`attn_utils`、Warmup 与多模型/跨平台兼容性核心评审者 |
| **`ZJY0516`** | Jiangyun Zhu | 8 | 41 (32 / 0 / 16) | 3 | 24 (18 / 0 / 8) | `cudagraph_utils`（12 次评审）、混合模型前缀缓存、EPLB 与跨设备通用性评审者 |
| **`NickLucche`** | Nicolò Lucchesi | 8 | 18 (8 / 0 / 34) | 5 | 14 (7 / 0 / 30) | **KV Connector 与 P/D 分离边界守护者**；铁腕守卫 `ActiveKVConnector` 连接器无关性与 `build_connector_metadata` 标准管道（`#53781`） |
| **`tlrmchlsmth`** | Tyler Michael Smith | 3 | 18 (15 / 0 / 57) | 2 | 14 (12 / 0 / 51) | DP/EP 容错、Elastic EP 与 **跨硬件边界守卫者**（`#61995` `CHANGES_REQUESTED` 拦下 CPU 子类化继承 `GPUModelRunner`） |
| **`MatthewBonanni`** | Matthew Bonanni | 9 | 17 (14 / 0 / 54) | 8 | 11 (10 / 0 / 43) | Attention/HiSparse/KV 规范专家；严守数据类职责纯度、消除 `getattr` 弱类型与显存清理（`#61452`） |
| **`ivanium`** | Ilya / ivanium | 5 | 18 (14 / 1 / 62) | 3 | 12 (10 / 1 / 35) | Hybrid KV/BlockTable、Attention 与 KV Connector 边界评审者（`#38831`） |
| **`hmellor`** | Harry Mellor | 11 | 20 (10 / 1 / 54) | 2 | 14 (7 / 1 / 41) | 跨硬件平台抽象（`torch.accelerator`）、编译配置与架构规范把关人 |

> 注：垂直专题评审中，`@SageMoore`（DBO/Ubatch，严守最小权限配置传递）、`@itayalroy`（Elastic EP，2 次 `CHANGES_REQUESTED` 守卫对象分层）与 `@DarkLight1337`（Pooling/LateInteraction，推动强类型 `LateInteractionParams` 与模块化隔离）同样发挥了关键边界守卫作用。

---

### 4.2 二十组高信号 PR 检视与改动实证对照

下文精选 **20 组**横跨核心运行时、状态/缓冲、注意力/KV、CUDA Graph/DBO、DP/PP/PCP/EPLB、可插拔边界、Connectors、ModelState、SpecDecode、Sampling、MM/Pool/LoRA 与 StructuredOutputs 的高信号 PR 检视案例（涵盖全部标志性 `CHANGES_REQUESTED` 案例与 RFC `#51212`）。所有英文引语均为 GitHub 原文**逐字摘录**，每组均附检视前后的代码/结构对照与确认的设计红线。

---

#### Case 1：`#25266` — `GPU Model Runner V2`（奠基：First-Class Full CG、全 64 位指针安全与 Event 复用）

- **元信息**：Author `@WoosukKwon` | Reviewers `@njhill`, `@LucasWilkinson`, `@NickLucche`, `@jikunshang` | **MERGED**（`30b44a1598`）
- **维护者 Verbatim 原话**：
  - `@LucasWilkinson`（`model_runner.py:266`）：
    > "nice! happy to see this above attention metadata prep; we should definitely treat full-cudagraphs as first-class and I think padding for cudagraphs before attention metadata prep has been a major source of headaches/bugs; very excited about this!"
  - `@njhill`（`async_utils.py:27`）：
    > "Apparently it's good practice to reuse events for performance (unsure if it makes a meaningful difference tho)"
  - `@jikunshang`（`block_table.py:88`）：
    > "the data_ptr() API return a virtual address which should be uint64 value. on cuda platform, this value is 48bit valid, high 16 bit is all zeros, like `0x734f9a400000` on xpu platfotm, high 16 bits are 0xffff, like `0xffff80b67fc00000` ... I strongly suggest using uint64 for this tensor."
- **中文解读**：奠基评审直接定下 V2 三大基因——将 Full CUDA Graph 决策与 padding 前置于 Attention Metadata 准备之前、在 `AsyncOutput` 复用 `copy_event` 消除每步临时对象分配、用 `uint64` 存 `data_ptr()` 覆盖全 64 位跨平台虚拟地址。
- **Before vs After 对照**：
  ```python
  # BEFORE (#25266 初始提交)
  ptrs_tensor_cpu = torch.tensor([t.data_ptr() for t in x], dtype=torch.int64, ...)
  class AsyncOutput(AsyncModelRunnerOutput):
      def __init__(self, model_runner_output, sampler_output, num_sampled_tokens, copy_stream):
          self.copy_event = torch.cuda.Event()  # 每步新建 Event

  # AFTER (#25266 合并版 30b44a1598)
  return torch.tensor([t.data_ptr() for t in x], dtype=torch.uint64, device=self.device)
  class AsyncOutput(AsyncModelRunnerOutput):
      def __init__(self, ..., copy_stream: torch.cuda.Stream, copy_event: torch.cuda.Event):
          self.copy_event = copy_event  # 复用事件并强引用保活 GPU/CPU 张量
  ```
- **确立边界**：Full CG 一等公民前置原则；异步 D2H 热路径零临时同步原语、全 64 位无符号指针安全。

---

#### Case 2：`#32083` + `#55819` — `Remove async barrier` & `Use UVA-backed contents for MRV2 apply_write`（无屏障缓冲与反抽象复制）

- **元信息**：`#32083` Author `@WoosukKwon`, Rev `@njhill`（`025a32f9ed`）；`#55819` Author `@bjf-frz`, Rev `@njhill`（`2e0ee66cab`）
- **维护者 Verbatim 原话**：
  - `@WoosukKwon`（`#32083`, `buffer_utils.py:115`，回应去掉核内单次 `if` 的建议）：
    > "Good point. I considered it, but found that the current implementation is a bit cleaner."
  - `@njhill`（`#55819`, Review 正文）：
    > "Thanks @bjf-frz! This looks good to me, but I think we could just modify the existing `UvaBufferPool` rather than introducing growable one. I think it would be compatible. Size can just be initial size."
- **中文解读**：`#32083` 用多槽轮转 UVA 缓冲池与 `StagedWriteTensor` 彻底消除 `async_barrier`，并体现“清晰度优先于微不足道微优化”的克制；`#55819` 拦截新建平行 `GrowableUvaBufferPool` 类，强制原地向后兼容扩展单一 `UvaBufferPool`。
- **Before vs After 对照**：
  ```python
  # BEFORE (#55819 初版): 新建平行类 GrowableUvaBufferPool，造成缓冲原语双轨膨胀
  # AFTER (#55819 合并版 2e0ee66cab — buffer_utils.py): 原地扩展 UvaBufferPool 按 2 的幂动态扩容
  class UvaBufferPool:
      def copy_to_uva(self, x: torch.Tensor | np.ndarray) -> torch.Tensor:
          self._curr = (self._curr + 1) % self.max_concurrency
          buf = self._uva_bufs[self._curr]
          n = len(x)
          if n > buf.cpu.shape[0]:
              capacity = 1 << (n - 1).bit_length()
              buf = UvaBuffer((capacity, *buf.cpu.shape[1:]), self.dtype)
              self._uva_bufs[self._curr] = buf
          dst = buf.cpu if isinstance(x, torch.Tensor) else buf.np
          dst[:n] = x
          return buf.uva[:n]
  ```
- **确立边界**：以环形槽轮转替代同步屏障；能原地兼容增强的核心原语绝不另起平行变体类。

---

#### Case 3：`#39833` — `fix: model accuracy regression caused by reusing stale last_sampled_tokens`（热路径零隐式同步红线）

- **元信息**：Author `@liuzijing2014` | Reviewer `@njhill` | **MERGED**（`9a6a66f3b8`）
- **维护者 Verbatim 原话**：
  - `@njhill`（Review 正文）：
    > "Thanks @liuzijing2014 great catch! We just need to adjust this to avoid introducing a cpu sync."
  - `@njhill`（`states.py:113` 跟进）：
    > "@liuzijing2014 ah I just remembered a trick for this:
    > `self.last_sampled_tokens[req_idx:req_idx + 1] = all_token_ids[num_computed_tokens - 1]`
    > This does not involve a sync due to a pytorch quirk. It would be best to include a comment explaining that though!"
  - `@njhill`（`states.py:115`）：
    > "Actually I don't think we need the else path. The `combine_sampled_and_draft_tokens` won't read the value in this case right?"
- **中文解读**：即使是精度 Bugfix，也绝不容许在 `RequestState.add_request` 引入标量索引赋值导致的 PyTorch 隐式同步；同时砍掉下游核不会读取的防御性 `else` 清零，要求为非直观 `fill_` 切片技巧加注原因。
- **Before vs After 对照**：
  ```python
  # BEFORE (#39833 评审前 — states.py)
  if num_computed_tokens > 0 and num_computed_tokens <= len(all_token_ids):
      self.last_sampled_tokens[req_idx] = all_token_ids[num_computed_tokens - 1]  # 隐式 CPU/GPU sync!
  else:
      self.last_sampled_tokens[req_idx] = 0                                        # 冗余写 + 隐式 sync!

  # AFTER (#39833 合并版 9a6a66f3b8 — states.py)
  if num_computed_tokens > 0 and num_computed_tokens <= prefill_len:
      # Use a slice assignment rather than scalar indexing so the
      # write is dispatched through fill_ without a host/device sync.
      self.last_sampled_tokens[req_idx : req_idx + 1] = all_token_ids[num_computed_tokens - 1]
  ```
- **确立边界**：零隐式 CPU-GPU 同步无豁免；删掉不被下游消费的冗余防御写；底层反直觉技巧必须自文档化。

---

#### Case 4：`#37028` + `#38831` — `Streaming Inputs` & `Hybrid kernel block size`（共享层不为单模型买单、拒伪优化、类型胜于注释）

- **元信息**：`#37028` Author `@santiramos27`, Rev `@njhill`（`85f671b8e1`）；`#38831` Author `@MengqingCao`, Rev `@njhill`, `@ivanium`（`1223732dda`）
- **维护者 Verbatim 原话**：
  - `@njhill`（`#37028`, `attn_utils.py:224`）：
    > "@santiramos27 yes this doesn't look right, we want to avoid unconditionally syncing to cpu.
    > Why do we need to do this here, won't the copy just happen lazily when accessed by whisper_causal?"
  - `@njhill`（`#38831`, `block_table.py:150`）：
    > "Thanks @MengqingCao! nice analysis. I'm still a bit torn on this since it adds more code/complexity and in the decode case is actually slower. But I understand that the overhead can be more significant for prefill."
    > "I think for this PR lets keep the simpler version and we can consider the optimization as a separate follow-on?"
  - `@njhill`（`#38831`, `attn_utils.py:355`）：
    > "I think we can remove the comment and just make sure to change the type of `attn_groups` in the `_reshape_kv_cache` function signature [above](https://github.com/vllm-project/vllm/pull/38831/changes#diff-9b864c13232e1f03b906ccc83311fa78d1c37988616ae88b4afdbb5c0d186a75R291) to be `Sequence[AttentionGroup]` rather than `Iterable[AttentionGroup]`"
- **中文解读**：`#37028` 否决在共享 `attn_utils.py` 中为了 Whisper 提前物化 `seq_lens_cpu`；`#38831` 在基准证明 NumPy 块映射在 Decode 反而更慢后，果断回退为 2 行列表推导、去掉多余 `self.kernel_block_sizes` 字段，并用 `Sequence` 类型取代 3 行防生成器耗尽注释。
- **Before vs After 对照**：
  ```python
  # BEFORE (#37028 attn_utils.py & #38831 block_table.py 评审前)
  _ = common_attn_metadata.seq_lens_cpu          # 污染全模型触发无条件 D2H!
  kernel_block_ids = np.asarray(kv_manager_block_ids, dtype=np.int32).reshape(-1, 1) * bpk + arange
  return kernel_block_ids.reshape(-1).tolist()   # Decode 下更慢且增加状态字段

  # AFTER (85f671b8e1 & 1223732dda)
  # 1) attn_utils.py 零同步；whisper_causal.py 自行判空 _seq_lens_cpu
  # 2) block_table.py 回归 2 行极简推导 + Sequence[AttentionGroup] 静态约束
  if bpk > 1:
      block_ids = [b * bpk + k for b in block_ids for k in range(bpk)]
  ```
- **确立边界**：共享层严禁为单一模型付出无条件同步代价；简单性压倒 Decode 退化的局部微优化；用精确类型编码不变量。

---

#### Case 5：`#51718` + `#61452` — `Standardize KV cache layout` & `Move KV cache allocation policy out of KVCacheSpecs`（显式传参、纯视图边界与数据类纯度）

- **元信息**：Author `@LucasWilkinson` | Reviewers `@njhill`, `@MatthewBonanni`, `@WoosukKwon` | **MERGED**（`8bdc70ec7b` / `43c1db8c9f`）
- **维护者 Verbatim 原话**：
  - `@njhill`（`#51718`, `vllm/v1/attention/backends/utils.py:283`）：
    > "This branch never fires in production: resolution now runs in the engine-core process, where `get_current_vllm_config_or_none()` is unset (nothing in `vllm/v1/engine/` wraps init in `set_current_vllm_config`), so it returns None and NIXL/Mooncake/Offloading silently lose their required LBHNC. On main this was primed from worker processes under a config context. `resolve_kv_cache_layout` should take `vllm_config` (or the connector preference) explicitly."
  - `@LucasWilkinson`（`#51718`, 回应 kernel-block 步长错位）：
    > "Good catch! Rather than scaling strides, I decided to make registration regroup kernel-granular views back to manager blocks with a pure view (group_kernel_blocks, an unflatten(0, (num_blocks, ratio))) so the downstream arithmetic is unchanged from before."
  - `@MatthewBonanni`（`#61452`, `single_type_kv_cache_manager.py:852` & `1695`）：
    > "Why is `non_causal` part of `Params`? This doesn't affect allocation policy, right? Seems like it's only read by the engine to decide whether to disable chunked prefill and prefix caching but this probably isn't the right place for it"
    > "nit: can we get rid of these `getattr`s by asserting `MambaSpec`?"
- **中文解读**：彻底划清 KV 物理布局、块分配策略与层物理规范三条界线：跨进程复用逻辑禁读隐式线程全局配置；kernel-block 注册通过无拷贝 `unflatten` 纯视图维持下游 manager-block 契约；分配策略 `Params` 只放真正影响分配的参数，并消除弱类型 `getattr`。
- **Before vs After 对照**：
  ```python
  # BEFORE (#51718 / #61452 评审前)
  elif (connector := get_kv_connector_cache_layout()) is not None:  # EngineCore 中隐式全局返回 None!
  class Params(SingleTypeKVCacheManager.Params):
      non_causal: bool = False                                       # 非分配策略字段混入
  # 以及 getattr(spec, "state_alignment", 1)

  # AFTER (8bdc70ec7b & 43c1db8c9f)
  # 1) 显式传 vllm_config，pure view group_kernel_blocks (unflatten) 保持步长语义
  # 2) 从 Params 移除 non_causal，以 assert isinstance(spec, MambaSpec) 取代 getattr
  ```
- **确立边界**：显式依赖传递优先于隐式进程全局状态；配置数据类恪守单一归属；用类型断言替代 `getattr`。

---

#### Case 6：`#50721` + `#59981` — `Enable routed-experts capture` & `NVIDIA Confidential Computing`（极薄 Runner、小众零侵入与拷贝流纯度）

- **元信息**：`#50721` Author `@aoshen02`, Rev `@njhill`（`42ab184ea7`）；`#59981` Author `@ybgao-nvidia`, Rev `@njhill`, `@benchislett`（`cb628eee9e`）
- **维护者 Verbatim 原话**：
  - `@njhill`（`#50721`, `model_runner.py:317`）：
    > "Actually @aoshen02 I was wondering could we move even more of this inside `RoutedExpertsCapturer` i.e. pass `self.kv_cache_config` to its constructor so that it can keep `routed_experts_attn_gid` internally.
    > Then, have a `get_routed_experts` on `RoutedExpertsCapturer` itself which takes `slot_mappings` and `num_tokens`, and we can further reduce the RE-specific logic in this file."
  - `@njhill`（`#59981`, Issue 评论）：
    > "@ybgao-nvidia @yeighta @Alex-Carter01 @benchislett I have a proposed less-invasive version of this here: https://github.com/vllm-project/vllm/compare/main...njhill:vllm:ybgao/conf-computing-v2-runner
    > It is based on top of this PR's branch, and reverts most of the core model runner changes.
    > I think this would be preferred since it's a relatively niche feature. Please let me know if it looks ok, perhaps you could benchmark it if so?"
  - `@njhill`（`#59981`, `conf_compute_utils.py:178`）：
    > "Recording readiness on the producer stream assumes a registered stream only carries D2H copies after its `wait_stream()`, but that's not true for the output copy stream. In `AsyncOutput.__init__` (`async_utils.py`), `get_ep_all2all_manager().query_fault()` runs `(current != last).any()` on `copy_stream`, and `has_fault.to("cpu", non_blocking=True)` follows it. With this change, the readiness event for that copy is recorded on `main_stream`, which isn't ordered after the `.any()` kernel, so the worker can copy `has_fault` before it has been computed (EP fault detection + CC)."
- **中文解读**：`#50721` 将全部路由专家捕获字段与方法推回 `RoutedExpertsCapturer`；`#59981` 更是回滚绝大部分核心改动（使 `model_runner.py` 仅净改 6 行），将 NVIDIA CC 逻辑完全隔离到 `conf_compute_utils.py`，并顺势揪出 `AsyncOutput` 在 `copy_stream` 上跑计算 kernel 的跨流竞态。
- **Before vs After 对照**：
  ```python
  # BEFORE (#59981 async_utils.py 合并前)
  with stream(copy_stream, main_stream):
      copy_stream.wait_stream(main_stream)
      if check_ep_fault:
          has_fault = get_ep_all2all_manager().query_fault()   # 在 copy_stream 上跑计算!
          self._has_fault = has_fault.to("cpu", non_blocking=True)

  # AFTER (#59981 cb628eee9e — async_utils.py)
  self._has_fault_gpu = get_ep_all2all_manager().query_fault() if check_ep_fault else None  # 留在 main_stream
  with stream(copy_stream, main_stream):
      copy_stream.wait_stream(main_stream)
      if self._has_fault_gpu is not None:
          self._has_fault = self._has_fault_gpu.to("cpu", non_blocking=True)                # copy_stream 纯拷贝
  ```
- **确立边界**：特性私有字段无条件推离 `model_runner.py`；小众硬件特性对主干零侵入；`output_copy_stream` 严守“仅纯 D2H 拷贝”铁律。

---

#### Case 7：`#32771` → `#35959` — `piecewise & mixed cudagraph` → `Extensible CG dispatch rework`（窄接口解耦与拒绝隐式默认参数）

- **元信息**：`#32771` Author `@izhuhaoran`, Rev `@njhill`, `@LucasWilkinson`, `@WoosukKwon`（`11d3976b88`）；`#35959` Author `@LucasWilkinson`, Rev `@WoosukKwon`（`483463f735`）
- **维护者 Verbatim 原话**：
  - `@njhill`（`#32771`, `model_runner.py:362`）：
    > "Could you move this method into `cudagraph_utils.py` / `CudaGraphManager`. Also I don't think it needs to take scheduler_output, we can pass some of these things directly, such as num_reqs. With a recent PR merged, we have `max_query_len` here too (same as max_num_scheduled_tokens)"
  - `@LucasWilkinson`（`#32771`, Issue 评论）：
    > "I don't think we need to do it now but we should start thinking about how we can more uniquely identify cudagraphs based on the features/configuration of the captured graph. I dont think `num_tokens` is sufficient or explicit enough. ... If more \"batch types\" are needed this doesn't feel very scalable, e.g. of features that would have different \"batch types\" are: 1) lora... 2) [dynamic spec-decode](https://github.com/vllm-project/vllm/pull/32374)..."
  - `@WoosukKwon`（`#35959`, `block_table.py:109`）：
    > "style nit: I think it's clearer to remove the default value and ask the caller to always explicitly decide whether it wants padding."
- **中文解读**：两幕式重构完整展示了 MRV2 演进范式：先剥离 `SchedulerOutput` 依赖迁入 `CudaGraphManager`，再以冻结值对象 `BatchExecutionDescriptor` 统一扩展至 LoRA/动态投机/DBO，并强制移除 `num_reqs_padded: int | None = None` 默认值逼迫调用点显式决策。
- **Before vs After 对照**：
  ```python
  # BEFORE (#32771 & #35959 评审前)
  def _get_cudagraph_runtime_mode(self, scheduler_output: SchedulerOutput): ...
  def gather_block_tables(self, idx_mapping: torch.Tensor, num_reqs_padded: int | None = None): ...

  # AFTER (11d3976b88 & 483463f735)
  @dataclass(frozen=True)
  class BatchExecutionDescriptor:
      cg_mode: CUDAGraphMode; num_tokens: int; num_reqs: int | None; uniform_token_count: int | None = None
  def gather_block_tables(self, idx_mapping: torch.Tensor, num_reqs_padded: int) -> tuple[torch.Tensor, ...]: ...
  ```
- **确立边界**：CG 模块仅接收最小标量/描述符、不耦合 `SchedulerOutput`；涉及显存布局与 padding 的参数严禁隐藏默认值。

---

#### Case 8：`#50945` (+ `#51700`) — `DBO support, eager mode` & `FULL CUDA graph capture for microbatched steps`（微批状态归属与最小权限传参）

- **元信息**：Author `@specture724` | Reviewers `@njhill`, `@LucasWilkinson`, `@SageMoore` | **MERGED**（`3f41d102c5` / `73d2a8cf86`）
- **维护者 Verbatim 原话**：
  - `@LucasWilkinson`（`#50945`, `input_batch.py:50`）：
    > "can we move this into the `ubatch_runner`?"
  - `@SageMoore`（`#50945`, `dp_utils.py:58`）：
    > "There's a lot of indirection and passing around unnecessary state here. There are two questions we are trying to answer with this code. 1. Does the model runner on all ranks want to run with DBO? 2. Are all ranks running with a `num_tokens` that is greater than the `parallel_config.dbo_prefill/decode_token_threshold`? Let's just pass in a boolean to answer the first question: `allow_ubatching`. ... The above changes should allow you to delete `wants_ubatch` and this accompanying for loop all together which would be a nice simplification. You also no longer need to plumb the ubatch runner into this file."
  - `@njhill`（`#50945`, `model_runner.py:1802`）：
    > "Suggest to revert this comment change. If additional explanation is needed have it within the ubatch-specific files."
- **中文解读**：三道防线并举——将 `ubatch_query_start_loc`/`ubatch_seq_lens` 逐出 `InputBuffers` 归位 `UBatchRunner`；`dp_utils.py` 不再透传重型 `ubatch_runner` 对象，只传 `allow_ubatching: bool` 与 `parallel_config`（不传整包 `vllm_config`）；连解释性注释也严格按模块归属隔离。
- **Before vs After 对照**：
  ```python
  # BEFORE (#50945 评审前): ubatch 缓冲在 input_batch.py；dp_utils.py 透传 ubatch_runner；ubatch_utils 吃完整 VllmConfig
  # AFTER (3f41d102c5): 缓冲迁入 UBatchRunner；dp_utils 仅收最小标量与 ParallelConfig
  def sync_cudagraph_and_dp_padding(..., parallel_config: ParallelConfig | None = None, allow_ubatching: bool = False, ...):
      tensor[4][dp_rank] = int(allow_ubatching)
  ```
- **确立边界**：状态归属即生命周期归属；最小权限配置传递（只传 `ParallelConfig` 不传 `VllmConfig`）；注释同样遵守边界纪律。

---

#### Case 9：`#33960` (`CHANGES_REQUESTED`) → `#34724` → `#42187` — PP 显式输入地址铁律与零气泡异步广播

- **元信息**：`#33960` Author `@ZhanqiuHu`, Rev `@WoosukKwon`（**`CHANGES_REQUESTED`** → `APPROVED`）, `@njhill`（`9a8853f781`）；`#34724` Author `@WoosukKwon`（`be3af2d29e`）；`#42187` Author `@njhill`, Rev `@WoosukKwon`（`e15f20258b`）
- **维护者 Verbatim 原话**：
  - `@WoosukKwon`（`#33960`, `model_runner.py:945` — **MRV2 最具代表性的设计铁律之一**）：
    > "Can we keep the model inputs explicit? I’m not a fan of encapsulating them into a separate object. For example, when supporting CUDA graphs, it’s critical to reason about all inputs and ensure they use consistent memory addresses. This abstraction makes that harder to see."
  - `@WoosukKwon`（`#33960`, `model_runner.py:186`）：
    > "For better readability, can we not initialize `pp_handler` at all when PP is not used? As PP is not a super popular feature, I think we should prioritize users/developers who do not want to be bothered by it."
  - `@WoosukKwon`（`#42187`, `pp_utils.py:209` & `model_runner.py:1047`）：
    > "Why not send all?"
    > "Maybe it's good to comment here too?
    > `idx_mapping: torch.Tensor,  # May include -1 for masked entries`"
- **中文解读**：`#33960` 坚决否决将前向输入张量黑盒封装进 `PPHandler.prepare_model_inputs`，强调 CUDA Graph 正确性依赖肉眼可见的固定张量地址，同时要求低频特性（PP）在未启用时对多数开发者零认知打扰；`#42187` 中一句 `"Why not send all?"` 砍掉了发送端复杂的 `np.flatnonzero` + H2D 子集过滤，改为全块直发 + 接收端掩码过滤，并要求在方法签名明注 `-1` 哨兵契约。
- **Before vs After 对照**：
  ```python
  # BEFORE (#33960 评审前 & #42187 评审前)
  model_inputs = self.pp_handler.prepare_model_inputs(input_batch.input_ids, positions, ...)  # 隐藏地址语义!
  # #42187 发送端做复杂 np.flatnonzero + H2D 子集切片后广播

  # AFTER (#33960 + #34724 + #42187 e15f20258b)
  # 1) model_runner.py 显式传入全部核心张量，内存地址静态可审
  # 2) pp_utils.py 副流整块广播 sampled_token_ids 与 torch.stack((num_sampled, num_rejected)) + record_stream
  # 3) states.py 移除 max_tokens=0 静默默认值；签名明注 idx_mapping 可含 -1 哨兵
  ```
- **确立边界**：CUDA Graph 关键路径显式可见压倒黑盒封装；低频特性禁用态零负担；小控制张量合并直发胜于复杂前置过滤。

---

#### Case 10：`#37488` + `#53934` (`CHANGES_REQUESTED` ×2) — `EPLB` & `Elastic EP`（终结 Mixin、反文件蔓延与模块级协同函数）

- **元信息**：`#37488` Author `@yewentao256`, Rev `@WoosukKwon`（`d7e93e13fb`）；`#53934` Author `@almogtavor`, Rev `@njhill`, `@itayalroy`（**`CHANGES_REQUESTED`** ×2，`171d1b9ef6`）
- **维护者 Verbatim 原话**：
  - `@WoosukKwon`（`#37488`, `model_runner.py:103`）：
    > "Can we avoid inheritance and use the composition pattern instead? We took this approach for KV connectors."
  - `@njhill`（`#53934`, `serving_state.py:12`）：
    > "I'm not sure about this, the structure of how these things are wired together seems kind of janky. At minimum I don't understand why a new file is needed here and why this wouldn't go into eplb_utils.py"
  - `@itayalroy`（`#53934`, `eplb_utils.py:164`）：
    > "This layering seems wrong, why does EPLB reach into model-runner internals such as req_states, block_tables, _remove_request and kv_block_zeroer? IIUC it seems like 2 separate issues are mixed here: 1. The model runner must isolate its request state and KV block tables from warmup requests. This belongs in `GPUModelRunner.preserve_serving_state()`. 2. EPLB must prevent dummy forwards from affecting its load statistics."
  - `@njhill`（`#53934`, `model_runner.py:1093`）：
    > "Could we move this context manager impl into eplb (a bit like we do for warmup.py), to avoid the extra eep-specifc logic in this file?"
- **中文解读**：`#37488` 当场叫停 `EPLBGPUModelRunnerMixin` 多重继承，定型 `EPLBController` 组合 + `@step_eplb_after` 装饰器；`#53934` 历经三方碰撞——否决新开零散 `serving_state.py`、否决 `EPLBController` 越界操控 runner 内部、又否决把 EEP 专属逻辑塞回 `model_runner.py`——最终以“模块级自由上下文管理器函数 `eplb_utils.preserve_serving_state(model_runner)` + `if TYPE_CHECKING:`”完美兼顾对象分层、反文件蔓延与主干瘦身。
- **Before vs After 对照**：
  ```python
  # BEFORE (#37488 & #53934 中间方案)
  class GPUModelRunner(EPLBGPUModelRunnerMixin, LoRAModelRunnerMixin): ...   # V1 风格 Mixin
  # #53934 依次尝试: 新建 serving_state.py -> EPLBController.preserve_serving_state -> GPUModelRunner.preserve_serving_state

  # AFTER (d7e93e13fb & 171d1b9ef6 — eplb_utils.py)
  self.eplb = EPLBController(self.parallel_config, self.device)              # 组合 + @step_eplb_after
  @contextmanager
  def preserve_serving_state(model_runner: "GPUModelRunner") -> Iterator[None]:  # 模块级协同函数 (类 warmup.py)
      ...
  ```
- **确立边界**：绝不再为 `GPUModelRunner` 新增 Mixin；跨组件低频扩展流程采用所属 `*_utils.py` 模块级函数 + `TYPE_CHECKING` 实现，既不越界也不膨胀主干。

---

#### Case 11：`#50066` + RFC `#51212` + `#61995` (`CHANGES_REQUESTED`) — 可插拔边界的克制：拒绝 DI 注册表、Layer-3 Hook 与跨硬件子类化

- **元信息**：`#50066` Author `@pisceskkk`, Rev `@WoosukKwon`, `@LucasWilkinson`, `@GirasoleY`（`811622c410`）；RFC `#51212` Author `@wangxiyuan`, Comment `@LucasWilkinson`；`#61995` Author `@fadara01`, Rev `@tlrmchlsmth`（**`CHANGES_REQUESTED`**）
- **维护者 Verbatim 原话**：
  - `@GirasoleY`（`#50066`, `pcp_manager.py:711`，`@WoosukKwon` 当即回复 `"+1!"`）：
    > "I wonder if we can directly supply manager_cls here instead of a registry? Feels more straightforward that way."
  - `@LucasWilkinson`（RFC `#51212`，针对在 `prepare_inputs` 等大方法内插入 Layer-3 pre/post hooks 的提议）：
    > "Overall I think this is all very reasonable with the exception of layer 3; I fear this will be too invasive for the GPU model runner and will likely be hard to standardize as new features will continually adjust the hook signatures and placements. I think for MRV2 we should try to keep the modularity/plugability at a pretty high level (which may also preclude layer 1)."
  - `@tlrmchlsmth`（`#61995`, **`CHANGES_REQUESTED`**）：
    > "I'm requesting changes because we do not want the CPU model runner to subclass the GPU model runner in this way, as it would increase the maintenance burden for GPUs and generally increase complexity.
    >
    > I understand that triton-cpu is quite immature, but if we can't use it for CPU (and keep the delta between the CPU and GPU model runners minimal), then it would be better to completely separate the implementations"
- **中文解读**：三起事件共同立下 MRV2 的 **GPU-Native / Zero GPU Burden** 铁律——可扩展性优先靠简单类参数注入（`cls: type[PCPManager] = PCPManager`），坚决反对为假想中的多后端插拔引入重型字符串 DI 注册表、会冻结 GPU 主干演进的细粒度 Layer-3 Hook，或让不兼容 Triton 的 CPU 后端子类化继承 `GPUModelRunner`（最终 `#61995` 重写为完全独立的 `vllm/v1/worker/cpu/standalone_model_runner.py`）。
- **Before vs After 对照**：
  ```python
  # BEFORE (#50066 评审前 & #61995 评审前)
  def maybe_build_pcp_manager(..., manager_name: str = DEFAULT_PCP_MANAGER_NAME): ...  # 字符串 Registry + DI
  class CPUModelRunner(GPUModelRunner): ...                                             # 跨硬件子类化污染 GPU 主干!

  # AFTER (#50066 811622c410 & #61995)
  def maybe_build_pcp_manager(..., cls: type[PCPManager] = PCPManager) -> PCPManager | None:
      cls.validate_config(vllm_config, supports_mm_inputs)
      return cls(...)
  # CPU 端彻底独立为 vllm/v1/worker/cpu/standalone_model_runner.py，对 vllm/v1/worker/gpu/ 零侵入
  ```
- **确立边界**：高层模块化取代侵入式细粒度 Hook；简单类注入取代字符串注册表；不兼容 Triton 的硬件独立实现、严禁污染 GPU 主干。

---

#### Case 12：`#53781` (`CHANGES_REQUESTED`) + `#38390` (+ `#69701`) — `ActiveKVConnector` 契约保卫战与 `ECConnector` 诞生

- **元信息**：`#53781` Author `@MatthewBonanni`, Rev `@NickLucche`, `@LucasWilkinson`（**`CHANGES_REQUESTED`**）, `@njhill`（`d43bb2f37f`）；`#38390` Author `@yewentao256`, Rev `@njhill`, `@WoosukKwon`（`4f819f801b`）
- **维护者 Verbatim 原话**：
  - `@NickLucche`（`#53781`, Review 正文）：
    > "@MatthewBonanni first review from my side, my current feeling is that the HiSparse connector currently bypasses the connector contract instead of implementing it. It is auto-injected, exposes custom hooks (apply_scheduler_output, finish_forward, set_request_state_indices, etc.) to ActiveKVConnector (which I would like to maintain connector-agnostic); ... Importantly it should also use pre-defined comm pipes for core->scheduler->worker handover of data (`build_connector_meta` being the primary)"
  - `@LucasWilkinson`（`#53781`, **`CHANGES_REQUESTED`**）：
    > "it seems like we migrating MRV2 to use `SlotMappingMode`, this seems like a refactor unrelated to this PR. Can we undo this?"
    > "why do we need an enum? is a boolean flag insufficient?"
    > "this feels like a bit of slop, are all these checks necessary ?"
  - `@njhill`（`#38390`, `model_runner.py:1388`）：
    > "I feel this could be simplified since all this config is known ahead of time. Perhaps we can add a MRV2-specific `ec_connector.py` utils class which returns a context manager factory method based on this config, so that here we only need to do something like:
    > `with self.ec_connector.maybe_get_output(scheduler_output) as ec_connector_output:`
    > The default ec_connector impl can be a no-op one, similar to what we do with kv connectors in this class.
    > We could then also avoid the mixin (it's fine to duplicate the mixin logic there, since we can deprecate the mixin class along with MRV1) which I think we've generally tried to avoid for MRV2 (I know there is still one for LoRA)."
- **中文解读**：`#53781` 强硬回绝将 `HiSparseWorker`/`HiSparseConnector` 特化绑定进 `ActiveKVConnector` 绕过 `build_connector_metadata`，并打回夹带的无关 `SlotMappingMode` 枚举重构与冗余防御校验；`#38390` 则确立了“启动期配置吸收 + No-Op 空对象上下文管理器 + 宁可独立重写也不背负 V1 Mixin 债”的黄金范式（近期 `#69701` 中外部审查者 `@paolo-perrone` 与 `@njhill` 又进一步将同步加载失败按 `taker` 严格隔离，守护异步步序因果一致性）。
- **Before vs After 对照**：
  ```python
  # BEFORE (#53781 kv_connector.py & #38390 model_runner.py 评审前)
  if self.hisparse_connector is not None:
      self.hisparse_connector.apply_scheduler_output(scheduler_output)   # 破坏连接器无关性!
  with self.maybe_get_ec_connector_output(scheduler_output, encoder_cache=..., enabled=..., save_new_caches=...):

  # AFTER (#53781 d43bb2f37f & #38390 4f819f801b)
  # 1) ActiveKVConnector 彻底删除 hisparse_* 特化，全部走 build_connector_metadata 标准管道
  # 2) ec_connector.py 提供 No-Op ECConnector + ActiveECConnector，主循环仅留一行:
  with self.ec_connector.maybe_get_output(scheduler_output) as ec_connector_output:
      inputs_embeds = self.model_state.get_mm_embeddings(...)
  ```
- **确立边界**：`ActiveKVConnector` 必须 100% 连接器无关；初始化吸收静态配置 + 运行期 No-Op 多态；大 PR 严禁夹带无关重构或冗余枚举。

---

#### Case 13：`#35350`/`#35621` + `#35520` + `#48791`/`#49331` — `ModelState` 多态确立与 `MambaHybrid`/`EncoderOnly` 零污染隔离

- **元信息**：`#35350`/`#35621` Author `@WoosukKwon`, Rev `@njhill`（`c66aa48e99`/`e3eb146f7a`）；`#35520` Author `@izhuhaoran`, Rev `@WoosukKwon`（`7a08b34fbf`）；`#48791`/`#49331` Author `@taneem-ibrahim`/`@njhill`, Rev `@njhill`, `@LucasWilkinson`（`43eaefba5a`/`fdaa0d9e59`）
- **维护者 Verbatim 原话**：
  - `@njhill`（`#35350` & `#35621`）：
    > "Just an idea: Instead of `set_model`, could have model in the `ModelState` constructor and construct it here rather than in model runner constructor. So then init of `ModelState` itself is more atomic/complete."
    > "I think it might be better to have the interface be named `ModelState`, and this class something like `DefaultModelState`. WDYT?"
  - `@WoosukKwon`（`#35520`, 评论于 `default.py`）：
    > "Given that linear attention models will need special handling in several aspects, I think it's good to have their own state."
  - `@njhill`（`#48791`, Review 正文）与 `@LucasWilkinson`（`pooling_runner.py`）：
    > "Thanks @taneem-ibrahim! From a MRV2 perspective, we ideally would like to isolate the pooling-specific parts as much as possible to minimize changes to common/non-pooling files/paths."
    > "I think this should this be pinned memory? to make the copy truly async"
- **中文解读**：这组 PR 完整塑形了 `model_states/` 的边界哲学：`load_model()` 后原子构造 `ModelState`；抽象基类定名 `ModelState` + 默认实现 `DefaultModelState`；无论是线性注意力（`MambaHybridModelState` + `ModelSpecificAttnMetadata`）还是无 KV 双向编码器（`EncoderOnlyModelState`），都必须拆成独立子类，做到 `DefaultModelState` 与通用 `attn_utils.py` **零特化分支污染**，同时在 `PoolingRunner` 强制 `pin_memory` 并消除无谓 D2H 往返。
- **Before vs After 对照**：
  ```python
  # BEFORE (#35350 / #35520 / #48791 评审前)
  self.model_state.set_model(self.model)               # 两阶段初始化
  def prepare_mamba_hybrid_metadata(...): ...          # Mamba 专属函数污染 attn_utils.py
  prompt_token_ids_cpu = torch.zeros((num_reqs, max_len), dtype=torch.int64)  # 未 pinned!

  # AFTER (e3eb146f7a / 7a08b34fbf / fdaa0d9e59 / 43eaefba5a)
  class ModelState(ABC): ...
  class DefaultModelState(ModelState): ...
  class MambaHybridModelState(DefaultModelState): ...  # 通过 ModelSpecificAttnMetadata 注入
  class EncoderOnlyModelState(DefaultModelState): ...  # default.py 零改动!
  prompt_token_ids_cpu = torch.zeros(..., pin_memory=PIN_MEMORY and device.type != "cpu")
  ```
- **确立边界**：原子构造取代两阶段初始化；模型家族差异必须下沉独立 `ModelState` 子类，绝不污染 `DefaultModelState` 或 `attn_utils.py`。

---

#### Case 14：`#42963` (+ `#46975` & `#47172` & `#63373`) — 先审必要性（Deprecation-First），再按第一性原理以 UVA 指针表重构

- **元信息**：`#42963` Author `@gcanlin`, Rev/Rework `@njhill`（`455edc022b`）；`#46975` Author `@njhill`, Rev `@WoosukKwon`（`8ad4a01825`）；Issue `#47172` & PR `#63373`（`aac1b2a4f3`）
- **维护者 Verbatim 原话**：
  - `@njhill`（`#42963`, Review 正文）：
    > "Thanks @gcanlin
    >
    > But are we sure we want to support this in MRV2? We should not just port over everything blindly, we would like to deprecate as much as possible."
  - `@njhill`（Issue `#47172`，拒绝将 V1 shared-prefix cascade attention 移植到 MRV2）：
    > "@NolenLiang you could raise it in the `#sig-core` slack channel, but generally I think we had decided that this was not worth the complexity."
  - `@WoosukKwon`（PR `#63373` 描述）：
    > "Features that only worked on MRV1 are dropped rather than ported."
- **中文解读**：MRV2 绝不是 V1 的 1:1 搬运。面对 `--enable-prompt-embeds`，`@njhill` 先叫停盲目移植、确认真实生产依赖后，亲手把 V1 风格的 Python 逐请求覆盖循环重构为独立 `PromptEmbedsState`（`add_request` 离线拷贝 + UVA 指针表 + 单次 Triton kernel），并在 `ModelState` 加上 `supports_prompt_embeds` 显式门禁；次日 `#46975` 也立即删掉刚混入 `GPUModelRunner` 的 UnlimitedOCR 专属缓冲，改为直接复用 `req_states.prompt_len.gpu[idx_mapping]`。
- **Before vs After 对照**：
  ```python
  # BEFORE (#42963 评审前 — default.py 塞入 dict + Python 循环逐请求覆盖)
  if self.supports_prompt_embeds:
      self.prompt_embeds: dict[int, torch.Tensor] = {}
      # 每步循环: prompt_embeds = self.prompt_embeds.get(int(req_index))

  # AFTER (#42963 455edc022b — 独立 model_states/prompt_embeds.py)
  class PromptEmbedsState:
      # add_request 一次性 H2D + embeds_ptrs / mask_ptrs / embeds_lens (UvaBackedTensor)
      # 热路径单次 _apply_prompt_embeds_kernel 零循环覆盖，init_model_state 检查 cls.supports_prompt_embeds
  ```
- **确立边界**：先评估去留再按 V2 第一性原理重写；严禁把 V1 Python 逐请求循环搬进热路径；以 `ClassVar` 声明能力并启动快速失败。

---

#### Case 15：`#63205` + `#68798` — `SpeculatorConfig` 能力声明体系与抽象防泄漏

- **元信息**：Author `@njhill` | Reviewers `@benchislett`, `@TheEpicDolphin` | **MERGED**（`42379a4c24` / `56762eb614`）
- **维护者 Verbatim 原话**：
  - `@benchislett`（`#63205`, 评论于 `supports_draft_lm_head_quantization`）：
    > "why does this need to be visible outside the speculator? in general I'm a bit concerned that we're leaking abstractions here. Surely the speculator class itself should be able to encapsulate the quantization of its own LM head?"
  - `@benchislett`（`#63205`, 评论于 `supports_parallel_drafting`）：
    > "AFAIK V2 model runner fundamentally splits parallel and autoregressive speculators, unlike V1 MR which can have a single speculator support both modes.
    >
    > 1. Why do we need to have this be a flag at all?
    > 2. Should we have this be more declarative (e.g. \"does_parallel_drafting\")? Or maybe a getter method so we can return whether (under the current config) we _will or will not do parallel drafting_?"
  - `@TheEpicDolphin`（`#68798`, 评论于 `sparse_swa.py`）：
    > "Could checking that it's a parallel drafter be too lenient? The builder might not support other parallel drafter types, like DFlash/DFly"
- **中文解读**：彻底清除 `model_runner.py` 与 scheduler 中遍布的 `use_dspark()`/`use_ngram()`/`method in (...)` 硬编码判断，建立 Import-Light 的 `SpeculatorConfig` 能力声明体系；评审中 `@benchislett` 逐项剥离泄漏草稿器内部实现的字段，`@TheEpicDolphin` 则把过宽的“是否并行”收紧为语义精确的 `projects_context_kv`。
- **Before vs After 对照**：
  ```python
  # BEFORE (#63205 合入前 — model_runner.py 硬编码具体算法名)
  self._draft_workspace_lane = int(self.speculative_config is not None and self.speculative_config.use_dspark())
  use_dense_all_token_ids = self.speculative_config is not None and self.speculative_config.use_ngram()

  # AFTER (#63205 42379a4c24 + #68798 56762eb614 — 能力声明取代方法身份判断)
  self._draft_workspace_lane = int(self.speculative_config is not None and self.speculative_config.uses_separate_workspace_lane)
  use_dense_all_token_ids = self.speculative_config is not None and self.speculative_config.speculator_config.prefer_dense_token_history
  ```
- **确立边界**：Capability over Identity（外部仅查语义能力属性）；最小公开暴露面（内部量化与实现细节留在草稿器内部）。

---

#### Case 16：`#35461` (`CHANGES_REQUESTED`) + `#43091`/`#60989` (`CHANGES_REQUESTED`) — 组合替代伪继承、核内 `idx_mapping` 与兄弟基类

- **元信息**：`#35461` Author `@TheEpicDolphin`, Rev `@WoosukKwon`（**`CHANGES_REQUESTED`**, `c77181e534`）；`#43091`/`#60989` Author `@wxsIcey`, Rev `@benchislett`/`@TheEpicDolphin`（**`CHANGES_REQUESTED`**, `ef42093a36`/`f352490fc0`）
- **维护者 Verbatim 原话**：
  - `@WoosukKwon`（`#35461`, **`CHANGES_REQUESTED`**）：
    > "Actually, I don't think inheritance here is a great idea. Can we keep `Sampler` and `RejectionSampler` separated (and let `RejectionSampler` call `sampler.apply_sampling_params`) for better clarity?"
    > "We shouldn't directly gather `draft_logits` because the tensor is big. Please use `idx_mapping` inside the Triton kernel to get corresponding rows."
    > "Can we keep the kernel launcher as a standalone (non-class-instance) method? I think that will ease testing, since we don't need to instantiate `RejectionSampler` to call this method."
  - `@TheEpicDolphin`（`#60989`, **`CHANGES_REQUESTED`**）：
    > "Now that the cudagraph support has been added, i see opportunities for code sharing between `TargetDependentARSpeculator` and `StandaloneARSpeculator`. But rather than having the latter derive from the former, I think they should both be siblings deriving from the same base class. We can call the base class `AutoRegressiveSpeculator`. The hierarchy would look like:
    > ```
    > DraftModelSpeculator
    > └── AutoRegressiveSpeculator          (new)
    >     ├── TargetDependentARSpeculator   (Eagle / MTP / Gemma4)
    >     └── StandaloneARSpeculator
    > ```"
- **中文解读**：两场 `CHANGES_REQUESTED` 确立了 MRV2 面向对象的三条准绳：① `RejectionSampler` *has-a* `Sampler`（组合）而非 *is-a* `Sampler`（继承），词表级 `draft_logits` 禁外部拷贝、核内用 `idx_mapping` 间接寻址，Triton launcher 抽为无状态模块级函数以便脱离 Runner 独立单测；② `StandaloneAR` 绝不为了复用 CUDA Graph 而错误继承带有目标 `hidden_states` 语义的 `TargetDependentAR`，而是抽出正交模板基类 `AutoRegressiveSpeculator` 让二者作为兄弟子类演进。
- **Before vs After 对照**：
  ```python
  # BEFORE (#35461 & #60989 评审前)
  class RejectionSampler(Sampler): ...                             # 继承耦合
  self.sampler(logits, input_batch, req_states.draft_logits[idx])  # 核外 Gather 巨型词表张量!
  class StandaloneARSpeculator(TargetDependentARSpeculator): ...   # 语义错位继承!

  # AFTER (c77181e534 & f352490fc0)
  self.rejection_sampler = RejectionSampler(self.sampler, ...)     # 组合复用 apply_sampling_params + 独立 launcher
  class AutoRegressiveSpeculator(DraftModelSpeculator): ...        # 兄弟抽象基类 (+658 / -545)
  ```
- **确立边界**：组合优于伪继承；词表维大张量禁外部 gather；纯函数式 Triton launcher；共享控制流抽取正交兄弟基类。

---

#### Case 17：`#40704` (`CHANGES_REQUESTED`) + `#46849`/`#58784` (`CHANGES_REQUESTED`) — 动态逻辑优先 Triton、删多余开关与禁污染 `RequestState`

- **元信息**：`#40704` Author `@PatchouliTIS`, Rev `@TheEpicDolphin`（**`CHANGES_REQUESTED`**）/`@WoosukKwon`/`@njhill`（`819852df6b`）；`#46849` Author `@yiz-liu`, Rev `@TheEpicDolphin`（**`CHANGES_REQUESTED`**, `a311916a29`）；`#58784` Author `@zixi-qi`, Rev `@njhill`（**`CHANGES_REQUESTED`**, `fedbc3b564`）
- **维护者 Verbatim 原话**：
  - `@WoosukKwon`（`#40704`, 即使作者贴出 `torch.compile` 基准后依然坚持 Triton）：
    > "@PatchouliTIS I actually still think this logic should be written in Triton, instead of PyTorch (and rely on torch compile). I think the logic is inherently dynamic and can be more compactly expressed with Triton. Vectorizing it with PyTorch makes it difficult to follow, and thus hurt maintenance."
  - `@TheEpicDolphin`（`#46849`, **`CHANGES_REQUESTED`**）：
    > "Why do we need a flag to disable this functionality? Are there situations where the fused graph is less performant than unfused? If not, then I think we can skip adding a flag."
  - `@njhill`（`#58784`, **`CHANGES_REQUESTED`**）：
    > "I don't think we need the new field in `RequestState`?"
    > "And maybe it would be better to use a triton kernel, we're trying to avoid using pytorch for this stuff in mrv2: https://github.com/njhill/vllm/commit/869894aac47f36d2e73caf2f9aac73bfd38303cc"
- **中文解读**：清晰揭示 MRV2 为何执着于 Triton——不只是省 launch 开销，更因为动态序列扫描/占位掩码用 Triton 逐 program 表达远比扭曲的 PyTorch `flip`/`where`/`masked_fill_` 清晰易维护；同时反对为总更优的图融合暴露多余配置开关，反对向核心 `RequestState` 塞入可由已有 `prefill_len` 推导的冗余状态字段。
- **Before vs After 对照**：
  ```python
  # BEFORE (#58784 评审前 — 污染 RequestState + 隐式 sync + PyTorch 掩码)
  self.has_proposed_drafts[req_idx] = False
  draft_sampled.masked_fill_(~self.sampler.req_states.has_proposed_drafts[expanded_idx_mapping] & (local_pos > 0), -1)

  # AFTER (#58784 fedbc3b564 — states.py 零改动! 单一融合 Triton _gather_draft_sampled_kernel)
  is_placeholder = (local_pos > 0) & (pos - local_pos < prefill_len)
  token_id = tl.where(is_placeholder, -1, token_id)
  ```
- **确立边界**：动态索引/扫描/过滤优先原生 Triton；禁止向 `RequestState` 塞可推导冗余字段；用后端能力属性替代多余用户开关。

---

#### Case 18：`#56497` + `#49577` + `#46727` — `LogitsProcessor` 极简插件契约、零数据依赖 Sync 与禁用零分配

- **元信息**：`#56497` Author `@sawsa307`, Rev `@njhill`（`5302d1fe40`）；`#49577` Author `@vx120`, Rev `@WoosukKwon`/`@njhill`（`50ba4bc6b2`）；`#46727` Author `@chaunceyjiang`, Rev `@njhill`（`72c0d67657`）
- **维护者 Verbatim 原话**：
  - `@njhill`（`#56497`, 限制插件视图与践行 YAGNI）：
    > "It would be good to have a short comment for all of these, without referring to `RequestState`."
    > "I think we'll _probably_ also want a `remove_request` here, but fine/better to omit it for now since it will be trivial to add as a follow-on when we are sure."
  - `@WoosukKwon`（`#49577`, 针对 `sample/output.py` 中布尔索引 + `.nonzero()`）：
    > "This causes GPU-CPU sync. Maybe you can use Triton to avoid that!"
  - `@njhill`（`#46727`, `sample/thinking_budget.py`）：
    > "Do this earlier and then don't create the tensors/arrays in not-enabled case"
- **中文解读**：`#56497` 将内置处理器与外部插件统一到同一个 Import-Light `LogitsProcessor` 接口（Eat Your Own Dogfood），只暴露冻结只读窄视图 `LogitsProcRequestState`，拒绝投机性空钩子；`#49577` 严打因数据依赖输出形状引发 `cudaStreamSynchronize` 的 `.nonzero()`，改写为定长位打包 Triton 核；`#46727` 把“未启用即提前 return 零分配”及增量扫描作为硬门槛。
- **Before vs After 对照**：
  ```python
  # BEFORE (#49577 & #46727 评审前)
  keep = torch.isfinite(logits)[num_sampled_tokens.bool()]  # 数据依赖形状 -> GPU-CPU sync!
  token_ids = keep.flatten().nonzero(as_tuple=True)[0]      # GPU-CPU sync!
  self.thinking_token_budget = UvaBackedTensor(...)         # 禁用态也提前分配!

  # AFTER (50ba4bc6b2 & 72c0d67657 & 5302d1fe40)
  # 1) _pack_sampling_mask_kernel 写入定长 [B, cdiv(V, 8)] uint8 bitmask，零同步
  # 2) ThinkingBudgetState 先判 if not self.enabled: return，零显存/UVA 分配
  # 3) logits_processor/interface.py 严格 import-light (torch/numpy 仅在 TYPE_CHECKING)
  ```
- **确立边界**：热路径禁任何数据依赖形状 PyTorch 算子；可选特性禁用零分配；跨进程共享插件接口严守 Import-Light 与 YAGNI。

---

#### Case 19：`#36817` + `#36159`/`#48014` + `#33062`/`#35536` — 常见路径早退、数学共性合一、目录边界与预计算查表

- **元信息**：`#36817` Author `@santiramos27`, Rev `@njhill`/`@WoosukKwon`（`3ed46f374b`）；`#36159`/`#48014` Author `@yewentao256`/`@njhill`, Rev `@DarkLight1337`/`@njhill`（`7279374f91`/`a5d19cbb95`）；`#33062`/`#35536` Author `@WoosukKwon`/`@jeejeelee`, Rev `@WoosukKwon`/`@njhill`（`a9b53dd435`/`eacff17c8d`）
- **维护者 Verbatim 原话**：
  - `@WoosukKwon` & `@njhill`（`#36817`, 统一 M-RoPE / XD-RoPE 为 `RopeState`）：
    > "+1. I intentionally put the early exit for the common case at the top. It'd be nice to keep it!"
    > "Looking at the code now ... it would simplify things to have a shared `RopeState` interface with `init_prefill_positions`, `prepare_positions` and `get_positions(num_tokens)` methods"
  - `@DarkLight1337`（`#36159`, 拒绝 `extra_kwargs` 魔法字符串）：
    > "I feel that we should just add a `LateInteractionParams` as a sub-config to `PoolingParams`, as accessing hard-coded keys in something as generic as `extra_kwargs` feels a bit hacky."
  - `@WoosukKwon`（`#35536`, 强制显式传参 & 预计算查表）：
    > "nit: Can we remove the default value (`0`) for `num_active_loras` across all functions? I think requiring it to be passed explicitly would make the call sites clearer, and it looks like all functions are already called with an explicit `num_active_loras` argument anyway."
    > "This looks a bit inefficient and verbose to me. Why don't we pre-compute the dispatch mapping like how we handle `num_tokens`?"
- **中文解读**：集中体现 MRV2 极致的微观工程品味：① 1D RoPE/无 LoRA 等最常见路径必须在函数最顶部早退；② M-RoPE 与 XD-RoPE 按数学参数 `(num_dims, has_delta)` 统一为单一 `mm/rope.py`；③ 跨 runner 公共组件（`LateInteractionRunner`）须物理移出 `vllm/v1/worker/gpu/` 子树（`#48014`）并用强类型 `LateInteractionParams` 取代 `extra_kwargs` 魔法键；④ 删去 `num_active_loras = 0` 默认参数，且将运行时分派预计算为 O(1) `_lora_dispatch_map`。
- **Before vs After 对照**：
  ```python
  # BEFORE (#36817 / #35536 评审前)
  # 复制整套 mm/xdrope_utils.py (128 行)；def _is_compatible(..., num_active_loras: int = 0)
  # 每步动态 resolve_effective_num_active_loras(...)

  # AFTER (3ed46f374b & eacff17c8d)
  # mm/rope.py 单一 RopeState + DefaultModelState.prepare_inputs 顶层早退 `if self.rope_state is None: return {}`
  # cudagraph_utils.py 强制显式 `num_active_loras: int` + 构造期预计算 `self._lora_dispatch_map`
  ```
- **确立边界**：常见路径顶层早退；按行为共性合一禁复制粘贴；目录边界即架构边界；启动期预计算替代热路径分支。

---

#### Case 20：`#33059` (`CHANGES_REQUESTED`) / `#52477` / `#54442` / `#64531` (`CHANGES_REQUESTED`) — `StructuredOutputs` 跨流安全与 GPU 真相源四部曲

- **元信息**：`#33059` Author `@WoosukKwon`, Rev `@njhill`（**`CHANGES_REQUESTED`**, `46ec6d71c7`）；`#52477` Author `@LucasWilkinson`, Rev `@sfeng33`（`6540d5c8f8`）；`#54442` Author `@ArcheyChen`, Rev `@yewentao256`（`34c458d27f`）；`#64531` Author `@yzong-rh`, Rev `@njhill`（**`CHANGES_REQUESTED`**, `c07d58dc82`）
- **维护者 Verbatim 原话**：
  - `@njhill`（`#33059`, **`CHANGES_REQUESTED`** —— 即便作者是 `@WoosukKwon` 本人同样铁面拦截跨流生命周期隐患）：
    > "@WoosukKwon I don't think this is safe as written currently because the bitmask GPU tensor is allocated on the secondary stream and used on the main stream.
    >
    > I think we just need to add this after calling the kernel:
    > ```python
    > self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))
    > ```"
  - `@yewentao256`（`#54442`）：
    > "Could we move this func to other files? We want to make model runner.py as simple as possible"
  - `@sfeng33`（`#52477`, 净删 86 行代码）：
    > "Thanks for the work, removing the CPU-side mapping and letting the GPU logit counts decide which mask rows apply makes this path much simpler and safer. LGTM."
  - `@njhill`（`#64531`, **`CHANGES_REQUESTED`**）：
    > "I have pushed some proposed simplification here: https://github.com/njhill/vllm/commit/5f2859570924c945c9f151f2621d2f5672474e47
    >
    > We want to avoid calling `synchronize()` on the main worker thread."
- **中文解读**：四部曲完整刻画了结构化输出在 MRV2 的演化闭环：`#33059` 建立预分配静态缓冲 + 双侧 `wait_stream` 对称流安全协议；`#54442` 将辅助函数请出 `model_runner.py`；`#52477` 删掉脆弱的 CPU 变长 `_build_grammar_mapping`，改为固定 stride + 核内读 GPU `cu_num_logits` 天然兼容自适应验证；`#64531` 拦截主 Worker 线程调用 `synchronize()`，改为 `DraftTokensHandler` 按需延迟同步 + `record_stream`。
- **Before vs After 对照**：
  ```python
  # BEFORE (#33059 & #52477 评审前)
  with torch.cuda.stream(self.copy_stream):
      logits_indices = logits_indices.to(device=self.device, non_blocking=True)  # 副流临时分配 + 无尾部 wait_stream!
  def _build_grammar_mapping(req_ids, grammar_req_ids, cu_num_logits_np, ...): ...  # 易过期的 CPU 变长映射!

  # AFTER (46ec6d71c7 + 6540d5c8f8 + c07d58dc82 — structured_outputs.py)
  current_stream.wait_stream(self.copy_stream)
  _apply_grammar_bitmask_kernel[grid](..., input_batch.cu_num_logits, ..., MASK_STRIDE=self.mask_stride)
  self.copy_stream.wait_stream(current_stream)
  # 核内以 GPU cu_num_logits 为唯一真相源: position_is_active = position_idx < num_req_logits
  ```
- **确立边界**：副流操作必须写入静态预分配缓冲（或配 `record_stream`）并双向 `wait_stream`；绝不在主 worker 线程 `synchronize()`；动态步长以 GPU 张量为唯一真相源。

---

## 五、维护者核心设计理念体系与“架构红线”总纲

### 5.1 经代码架构与 PR 检视双重验证的十大设计理念与不可触碰红线

ModelRunner V2 能在 12 个月内吸纳全部生产级并行、混合模型、投机解码与分离式架构特性，却将 [model_runner.py](../vllm/vllm/v1/worker/gpu/model_runner.py) 牢牢钉在 2,684 行而未重蹈 V1 7,285 行腐化覆辙，本质上是以下 **10 条架构红线** 在日常 Code Review 中被持续强力执行的结果：

| # | 设计理念 | 不可触碰的架构红线（触发 `CHANGES_REQUESTED`） | 实证 PR 证据索引 |
| :-: | :--- | :--- | :--- |
| **R1** | **极薄 `model_runner.py` 编排器与反文件蔓延** | 严禁把特性私有字段、辅助方法、缓存字典甚至长篇解释性注释塞入 `GPUModelRunner`；亦禁为单一小功能另起零散文件（跨组件辅助应写为所属 `*_utils.py` 模块级函数）。 | `#32771`, `#35350`, `#38390`, `#40704`, `#46975`, `#50721`, `#50945`, `#53934`, `#54442`, `#59981` |
| **R2** | **热路径绝对零隐式 / 无条件 CPU-GPU 同步** | 严禁在 `execute_model` / `sample_tokens` 热路径出现标量 GPU 索引赋值（`t[i] = v`）、数据依赖形状算子（`.nonzero()`、布尔掩码索引）、未 `pin_memory` 异步拷贝、共享路径无条件访问 `seq_lens_cpu` 或主 Worker 线程 `synchronize()`。 | `#32083`, `#37028`, `#39833`, `#48791`, `#49577`, `#58784`, `#64531` |
| **R3** | **跨流生命周期安全与流职责单一性** | `output_copy_stream` 严禁发射任何计算 kernel（哪怕极小的 `.any()`）；副流 H2D/D2H 必须使用预分配静态缓冲（或配 `record_stream`）+ 对称双向 `wait_stream`；异步输出必须保活源张量并锚定步序因果（`taker`）。 | `#25266`, `#33059`, `#42187`, `#59981`, `#64531`, `#69701` |
| **R4** | **CUDA Graph 一等公民与前向输入显式可见** | CG 模式与 padding 必须在 Attention Metadata 准备前通过 `BatchExecutionDescriptor` 决断；进入 `self.model(...)` 的核心输入张量必须在 `model_runner.py` 显式可见，严禁打包进隐藏内存地址语义的黑盒封装对象。 | `#25266`, `#33960`, `#35959`, `#46849`, `#53515` |
| **R5** | **组合 + No-Op + 装饰器 + 兄弟基类取代伪继承** | 严禁为 `GPUModelRunner` 新增 `*Mixin` 继承；严禁 `RejectionSampler(Sampler)` 或 `StandaloneAR(TargetDependentAR)` 式语义错位继承——优先组合、`NO_OP_*` 空对象、`@step_eplb_after` 装饰器或抽取正交兄弟基类。 | `#32742`, `#35461`, `#37488`, `#38390`, `#60989` |
| **R6** | **多态封装与能力声明取代硬编码身份分支** | 严禁在 `model_runner.py`、`DefaultModelState`、`attn_utils.py` 或 `ActiveKVConnector` 中写 `if is_mamba` / `if method == "dspark"` / `if is_hisparse` 分支；模型差异归独立 `ModelState` 子类，草稿差异归 `SpeculatorConfig` 能力属性，连接器严守 `build_connector_metadata` 标准管道。 | `#35520`, `#49331`, `#53781`, `#63205`, `#68798` |
| **R7** | **GPU 真相源、核内 `idx_mapping` 与 Triton 原生表达** | 严禁核外 gather 词表级大张量（如 `draft_logits`）；严禁在 CPU 猜测 GPU 动态裁剪后的变长索引；动态扫描/索引/掩码逻辑优先写原生 Triton kernel（且 launcher 为独立无状态函数便于单测）而非扭曲的 PyTorch 向量化。 | `#35461`, `#40704`, `#42963`, `#52477`, `#58784` |
| **R8** | **GPU-Native / Zero GPU Burden 与高层克制可插拔** | 严禁在 `GPUModelRunner` 热路径插入细粒度 Layer-3 pre/post hooks 或重型字符串 DI 注册表；严禁非 Triton / CPU 后端子类化继承 `GPUModelRunner` 拖累 GPU 演进；低频/小众硬件特性对默认 GPU 路径必须零侵入。 | `#33960`, `#50066`, RFC `#51212`, `#59981`, `#61995`, `#48014` |
| **R9** | **显式契约、窄接口、最小权限与 Import-Light 边界** | 严禁依赖隐式线程全局配置（`get_current_vllm_config_or_none`）；严禁在涉及内存布局/padding/关键语义的参数上藏静默默认值；只需 `ParallelConfig` 就不传 `VllmConfig`；前端共享配置/插件接口（`SpeculatorConfig`、`logits_processor`）严守 Import-Light 与只读窄视图，拒绝 `getattr` 与 `extra_kwargs` 魔法键。 | `#32771`, `#35536`, `#35959`, `#36159`, `#38831`, `#42187`, `#50945`, `#51718`, `#56497`, `#61452` |
| **R10** | **先审必要性（Deprecation-First）、常见路径优先与反过度工程** | 严禁盲目搬运 V1 长尾特性或大 PR 夹带无关重构/冗余枚举/“Slop”校验；可选特性未启用即提前 `return` 零分配；纯文本/1D RoPE/无 LoRA 等常见路径必须在顶层早退；能原地兼容增强就不造平行类，简单性压倒 Decode 退化的局部微优化。 | `#32083`, `#35564`, `#35819`, `#36817`, `#38831`, `#42963`, `#46727`, `#46849`, `#47172`, `#53781`, `#55819`, `#63373` |

---

### 5.2 MRV2 贡献者 PR 准入自查清单（Admission Checklist）

在向 `vllm/v1/worker/gpu/` 提交任何功能或性能优化 PR 前，请逐项核验以下 10 条门禁（任意一条未满足都极易触发核心维护者的 `CHANGES_REQUESTED`）：

- [ ] **必要性与作用域纪律**：若移植 V1 特性，是否已从 MRV2 第一性原理重新设计而非照搬？单 PR 是否只做一件事、未夹带无关重构或正交核心接口变更（核心 Diff 控制在精简可审规模内）？
- [ ] **`model_runner.py` 增量最小化**：新增逻辑、状态字段与解释性注释是否全部下沉至 `model_states/`、`spec_decode/`、`sample/`、`mm/`、`pool/` 或对应 `*_utils.py`？未新增 Mixin 继承，未在主循环引入 `model_type`/`method` 字符串分支？
- [ ] **不污染核心数据结构**：未向 `RequestState` 添加可由 `prefill_len`/`pos`/`cu_num_logits` 推导的冗余张量？未向 `InputBuffers`、`DefaultModelState`、`attn_utils.py` 或 `ActiveKVConnector` 塞入特性私有字段或特判分支？
- [ ] **零同步热路径验证**：热路径完全避免标量 GPU 赋值、`.item()`、`.nonzero()`、动态布尔索引、未 `pin_memory` 异步拷贝、无条件访问 `seq_lens_cpu` 与主线程 `synchronize()`，且通过 warmup 后 `@with_gpu_sync_check` 全程零告警？
- [ ] **跨流与 CUDA Graph 地址安全**：副流拷贝仅写预分配静态缓冲（或配 `record_stream`）且维护对称 `wait_stream`；`output_copy_stream` 不含任何计算核；进入 `self.model(...)` 的核心输入张量显式可见且地址恒定？
- [ ] **Triton 原生与独立可测**：动态索引、掩码打包、扫描或跨请求状态更新是否融合为原生 Triton kernel（避免零碎 PyTorch 算子），且将 Python launcher 保持为无状态模块级函数并配备单元测试？
- [ ] **核内间接寻址与大张量显存控制**：词表级张量（`logits`/`draft_logits`）是否通过 `idx_mapping` 在核内寻址、未做外部拷贝 gather，且无全词表 `[B, V]` 临时中间张量物化？
- [ ] **Pay-for-What-You-Use 与常见路径早退**：特性关闭时是否在初始化入口提前 `return` 零显存/UVA 分配？纯文本、1D RoPE、无 LoRA、非 PP 等常见路径是否在函数顶部短路早退，启动期能否预计算查表取代每步计算？
- [ ] **显式契约与 Import-Light 边界**：关键布局/padding 参数是否移除隐式默认值强制调用方显式传参？配置/插件入口（`config.py`、`logits_processor/`）是否无顶层 `torch`/`triton` 导入？是否以强类型/能力属性取代多余用户布尔开关、`getattr` 与 `extra_kwargs` 魔法字符串？
- [ ] **多并行维度与清理闭环**：已校验与 PP（非首/非末 rank 裁剪、`-1` 哨兵行）、DP（`DPSyncState` 全 rank 一致）、PCP（不在局部批采样）与 `shutdown()` 资源释放的兼容性；若为性能优化 PR，已附可复现基准命令与端到端 profiler 数据？

---

### 附录：配套工程守则 Skill 与调研口径

如需在日常方案设计、开发实现与 PR 检视中按模块渐进式查阅浓缩后的能力边界、正反编码范式与门禁清单，请直接使用工作区配套 Skill：

- **渐进式工程守则 Skill 入口**：[SKILL.md](../.agents/skills/vllm-modelrunner-v2/SKILL.md)（含 9 份按需加载的领域/范式/门禁参考文档，位于 [`.agents/skills/vllm-modelrunner-v2/references/`](../.agents/skills/vllm-modelrunner-v2/references/)）

本文档基于上游 `vllm` 仓库 `HEAD 926791a3fe` 全量 122 个 `vllm/v1/worker/gpu/` 文件（32,928 LOC）及全部 809 次历史提交、807 个 PR、51 个深度剖析 PR（154 条经逐字核验的维护者英文原话与 Before/After 源码对照）交叉核验整理而成。
