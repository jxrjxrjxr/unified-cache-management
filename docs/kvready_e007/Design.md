# E007 设计与源码阅读：把 D 前缀读取放进 P 的计算窗口

阅读 E007 的目标是理解一个请求如何从“已有前缀在文件中”走到“D 可以开始生成”，以及预取开关改变了其中哪个等待。KV 是注意力计算的键和值；P（Prefill）负责处理输入，D（Decode）负责生成输出。

下面沿请求路径解释分工，再给出修改与 diff 入口；版本和验证范围放在文末。

## 1. 请求进入：调度器为 D 预留真实设备空间

从 [benchmark.py](../../test/kvready_e007/benchmark.py) 的 `make_app` 开始看。LLMPerf（本库的流式推理性能测量客户端）访问这里的聊天接口；代理取出固定 token 输入，先向 D 发送请求，等待四个 D 分片都报告 `allocated`，再向 P 发送相同输入。

接着看 [e007_connector.py](../../ucm/integration/vllm/e007_connector.py) 的 `get_num_new_matched_tokens`。P 调用父类查找已有前缀；D 声明将接收 4096 token 对应的完整块，并返回异步标志。vLLM 把请求置于 `WAITING_FOR_REMOTE_KVS`，意思是“缓冲区已经为远端 KV 预留，请求等待接收完成”。

`update_state_after_alloc` 取得实际设备块编号；`build_connector_meta` 通过原有元数据通道，把块编号、缓存键和前缀长度发给工作进程。D 完成异步接收后的重复调度，沿 `get_num_new_matched_tokens` 的开头分支恢复执行。

## 2. 两端执行：一个开关决定前缀读取时机

继续看 `start_load_kv`。P 先用 UCM 原生 `load_data` 加载前缀，`wait` 确认完成，再报告 `p_start` 并进入模型前向计算。D 在该钩子中启动唯一接收线程 `_receive`，主工作进程继续服务 vLLM 的完成查询。

`_receive` 中的判定是实验的核心：`off` 等待 `p_done`，`on` 等待四个 P 分片的 `p_start`。两条路径随后都执行 `_load`，由实际文件存储把前缀写入 D 已分配的设备地址。`_rank_keys` 与父类相同，0 号分片使用调度端缓存键，其余分片用各自 `RequestHasher` 再生成键。

P 的 `wait_for_save` 先同步计算流，报告 `p_compute_done`，再保存新增 KV。原生 Cache 存储的 `wait` 确认主机缓冲写入；接下来的文件查找确认 Posix 文件提交。配置中的 `cache_load_backend_only: true` 使查找及加载走文件后端，因此文件完成与主机缓存完成各有明确判据。

D 收到 `p_done` 后，确认当前分片所有文件可见，加载剩余 KV 并报告 `ready`。`get_finished` 把接收完成请求交回 vLLM。输入为 4097 token，前 4096 token 来自 P，最后 1 token 由 D 计算，随后生成 32 token。

## 3. 性能记录：测用户等待，同时检查真实加载

回到 `benchmark.py` 的 `run`。每个用例先做一次 2048-token 前缀预置，然后调用库内 `OpenAIChatCompletionsClient.llm_request`。这个调用包含代理、P 计算、D 接收与首个输出，因此 TTFT（首字时延）直接反映用户等待。代理把 D 的 completion 流转换为原 LLMPerf 客户端接收的 chat delta 流，转换逻辑就在 `make_app` 内。

`summarize_case` 要求四个分片的分配、P 计算、前缀加载、文件可见和设备就绪事件齐全，并检查流正常结束及 P/D 首个输出文本一致。所有事件由 Test 进程使用同一个高精度时钟打点。

`early_ranks` 统计在 P 最后一个分片报告 `p_compute_done` 前完成前缀加载的 D 分片数；`wait_ms` 记录 P 响应完成到 D 全部分片就绪的时间。CSV 取五条正式请求的中位数，原始逐请求数据在 `requests.json`，事件在 `events.json`。

## 4. 修改定位：一个主体文件与两个测试文件

以下入口用于查表和 diff 阅读，按主体、现场测试、软件检查顺序展开。

| 文件 / 函数 | 阅读目的 |
|---|---|
| `ucm/integration/vllm/e007_connector.py` / `E007Metadata` | 在原元数据上增加请求上下文和接收信息 |
| 同文件 / `get_num_new_matched_tokens`、`update_state_after_alloc` | 理解前缀命中、异步接收承诺与真实地址分配 |
| 同文件 / `start_load_kv`、`_receive`、`_load` | 找到预取开关和实际加载路径 |
| 同文件 / `wait_for_save`、`get_finished` | 找到计算完成、文件提交和 D 就绪判据 |
| `test/kvready_e007/benchmark.py` / `make_app`、`run` | 看清 LLMPerf → 代理 → P/D 的调用关系 |
| 同文件 / `summarize_case`、`main` | 阅读七列 CSV 与 240 秒时限 |
| `test/kvready_e007/test_e007.py` | 查看四分片顺序检查和真实 HTTP 模拟 |

在仓库根目录按下面的顺序阅读差异：

```bash
git diff 3f748a5 HEAD --stat
git diff 3f748a5 HEAD -- ucm/integration/vllm/e007_connector.py
git diff 3f748a5 HEAD -- test/kvready_e007
```

继承方式、dataclass 元数据、字典保存请求状态、`numpy` 地址数组及存储 `load_data/dump_data/wait` 调用均沿用相邻 `ucm_connector.py`。E007 通过 `kv_connector_module_path` 直接加载，生产模块的既有选择逻辑保持原有行为。

## 附录：代码依据与验证范围

以下来源用于核查接口与模型布局，实际验证记录见 [Validation](Validation.md)。

- 原生路径：`UCMDirectConnector`、`UCMConnectorMetadata`、`RequestHasher`、`KVCacheLayout` 位于相邻的 `ucm_connector.py`；文件查找转发位于 `ucm/store/cache/cc/buffer_manager.h`；Posix 提交位于 `ucm/store/posix/cc/trans_queue.cc`。
- [vLLM v0.26.0 连接器接口](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py) 定义调度元数据、异步接收与完成通知；[调度器](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/v1/core/sched/scheduler.py) 维护远端 KV 等待状态。
- [Qwen2.5-14B-Instruct 配置](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/blob/main/config.json) 给出 48 层、8 个 KV head、40 个 attention head 和 5120 隐藏维度。TP=4 时每分片 2 个 KV head；BF16 下 4096-token KV 约每卡 192 MiB。配置预留每卡 1 GiB KV，主机缓存每工作进程 1 GiB。
- `early_ranks` 是工作进程计算流同步与加载完成事件之间的重叠证据。精确 NPU kernel 时间线需要专门 profiler；HTTP 控制请求的开销同时存在于两组。
- P/D 首个输出文本一致是固定包中的基本校验；完整生成质量和长期性能属于后续评估。库内 LLMPerf 的输出计数按流片段累计，因此 E007 只采用其 TTFT 与完整请求时间。
- genet 私有镜像的实际导入、设备布局和运行结果由用户执行 Runbook 取得。E007 采用单请求、普通文本、同模型、同四卡分片和 eager（直接执行）路径。
