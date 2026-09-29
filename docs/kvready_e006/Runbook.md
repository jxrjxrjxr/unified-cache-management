# E006：用两张卡完成文件存储预取对照

E006 要回答：D 提前恢复已有 KV（注意力计算中可复用的键和值），能为请求节省多少等待时间？P（Prefill）处理提示词，D（Decode）逐 token（模型处理的基本单元）生成。默认 P 使用物理卡 6，D 使用卡 7，各运行一个完整模型；两端通过同一个文件目录交接 KV。

执行分为四步：取得独立代码、完成 CPU（主机处理器）准备、运行一个占卡窗口、读取结果。参数、代码和验证范围放在文末附录。

## 1. 取得 E006 独立代码

在已有容器终端操作。`E006_REUSE` 指向保有共享库以及 vendor/build 依赖源码的实际构建目录，通常是 E004 原目录，`E006_DIR` 为新的工作树，`E006_SESSION` 为新的结果目录。Git 工作树共享仓库对象，各自保留源码和分支状态。

```bash
export E006_REUSE=/home/j00977581/unified-cache-management
export E006_DIR=/home/j00977581/unified-cache-management-e006
export E006_SESSION=/home/j00977581/kvready-e006-01
export E006_PY="$(command -v python)"

bash <<'BASH'
set -euo pipefail
git -C "$E006_REUSE" status --short
git -C "$E006_REUSE" fetch https://github.com/jxrjxrjxr/unified-cache-management.git \
  refs/heads/kvready/e006:refs/remotes/e006-origin/kvready/e006
git -C "$E006_REUSE" worktree add --detach "$E006_DIR" refs/remotes/e006-origin/kvready/e006
git -C "$E006_DIR" log -1 --oneline
BASH
```

后续命令沿用这个终端的变量。每个占卡窗口使用一个新的 `E006_SESSION`，代码目录可以持续复用。

## 2. 在 CPU 阶段完成构建、样本和配置

CPU 阶段依次完成构建、软件检查和配置准备；这些步骤可以安排在卡被其他任务使用时。构建复用已有依赖源码及共享库，E006 的 Cache 缓存库单独编译，以确认文件写入完成后再公布保存成功。

```bash
bash <<'BASH'
set -euo pipefail
cd "$E006_DIR"
"$E006_PY" docs/kvready_e006/build_native.py --existing "$E006_REUSE" --jobs 4
"$E006_PY" -m unittest discover -s test/kvready_e006 -p 'test_*.py' -v
BASH
```

构建先运行 CPU 模拟检查，验证真实 `DumpQueue`（缓存写入队列）等待后端完成、传递后端错误，再编译昇腾 Cache 库。预期看到 `CPU_COMPLETION_OK`、`NATIVE_READY` 和测试 `OK`。若任一步返回错误，保留首条错误与日志，在 CPU 阶段修正后继续。

在同一终端填写资源。TP（张量并行）表示一个模型实例跨卡拆分的方式，脚本从每端卡数生成 TP；以下默认两端均为 TP=1。

```bash
export P_DEVICES=6
export D_DEVICES=7
export P_PORT=8100
export D_PORT=8200
export PROXY_PORT=8300
export P_DIST_PORT=29500
export D_DIST_PORT=29600
export P_HCCL_IF_BASE_PORT=
export D_HCCL_IF_BASE_PORT=
export P_HCCL_HOST_SOCKET_PORT_RANGE=
export D_HCCL_HOST_SOCKET_PORT_RANGE=
export P_HCCL_NPU_SOCKET_PORT_RANGE=
export D_HCCL_NPU_SOCKET_PORT_RANGE=

cd "$E006_DIR"
"$E006_PY" docs/kvready_e006/prepare.py \
  --session "$E006_SESSION" --model /home/models/Qwen3-4B \
  --p-devices "$P_DEVICES" --d-devices "$D_DEVICES" \
  --p-port "$P_PORT" --d-port "$D_PORT" --proxy-port "$PROXY_PORT" \
  --p-dist-port "$P_DIST_PORT" --d-dist-port "$D_DIST_PORT" \
  --p-hccl-if-base-port "$P_HCCL_IF_BASE_PORT" \
  --d-hccl-if-base-port "$D_HCCL_IF_BASE_PORT" \
  --p-hccl-host-socket-port-range "$P_HCCL_HOST_SOCKET_PORT_RANGE" \
  --d-hccl-host-socket-port-range "$D_HCCL_HOST_SOCKET_PORT_RANGE" \
  --p-hccl-npu-socket-port-range "$P_HCCL_NPU_SOCKET_PORT_RANGE" \
  --d-hccl-npu-socket-port-range "$D_HCCL_NPU_SOCKET_PORT_RANGE" \
  --d-prefetch both --npu-budget-s 180 --cleanup-s 15
```

`CONFIG_READY` 表示输入 token、存储预算与服务配置已生成。默认文件目录为 `$E006_SESSION/cache`；需要指定磁盘时，在准备命令增加 `--storage-dir /已有父目录/e006-cache-01`。P/D 共用这个新目录。

`config.json` 是运行时资源配置入口。可以编辑卡号、端口、缓冲容量和预取模式；卡数变化时同时修改 `p_tp`、`d_tp`。生成样本后保留模型、分片布局、会话目录及文件目录的绑定；需要更换这些条件时，用新会话重新准备。

```bash
"$E006_PY" docs/kvready_e006/launch.py p --config "$E006_SESSION/config.json" --show
"$E006_PY" docs/kvready_e006/launch.py d --config "$E006_SESSION/config.json" --show
"$E006_PY" docs/kvready_e006/launch.py proxy --config "$E006_SESSION/config.json" --show
cat "$E006_SESSION/budget.json"
```

三条展示命令给出最终选卡、端口及启动参数。启动器会根据配置重新生成 P/D 的连接地址。预算文件给出权重、KV 与运行时余量，供使用卡之前核对。

## 3. 在一个占卡窗口完成比较

先用 `npu-smi info` 查看所选卡的已有任务及可用内存；结合共享机器的预约安排，确认这两张卡的使用时段。下面第一条命令保存启动前设备信息，第二条启动完整实验。

```bash
npu-smi info | tee "$E006_SESSION/device-before.txt"
"$E006_PY" "$E006_DIR/docs/kvready_e006/run.py" --config "$E006_SESSION/config.json"
```

`SERVICES_READY` 表示 P、D 与代理服务已经就绪。默认 `both` 固定执行 2 条直算参考、4 条预热与 16 条正式请求，并完成 20 条前缀准备；输入均为 4096 token，完整请求输出均为 32 token。正式请求每组 8 条，并发度为 2。

正式输入分为两个四请求集合。第一集合依次运行关闭组、开启组，第二集合依次运行开启组、关闭组。同一集合的两组使用完全相同的输入 token 和采样参数；每组独立准备文件前缀，再向 P/D 请求重置模型本地缓存。后续每个请求均核对两端本地命中为零、外部前缀长度符合计划、前缀加载字节完整，以此确认实际缓存起点。操作系统文件缓存沿用正常状态。

关闭组在 P 生产完成后开始 D 前缀读取；开启组在 P 工作期间按进度协调读取。两组 P 均加载已有前缀，新增 KV 均在文件提交且 D 可读后加载。D 全部设备加载完成后进入生成。

计时从服务启动之前开始，180 秒总预算包含启动、准备、预热、测量与回收。第 165 秒进入统一清理，15 秒留给自己的进程组退出；固定包完成、首个执行错误与 Ctrl+C 也进入同一流程。阶段可共享剩余时间，脚本按完整窗口计时。

需要只运行关闭组时，用 `off` 覆盖配置；运行开启组则将命令中的 `off` 改为 `on`。每个选项使用各自的新会话。

```bash
"$E006_PY" "$E006_DIR/docs/kvready_e006/run.py" --config "$E006_SESSION/config.json" --d-prefetch off
```

单组选项执行该组的 2 条预热和 8 条正式请求，另有 2 条直算参考、10 条前缀准备。单组结果用于检查该配置的机制；成对差值由 `both` 生成。

## 4. 读取四行摘要并交回证据

进程回收后，脚本由 CPU 生成统计和四行摘要。下面是字段示例，其中省略号由实际结果填充。

```text
RUN status=complete stage=complete formal=16 occupancy_s=...
PERF off_ttft_ms=... on_ttft_ms=... paired_gain_ms=...
PREFETCH off_early_bytes=0 off_remaining_ms=... on_early_bytes=... on_remaining_ms=...
RELEASE processes=complete device_check=inspect_device_after p=6 d=7
```

TTFT 是客户端发出请求到首个有效输出的时间；`paired_gain_ms` 为同一输入“关闭组减开启组”的差值中位数，正值表示开启组更快。`early_bytes` 只统计 P 完成之前已经加载完成的前缀字节，`remaining_ms` 是 P 完成到 D 的设备 KV 就绪之间的等待中位数。

```bash
cat "$E006_SESSION/summary.txt"
cat "$E006_SESSION/device-after.txt"
```

反馈上述四行，并结合 `device-after.txt` 确认这次任务对应的设备进程和内存已经释放。出现 `DETAIL` 时一并反馈该行。预算到期时保存实际阶段与完成数量，后续分析从这份证据决定下一动作。

完整请求响应、逐次前缀准备、缓存重置、调度事件和服务日志保存在会话目录。首次执行以这一份固定包为结束点。

## 附录 A. 参数与结果文件

以下表格服务于现场修改和结果查阅；配置项的正式名称以 `prepare.py --help` 及生成的 `config.json` 为准。

| 配置 | 默认值与用途 |
|---|---|
| `p_devices` / `d_devices` | `6` / `7`；E005 四卡组合为 `3,5` / `6,7`，此时两端 TP=2 |
| `p_port` / `d_port` / `proxy_port` | `8100` / `8200` / `8300`，HTTP 服务端口 |
| `p_dist_port` / `d_dist_port` | `29500` / `29600`，每端预留 100 个内部通信端口 |
| `p_hccl_*` / `d_hccl_*` | HCCL（昇腾集合通信库）逐角色参数，沿用 E005；空值继承容器环境或运行库默认值 |
| `storage_dir` | 两端共用的新文件目录，估算约 16 GiB 空间并留余量 |
| `cache_buffer_gb` / `kv_cache_gib` | 每工作进程主机缓冲 `1 GiB`（正整数）/ 每卡 KV 额度 `2 GiB` |
| `d_prefetch` | `both`、`off`、`on`；对应两组或指定单组 |
| `npu_budget_s` / `cleanup_s` | `180` / `15` 秒；单请求网络等待上限 `30` 秒 |

| 文件 | 用途 |
|---|---|
| `config.json`、`effective-config.json`、`runtime.json` | 编辑配置、实际配置、最终命令与选定环境变量 |
| `manifest.json`、`budget.json`、`calibration.json` | 固定 token、资源估算、正式比较前冻结的成本系数 |
| `requests.jsonl`、`events.json` | 请求输出与时延、存储任务、文件可见、设备就绪和 D 首次前向计算入口事件 |
| `result.json`、`outcome.json`、`summary.txt` | 请求阶段状态、回收后最终报告、反馈摘要；最终结论读取后两者 |
| `p.log`、`d.log`、`proxy.log`、`benchmark.log` | 首个异常的完整上下文 |
| `pids.json`、`device-before.txt`、`device-after.txt` | 所属进程组与设备状态证据 |

## 附录 B. 计划对应的代码入口

以下入口分别承载配置、机制、实验与收尾，便于依据 [批准计划](Plan.md) 复核实现。

- 配置与启动：[prepare.py](prepare.py)、[launch.py](launch.py)；卡数同时传入 P、D、协调器及完成计数。
- 文件完成：[dump_queue.cc](../../ucm/store/cache/cc/dump_queue.cc) 的 `cache_wait_backend` 路径等待后端，再报告保存完成；`psync` 文件后端按同步写入完成提交。
- D 预取：[coordinator.py](../../ucm/kvready/coordinator.py) 的准入与排序、[kvready_connector.py](../../ucm/integration/vllm/kvready_connector.py) 的设备接收；实际读取使用 `load_data`，完成查询与等待确认实际搬运。
- 固定实验：[workload.py](../../test/kvready_e006/workload.py)、[benchmark.py](../../test/kvready_e006/benchmark.py)；两种前缀长度、成对顺序、内容检查和指标有效性共同限定比较范围。
- 时间与回收：[run.py](run.py)；监督器回收自己创建的进程组，完整统计在回收完成后计算。

## 附录 C. 版本、机器信息与验证范围

本附录固定实现依据与待现场确认的结果；正文步骤以一次固定包为执行单位。

- E006 分支为 `kvready/e006`，从 E005 `149a96a` 建立，接收与协调模块来自 E004 `360aab6`；底层 UCM 基线为 `3f748a5`。每份结果记录实际 Git 提交与配置，构建记录保存复用来源。
- 依据用户在 2026-09-29 的反馈，HCCL 问题确定为机器原因并已由专有人员优化；4 号卡 Alarm（设备告警）同属机器问题。历史过程保留在 E004 记录中。
- 本地交付验证覆盖 Python 软件契约与实际 Qwen3-4B 分词；记录见 [Validation.md](Validation.md)。Linux 原生编译、CPU 模拟检查和 NPU 执行由手册的对应阶段完成，实际服务器的性能与释放结果由会话目录留证。
- `Cache|Posix` 是主机缓存层加文件后端。这里“文件完成”指写入完成及文件提交可见，使用正常文件页缓存；持久化介质的断电耐久性属于另一类验证。
- 进度策略使用预热中的粗略服务成本，比较对象是晚恢复与按进度预取。每组 8 条正式请求用于机制确认和小样本观察；长期性能和尾部时延另行评估。
- 180 秒为监督器管理目标。冷启动能否容纳完整包由首次计时确认；驱动阻塞时，释放结论以设备检查为准。进程退出与设备资源释放分别报告。
- TP=1 的模型结构与布局具备实现依据；单卡可用内存、启动及实际文件交接由准备预算和真实执行共同确认。软件统计保留设备就绪与首次前向入口两个事件，后者属于工作进程进入计算钩子的时刻。
