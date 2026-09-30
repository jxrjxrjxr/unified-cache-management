# E007 Runbook：三个终端完成 genet 八卡预取对照

这个手册带你完成两次短测量：先运行关闭 D 预取的 `off` 组，再重启服务运行 `on` 组，最后回传两个 CSV。P（Prefill）处理提示词，D（Decode）生成输出；KV 是注意力计算缓存的键和值。

执行顺序是进入容器与构建、启动 P、启动 D、运行 Test、切换组别、回传结果。每个准备命令块最多四行；`vllm serve` 是一条完整启动命令，参数逐行列出供阅读。

## 1. 进入容器并取得 E007

这一节依次完成容器入口、代理、个人分支、软件检查与构建。完成后保留 P、D、Test 三个 bash 终端。

### 1.1 进入已分配的 workspace 容器

在 VS Code 的 Kubernetes 插件中选择 namespace `user-j00977581-jiangxinrui2`，进入 Pod `pod-j00977581-jiangxinrui2-test` 的 `workspace` 容器终端，然后进入 bash：

```bash
bash
cd /workspace-genet
pwd
npu-smi info
```

后续命令直接在这个已分配容器内运行。设备信息用于确认容器暴露的八张卡；下文将其 0–3 分给 P，4–7 分给 D。

### 1.2 配置下载终端的内部代理

沿用 E001 的隐藏输入方式，把完整内部代理地址输入变量。代理凭据只存在于这个 shell。

```bash
read -rsp '内部代理完整地址: ' KVREADY_PROXY
echo
export http_proxy="$KVREADY_PROXY"
export https_proxy="$KVREADY_PROXY"
```

```bash
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
export no_proxy='127.0.0.1,localhost,.huawei.com,local,.local'
export NO_PROXY="$no_proxy"
unset KVREADY_PROXY
```

### 1.3 拉取个人分支

代码固定放在用户可写的 `/workspace-genet` 中。首次取得代码执行：

```bash
cd /workspace-genet
git clone --branch kvready/e007 --single-branch https://github.com/jxrjxrjxr/unified-cache-management.git ucm-e007
cd /workspace-genet/ucm-e007
git log -1 --oneline
```

后续同步修订时，在同一代码目录执行以下三行，保留输出的提交号作为实验版本：

```bash
git status --short
git pull --ff-only
git log -1 --oneline
```

### 1.4 检查现有软件并构建原生库

这里复用容器现有 Python 与包。`PRECHECK=1` 表示测试需要的 Python 导入成功；缺项时根据输出末行的模块名，手工回传 `PRECHECK=0 module=<模块名>`，按该模块定位准备条件。

```bash
command -v python
python -c "import vllm, torch_npu, numpy, httpx, fastapi, uvicorn, requests, pydantic, yaml, transformers; print('PRECHECK=1 vllm='+vllm.__version__)"
cmake --version
ls /mnt/model/Qwen2.5-14B-Instruct/config.json
```

构建使用 UCM 自带 CMake。它按仓库声明获取 fmt、spdlog、pybind11、zlib 的 C++ 源码并编译，Python 包沿用现有环境。四个编译进程适配容器的 16 核额度；每行成功后继续下一行。

```bash
cmake -S . -B build-e007 -DRUNTIME_ENVIRONMENT=ascend -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD" -DBUILD_UNIT_TESTS=OFF -DBUILD_UCM_SPARSE=OFF -DPYTHON_EXECUTABLE="$(command -v python)"
cmake --build build-e007 -j4
cmake --install build-e007 --component ucm
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

```bash
python -c "from ucm.integration.vllm.e007_connector import E007Connector; from ucm.store.pipeline import ucmpipelinestore; print('IMPORT=1')"
python -m unittest discover -s test/kvready_e007 -p test_e007.py -v
df -h /mnt/kvready /workspace-genet /dev/shm
```

预期 `IMPORT=1` 与软件检查 `OK`。两组共享存储合计预留约 12 GiB。软件检查的 P/D 由 CPU 模拟服务承担，正式性能由第 4 节取得。

## 2. 在 P 终端启动四卡 Prefill

这一节先确定组别和文件位置，再设置设备及端口，最后直接启动 vLLM。

### 2.1 设置组别、缓存和日志

三个终端使用相同的 `E007_RUN`、`E007_MODE`。首次使用 `e007-01` 与 `off`；再次重复整个实验时，换一个新的 RUN 名称，例如 `e007-02`。

```bash
cd /workspace-genet/ucm-e007
export E007_RUN=e007-01
export E007_MODE=off
export E007_PREFETCH=false
```

```bash
export E007_CACHE=/mnt/kvready/e007/$E007_RUN/$E007_MODE/cache
export E007_OUT=/workspace-genet/e007/$E007_RUN/$E007_MODE
test -e "$E007_CACHE" && echo CACHE=exists || echo CACHE=fresh
mkdir -p "$E007_OUT"
```

`CACHE=fresh` 时继续。`CACHE=exists` 时改用新 RUN 名称，再执行本小节，获得独立缓存起点。

```bash
mkdir -p "$E007_CACHE"
sed -e "s|__CACHE__|$E007_CACHE|g" -e "s|__PREFETCH__|$E007_PREFETCH|g" docs/kvready_e007/p.yaml > /workspace-genet/e007-p.yaml
cat /workspace-genet/e007-p.yaml
git log -1 --oneline > "$E007_OUT/version.txt"
```

这个 YAML 可以直接阅读：`Cache|Posix` 表示主机缓冲加文件后端；每个工作进程使用 1 GiB 主机缓冲，`cache_load_backend_only` 让查找和加载经过文件后端。

### 2.2 设置 P 的设备与运行环境

清理下载代理后，P/D/Test 的通信走同一容器回环地址。TP（张量并行）由启动命令明确设为 4；HCCL（昇腾集合通信）的端口起点按 P/D 分开配置。

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
```

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_HOST_IP=127.0.0.1
export VLLM_PORT=29500 MASTER_PORT=29500
export HCCL_IF_BASE_PORT=31000
```

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export E007_TRANSFER='{"kv_connector":"E007Connector","kv_role":"kv_both","kv_connector_module_path":"ucm.integration.vllm.e007_connector","kv_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace-genet/e007-p.yaml"}}'
set -o pipefail
```

### 2.3 启动 P 并保留前台终端

模型直接读取只读目录。KV 显存额度为每卡 1 GiB，固定单请求执行；eager 表示直接执行模型计算。

```bash
vllm serve /mnt/model/Qwen2.5-14B-Instruct \
  --served-model-name e007 --host 127.0.0.1 --port 8100 \
  --tensor-parallel-size 4 --distributed-executor-backend mp \
  --dtype bfloat16 --enforce-eager \
  --no-enable-prefix-caching --no-enable-chunked-prefill --no-async-scheduling \
  --disable-hybrid-kv-cache-manager --block-size 128 \
  --max-model-len 4224 --max-num-batched-tokens 4224 --max-num-seqs 1 \
  --kv-cache-memory-bytes 1073741824 \
  --kv-transfer-config "$E007_TRANSFER" 2>&1 | tee "$E007_OUT/p.log"
```

等待 P 服务启动完成，再进入 D 终端。前台日志和 `$E007_OUT/p.log` 保存相同内容。

## 3. 在 D 终端启动四卡 Decode

这一节采用与 P 相同的组别和共享缓存，单独设置设备及端口，再启动 D。

### 3.1 设置 D 的组别和配置

在新 bash 终端执行。`E007_RUN` 与 `E007_MODE` 跟 P 一致。

```bash
cd /workspace-genet/ucm-e007
export E007_RUN=e007-01
export E007_MODE=off
export E007_PREFETCH=false
```

```bash
export E007_CACHE=/mnt/kvready/e007/$E007_RUN/$E007_MODE/cache
export E007_OUT=/workspace-genet/e007/$E007_RUN/$E007_MODE
sed -e "s|__CACHE__|$E007_CACHE|g" -e "s|__PREFETCH__|$E007_PREFETCH|g" docs/kvready_e007/d.yaml > /workspace-genet/e007-d.yaml
cat /workspace-genet/e007-d.yaml
```

### 3.2 设置 D 的设备与运行环境

D 使用另外四张卡，并使用独立的 HTTP、进程通信和 HCCL（昇腾集合通信）端口起点。

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
```

```bash
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
export VLLM_HOST_IP=127.0.0.1
export VLLM_PORT=29600 MASTER_PORT=29600
export HCCL_IF_BASE_PORT=32000
```

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export E007_TRANSFER='{"kv_connector":"E007Connector","kv_role":"kv_both","kv_connector_module_path":"ucm.integration.vllm.e007_connector","kv_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace-genet/e007-d.yaml"}}'
set -o pipefail
```

### 3.3 启动 D 并保留前台终端

两端模型、精度、块大小和缓存额度一致，D 的角色来自刚才展示的 YAML。

```bash
vllm serve /mnt/model/Qwen2.5-14B-Instruct \
  --served-model-name e007 --host 127.0.0.1 --port 8200 \
  --tensor-parallel-size 4 --distributed-executor-backend mp \
  --dtype bfloat16 --enforce-eager \
  --no-enable-prefix-caching --no-enable-chunked-prefill --no-async-scheduling \
  --disable-hybrid-kv-cache-manager --block-size 128 \
  --max-model-len 4224 --max-num-batched-tokens 4224 --max-num-seqs 1 \
  --kv-cache-memory-bytes 1073741824 \
  --kv-transfer-config "$E007_TRANSFER" 2>&1 | tee "$E007_OUT/d.log"
```

## 4. 在 Test 终端运行关闭组

这一节先检查 P/D 就绪，再运行唯一现场测试文件并读取结果。

### 4.1 设置 Test 环境并检查服务

在第三个 bash 终端执行：

```bash
cd /workspace-genet/ucm-e007
export E007_RUN=e007-01
export E007_MODE=off
export E007_OUT=/workspace-genet/e007/$E007_RUN/$E007_MODE
```

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
```

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8100/health && echo P=ready
curl --noproxy '*' -fsS http://127.0.0.1:8200/health && echo D=ready
```

两个 `ready` 出现后进入测量。Test 脚本启动进度代理，因此服务就绪前可以先保持 P/D 空闲。

### 4.2 执行固定短批次

一次测试固定 6 条用例：第 1 条预热，第 2–6 条用于性能统计。每条包含前缀预置、P 请求和 D 请求，共 18 次模型调用。测试从启动子进程到完成受 240 秒计时约束，超时后最多 6 秒用于回收测试子进程。

```bash
python test/kvready_e007/benchmark.py --mode "$E007_MODE" --output "$E007_OUT/result"
cat "$E007_OUT/result/$E007_MODE.csv"
```

成功时输出类似：

```text
E007 mode=off ok=1 stage=complete n=5 calls=18
FLAGS ranks=4 output=1 early=0
mode,n,ttft_ms,e2e_ms,early_ranks,wait_ms,ok
off,5,<实测>,<实测>,0,<实测>,1
```

TTFT 是请求发出到首个有效内容的时间，E2E 是完整请求时间。脚本直接调用 LLMPerf（库内流式性能测量客户端），原始请求与事件保存在 `result` 子目录。

## 5. 重启 P/D 并运行开启组

切换分为回收关闭组、重启开启组、再次测量三个动作，继续使用相同代码和模型。

### 5.1 停止关闭组服务

在 P、D 两个前台终端分别按 Ctrl+C，等待 shell 提示符返回。在 Test 终端确认设备进程退出、监听端口释放：

```bash
npu-smi info
ss -ltnp '( sport = :8100 or sport = :8200 or sport = :8300 )'
```

完成状态是 E007 的设备进程已退出，三个端口可供下一组使用。保留关闭组目录及 CSV。

### 5.2 用 on 配置重启两个服务

P 终端重新执行第 2 节，D 终端重新执行第 3 节，把各节开头的组别两行改为：

```bash
export E007_MODE=on
export E007_PREFETCH=true
```

沿用相同 `E007_RUN`，因此新缓存位于 `/mnt/kvready/e007/e007-01/on/cache`。P/D 的 YAML 会由对应模板重新生成；检查展示内容中的 `prefetch: true` 后运行各自原来的 `vllm serve` 命令。

### 5.3 在 Test 终端再次测量

P/D 两端重新就绪后，Test 终端执行：

```bash
export E007_MODE=on
export E007_OUT=/workspace-genet/e007/$E007_RUN/$E007_MODE
curl --noproxy '*' -fsS http://127.0.0.1:8100/health && echo P=ready
curl --noproxy '*' -fsS http://127.0.0.1:8200/health && echo D=ready
```

```bash
python test/kvready_e007/benchmark.py --mode "$E007_MODE" --output "$E007_OUT/result"
cat "$E007_OUT/result/$E007_MODE.csv"
```

读取开启组结果后，按第 5.1 节回收两端服务。首次完整实验以两份 CSV 和设备释放为结束点。

## 6. 回传结果并定位首个故障

这一节给出成功与故障两条反馈路径。黄区完整日志留在结果目录，蓝区接收紧凑结果。

### 6.1 回传两份 CSV

每个文件只有表头和一条汇总记录，手工回传两行数据即可；第一次同时带上七列表头和 `version.txt` 的提交号。

```bash
cat /workspace-genet/e007/$E007_RUN/off/result/off.csv
cat /workspace-genet/e007/$E007_RUN/on/result/on.csv
cat /workspace-genet/e007/$E007_RUN/off/version.txt
```

向主管说明时按“结果→机制”组织：`off.ttft_ms - on.ttft_ms` 为首字等待减少量，除以 `off.ttft_ms` 得到相对减少比例；`on.early_ranks` 表示 P 计算完成前已完成前缀加载的 D 分片数中位数。收益为正且存在提前完成分片时，表述为“这组固定输入中观察到预取重叠及首字等待下降”。其他结果按实际差值和分片数记录。

### 6.2 回传故障 flag

脚本遇到首个错误时结束该组，终端打印 `E007 ... ok=0 stage=...` 和 `FLAG ...`。回传这两行，然后按第 5.1 节停止两端服务，保留现场。

| flag / 阶段 | 对应位置 | 最小回传 |
|---|---|---|
| `PRECHECK=0` / `IMPORT` / `BUILD` | 软件导入或原生构建 | 阶段 + 首个缺失模块或错误类型 |
| `E007_OSERROR` / `E007_CONNECTERROR` / `E007_HTTPSTATUSERROR` | 模型文件或 HTTP 连接 | flag + `stage` |
| `E007_P_HIT` / `E007_D_HIT` | 前缀起点 | flag + `mode` |
| `E007_ALLOC` / `E007_SEED` | D 分配或四分片前缀可见 | flag + `stage` |
| `E007_MODE_OR_RECEIVE` | D 配置或接收线程 | flag + YAML 中 `prefetch` 的值 |
| `E007_P_FILE` / `E007_VISIBLE` | 文件提交与读取 | flag + `stage` |
| `E007_OUTPUT` / `E007_METRIC` / `E007_RANKS` | 输出或证据完整性 | flag + `stage` |
| `E007_BUDGET` | 240 秒预算收口 | 终端输出的一行 |

服务启动阶段的错误可以按 `BOOT=P/D phase=import/model/npu/hccl/store` 回传；同时保留对应日志。存在 `E007_` 标记时，用以下命令提取：

```bash
grep -o -m1 'E007_[A-Z_]*' "$E007_OUT/p.log"
grep -o -m1 'E007_[A-Z_]*' "$E007_OUT/d.log"
```

## 附录 A. 字段、端口与文件

本附录用于查阅输出含义和现场路径。

| CSV 列 | 含义 |
|---|---|
| `mode` / `n` | off 或 on / 正式成功请求数 5 |
| `ttft_ms` / `e2e_ms` | LLMPerf 首字与完整请求时间中位数，毫秒 |
| `early_ranks` | P 最后一个分片计算完成前，完成前缀加载的 D 分片数中位数，0–4 |
| `wait_ms` | P 响应完成至 D 四分片设备就绪的等待中位数，毫秒 |
| `ok` | 完整批次及证据检查通过为 1 |

| 资源 | 位置与默认值 |
|---|---|
| 代码 | `/workspace-genet/ucm-e007`，分支 `kvready/e007` |
| 模型 | `/mnt/model/Qwen2.5-14B-Instruct` |
| 缓存 | `/mnt/kvready/e007/<run>/<mode>/cache`，两组独立 |
| 日志与结果 | `/workspace-genet/e007/<run>/<mode>` |
| 现场配置 | `/workspace-genet/e007-p.yaml`、`e007-d.yaml` |
| 服务端口 | P 8100 / D 8200 / Test 代理 8300 |
| 进程端口起点 | P 29500 / D 29600，分别预留后续 100 个端口 |
| HCCL 端口起点 | P 31000 / D 32000 |
| 原始证据 | `result/requests.json`、`events.json`、`tokens.json`、`test.log`、失败时 `failure.txt` |

## 附录 B. 来源与验证状态

本附录固定平台来源及实验结论的适用范围。

- genet 资源、镜像和模型路径来自用户 2026-09-30 的[完整原始需求](Requirements.md)。节点为 `141.111.32.74`，Pod 创建时间为 `2026-09-30 10:05:46`，镜像版本为 `v0.26.0rc2`，用户报告 vLLM 版本 `0.26.0+empty`。
- E007 从 UCM `3f748a5` 建立；软件结果见 [Validation](Validation.md)，设计阅读入口见 [Design](Design.md)。部署时以 `git log -1` 保存的版本为准。
- 当前交付的软件证据覆盖四分片协议及真实 HTTP 的 LLMPerf 调用链；genet 上的原生编译、模型启动、文件系统与 NPU 执行由本手册取得实测。
- 两组重启独立服务，以相同正常文件缓存规则运行。结果反映该固定小样本的等待变化，长期吞吐与尾部时延属于后续实验。
- 测量时限适用于 Test 入口，构建和服务冷启动单独计时。Test 回收自己的测试子进程，P/D 按前台 Ctrl+C 流程由用户回收；设备退出由 `npu-smi info` 确认。
- `early_ranks` 来自主机事件时钟与 P 计算流同步边界。精确算子级时间线和更完整的生成质量检查属于后续专项验证。
