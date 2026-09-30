# E007 软件验证记录

这份记录回答：交付前已经检查了哪些行为，genet 上需要取得哪些实测？软件验证分为连接器契约、HTTP 测试链路、交付检查三部分。

## 1. 连接器契约

CPU 模拟检查覆盖四个分片的缓存键变换、开启与关闭预取的加载顺序、异步接收后的调度恢复、`load_data` 后等待完成，以及接收错误保持请求未完成的行为。

## 2. HTTP 测试链路

检查实际启动本地 HTTP 服务，使用库内原有 LLMPerf 客户端访问 E007 代理，P/D 由模拟服务响应。off/on 两组各完成 12 次 P 调用和 6 次 D 调用，生成 7 列、1 条汇总数据，正式统计数量为 5；两组分别获得预期的 0 / 4 提前完成分片。

## 3. 交付检查

原始需求单独保存；主体修改集中在一个新增连接器文件；现场运行仅调用一个 Python 文件。Runbook 按三个终端组织环境设置与 `vllm serve`，off/on 通过重启及独立目录隔离。独立审计的结论与修订记录见 [Audit](Audit.md)。

## 附录：执行证据与适用范围

以下信息用于复核验证方式及版本依据。

- 日期：2026-09-30；开发目录 `D:/CodeSpace/ucm-e007`；UCM 基线 `3f748a5`。
- 使用已有 uv 管理的 Python 3.12.13 与已有包执行软件检查；新增 Python 依赖为零。
- 命令：`python -B -m unittest discover -s test/kvready_e007 -p test_e007.py -v`。
- 结果：8 项检查通过，其中 HTTP 检查包含 off/on 两个完整固定包；另外确认 P 等待文件可见后才报告保存完成，以及分词器加载失败时完整输出阶段与固定 flag。
- Runbook 的 31 个 bash 命令块通过 Git bash 语法检查；两条 `vllm serve` 以外的准备命令块均在四行以内。
- 独立审计复跑八项检查通过，并确认四个审计维度及五项输出风格达标，记录见 [Audit](Audit.md)。
- CPU 模拟 D 服务设有 25 ms 响应间隔，用于跨越 Windows Python 3.12 的 15.625 ms `monotonic` 时钟刻度；正式实验保持库内 LLMPerf 的原有计量逻辑。
- 公开接口依据：[vLLM v0.26.0 连接器基类](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py)、[调度器](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/v1/core/sched/scheduler.py)、[模型配置](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/blob/main/config.json)。私有镜像中的实际接口以容器导入和启动为准。
- genet 原生编译、实际 tokenizer 文件、八卡内存分配、HCCL 通信、NFS 文件路径和真实性能尚待服务器运行；软件模拟结果不作为 NPU 性能数据。
