# Qwen2.5 W4A16 单 token 解码

在 RTX 4090 上复现 Qwen2.5-0.5B-Instruct 的 `gate_up_proj` 优化。配方 D 用激活校准导出分组 U4 权重。Triton 的 W2 融合解包、反量化和矩阵向量乘，W3 再融合 SiLU 门控。vLLM worker 用同一份权重切换 W2 和 W3。

| 测量范围 | 结果 | 证据 |
|---|---|---|
| 权重载荷 | 所选 18 层的 gate/up 权重从 299.25 MiB 降至 84.164 MiB（−71.9%）。层号从 0 开始，量化第 0–11、18–23 层，第 12–17 层保留原始 FP16。 | [按层核算](results/summary.json) · [实验层号与 U4 载荷](results/microbench/gate_up_rotate18_w2_w3.json) |
| 算子延迟 | `M=1`，单层 W2＋SiLU → W3 的 P50 为 7.211 → 5.803 µs。轮换 18 层的每轮 P50 为 140.928 → 117.269 µs（−16.8%）。 | [单层](results/microbench/gate_up_layer0_w3_latency.json) · [轮换](results/microbench/gate_up_rotate18_w2_w3.json) |
| 服务吞吐与延迟 | 短请求输入、输出各 128 token，并发 1。三轮中位输出吞吐 653.94 → 663.63 token/s（+1.48%）。每轮中位 ITL 再取三轮中位为 1.4726 → 1.4457 ms。 | [汇总](results/summary.json) · [服务原始记录](results/service_ab/) |

当前 worker 同时常驻打包 U4 权重和用于 `M ≠ 1` 的反量化 FP16 gate/up 权重，在线服务的显存净节省仍待实现。汇总 JSON 从已归档数据计算比例和跨轮次中位数。`results/` 保存历史实验记录，路径字段已脱敏，其余字段保留原始值。复现命令默认把产物写入 `artifacts/` 或 `runs/`。

## Step 1 · W4 权重导出与激活校准

`affine_u4_even_low` 沿输入维度每 128 个权重分组。同一输出行相邻两个 U4 码装入一个字节，偶数位置使用低四位。每组的 `scale` 和 `base` 为 FP32。运行时采用 `q × scale + base` 恢复权重，再舍入至 FP16。

导出脚本先用原始 HF 权重生成 B 配方，再对 FP16 模型采集 prefill 和 decode 激活二阶矩。两阶段等权，逐组比较 B 和裁剪候选，选取激活加权平方误差最低的编码。导出文件覆盖全部 24 层，加载 worker 时再应用混合精度层名单。[校准报告](results/calibration/gate_up_d_calibration_quality.json) · [实际选层](results/microbench/gate_up_rotate18_w2_w3.json)

执行各步骤前，按[环境与模型准备](#环境与模型准备)设置 `MODEL_DIR`、`WEIGHT_PATH` 和 `PYTHONPATH`。校准和质量测试使用校准环境。

```bash
. .venv-eval/bin/activate
python scripts/01_export_calibrate_d.py --model-dir "$MODEL_DIR"
mkdir -p runs
python eval/eval_holdout_30.py --model-dir "$MODEL_DIR" --weight-path "$WEIGHT_PATH" \
  > runs/holdout30.json
python eval/eval_current_value_20.py --model-dir "$MODEL_DIR" --weight-path "$WEIGHT_PATH" \
  > runs/current-value20.json
```

| 实验条件与比较对象 | 结果 | 证据 |
|---|---|---|
| 同一组 FP16 激活，B 原范围 → D 加权裁剪 | 加权误差 1393.28 → 1129.67，下降 18.92% | [校准报告](results/calibration/gate_up_d_calibration_quality.json) |
| 30 题严格判分，原始 FP16 → 全 D → 恢复第 12–17 层 | 14/30 → 11/30 → 15/30 | [FP16 与全 D](results/calibration/gate_up_fp16_15_holdout.json) · [恢复第 12–17 层](results/calibration/gate_up_fp16_12_17_holdout.json) |
| 20 道当前值抽取题，原始 FP16 → 混合方案 | 18/20 → 18/20 | [抽取报告](results/calibration/gate_up_current_value_extraction.json) |

这些分数反映所列小样本，30 题也参与了层配置选择。

## Step 2 · W2/W3 数值对拍与单层计时

W1 先反量化整层矩阵，再执行 GEMV。W2 让每个 Triton program 负责 4 行权重，在同一 kernel 内解包、反量化并做点积，结果存为 gate/up。W3 在一个 program 内计算两对对应行，点积完成后立即算 `SiLU(gate) × up`，只写输出 `h`。两条 kernel 使用 RTNE 舍入并禁用 FP 运算融合，W3 在 SiLU 后、相乘前保留 FP16 舍入。

```bash
. .venv-vllm/bin/activate
python scripts/02_verify_w2_w3_layer0.py \
  --model-dir "$MODEL_DIR" --weight-path "$WEIGHT_PATH"
```

| 第 0 层，`M=1`，比较对象 | P50 / P95（µs/调用） | 数值对拍与证据 |
|---|---|---|
| 历史配方 A，W1 显式反量化＋GEMV → W2 | 156.245 / 156.587 → 4.992 / 5.035 | 16 组输入，最大绝对差 4.88e−4。[W2 基准](results/microbench/gate_up_layer0_w2_latency.json) |
| 配方 D，W2＋vLLM SiLU → W3 | 7.211 / 7.253 → 5.803 / 5.845 | 16 组输入，最大绝对差 0.0。[W3 基准](results/microbench/gate_up_layer0_w3_latency.json) |

## Step 3 · 18 层真实权重轮换微基准

每次按顺序访问 18 层的不同权重，减少反复访问同一层带来的缓存复用。轮换的 U4 载荷 84.164 MiB 大于实测设备报告的 72 MiB L2 容量。该实验比较跨层访问时的耗时，缓存命中率和外部显存带宽需要独立的硬件计数器测量。[轮换原始报告](results/microbench/gate_up_rotate18_w2_w3.json) · [L2 查询](results/environment.json)

```bash
python scripts/03_bench_rotate18.py --weight-path "$WEIGHT_PATH"
```

| `M=1`，定时从输入到 `h` | W2＋SiLU | W3 | 证据 |
|---|---:|---:|---|
| P50 / P95（µs/轮） | 140.928 / 141.013 | 117.269 / 117.717 | [18 层轮换](results/microbench/gate_up_rotate18_w2_w3.json) |
| P50 耗时变化 | 基线 | −16.8%，1.202× 加速 | [降幅](results/summary.json) · [加速比](results/microbench/gate_up_rotate18_w2_w3.json) |
| 每层 4 组输入对拍 | 参考 | 18 层最大绝对差均为 0.0 | [逐层误差](results/microbench/gate_up_rotate18_w2_w3.json) |

早期配方 A 还比较了 24 层轮换的投影本身，W0 FP16 → W2 的 P50 为 20.992 → 6.955 µs/层。[24 层投影基准](results/microbench/gate_up_rotate24_w0_w2.json)

## Step 4 · vLLM 服务 A/B 与混合负载

`W4DecodeWorker` 在模型加载后、图捕获前替换选中层的 MLP。输入形状为 `[1, 896]` 时走 W2 或 W3，其余形状使用相同 D 权重离线恢复的 FP16 副本做投影。第 12–17 层保留模型原始权重。启动脚本固定 `FULL_DECODE_ONLY` 和 `cudagraph_capture_sizes=[1]`，历史日志中的 W2、W3 分支标记和图捕获完成标记均已归档。[环境与捕获记录](results/environment.json)

在服务终端启动 W2，在压测终端执行 W2 测试。停止 W2 后，用同样方式启动 W3 并执行 W3 测试。两边使用同一模型、同一 U4 文件及相同的环境变量。

```bash
. .venv-vllm/bin/activate
# 使用依赖清单中随 Python 安装的 CUDA 13 编译工具链
export CUDA_HOME="$(python -c 'from importlib.metadata import distribution; print(distribution("nvidia-cuda-nvcc").locate_file("nvidia/cu13"))')"
# 服务终端
bash scripts/04_start_vllm_ab.sh w2
# 压测终端
bash scripts/05_bench_vllm_ab.sh w2

# 切换服务后，在两个终端分别运行
bash scripts/04_start_vllm_ab.sh w3
bash scripts/05_bench_vllm_ab.sh w3
```

随机输入和输出各 128 token，并发 1，每轮 100 请求，重复三轮。表中每项均先按单轮计算，再取三轮中位数。[W2 r01](results/service_ab/w2_r01.json) · [W2 r02](results/service_ab/w2_r02.json) · [W2 r03](results/service_ab/w2_r03.json) · [W3 r01](results/service_ab/w3_r01.json) · [W3 r02](results/service_ab/w3_r02.json) · [W3 r03](results/service_ab/w3_r03.json)

| 指标 | W2 | W3 | 证据 |
|---|---:|---:|---|
| 输出吞吐（token/s） | 653.94 | 663.63（+1.48%） | [跨轮次汇总](results/summary.json) |
| 中位 / P95 TTFT（ms） | 8.380 / 10.964 | 8.657 / 12.655 | [跨轮次汇总](results/summary.json) |
| 中位 / P95 TPOT（ms） | 1.4708 / 1.4732 | 1.4444 / 1.4499 | [跨轮次汇总](results/summary.json) |
| 中位 / P95 ITL（ms） | 1.4726 / 1.5578 | 1.4457 / 1.5345 | [跨轮次汇总](results/summary.json) |

历史 FP16 基线输出吞吐中位数为 569.86 token/s，沿用当时默认 runner 和 `FULL_AND_PIECEWISE` CUDA Graph。由于 W2/W3 使用 `VLLM_USE_V2_MODEL_RUNNER=0` 与 `FULL_DECODE_ONLY`，FP16 仅作为历史参考。[启动命令](results/service_ab/fp16_baseline/command.txt) · [FP16 原始记录](results/service_ab/fp16_baseline/) · [吞吐汇总](results/summary.json)

保持 W3 运行，在另一个终端发起混合负载。短请求输入、输出各 128 token，客户端收到第 32 个输出 token 时插入 3072-token 长请求。报告统计第 33–56 个输出 token 对应的间隔。[混合负载报告](results/mixed_load/w3_mixed_load_baseline.json)

```bash
python scripts/06_bench_mixed_load.py --model-dir "$MODEL_DIR" \
  --base-url http://127.0.0.1:18080 --output runs/mixed_load.json
```

| 短请求观测窗 ITL | 单独运行 | 混合负载 | 证据 |
|---|---:|---:|---|
| P95（ms） | 1.5110 | 7.7492 | [混合负载原始报告](results/mixed_load/w3_mixed_load_baseline.json) |
| P99（ms） | 1.5873 | 8.6160 | [混合负载原始报告](results/mixed_load/w3_mixed_load_baseline.json) |

## 环境与模型准备

实验设备为 RTX 4090 24 GB。两套环境使用 Python 3.12.16、PyTorch 2.14.0+cu132、Triton 3.8.0 和 safetensors 0.8.0。服务环境使用 vLLM 0.33.0 和 Transformers 5.20.2，校准及质量评估环境使用 Transformers 4.57.6。[实机环境记录](results/environment.json)

`requirements.txt` 和 `requirements-eval.txt` 记录实测版本。已有对应环境时直接激活。新建环境时，从支持 CUDA 13.2 的索引安装所列 PyTorch，并选择与其匹配的 vLLM 构建。公开 vLLM 0.33.0 默认 CUDA 轮子为 CUDA 13.0，复刻实测 CUDA 13.2 组合时可按官方文档从源码构建。安装好依赖后，可以用 `python -m pip install -e .`，或设置下方 `PYTHONPATH`。[vLLM GPU 安装说明](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) · [服务依赖](requirements.txt) · [校准依赖](requirements-eval.txt)

服务端的 FlashInfer 采样模块在首次运行时可能需要编译。实测环境使用 FlashInfer 0.7.2.post1、Ninja 1.13.2 和 NVCC 13.2.86。使用系统安装的 CUDA Toolkit 时，将 `CUDA_HOME` 设为与该环境匹配的工具链目录。[服务环境记录](results/environment.json)

从仓库根目录运行以下命令。`hf` 来自 `huggingface_hub`，也可以把 `MODEL_DIR` 指向已下载的官方模型。多个终端均需设置这三个变量。服务脚本支持用 `VLLM_BIN`、`HOST`、`PORT` 指定入口和监听地址，压测脚本支持 `BASE_URL` 与 `RESULTS_DIR`。`W4_LAYERS` 可覆盖默认层名单，值为逗号分隔的层号。[基础模型与许可证](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

```bash
export MODEL_DIR="$PWD/models/Qwen2.5-0.5B-Instruct"
export WEIGHT_PATH="$PWD/artifacts/gate_up_24layers_u4_zp_calibrated_g128.safetensors"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir "$MODEL_DIR"
```

## 后续工作

- 用相同的 18 层权重与服务负载补测 Marlin W4A16，对齐量化数值和计时边界。
- 为较大 `M` 的 prefill 或批量解码增加 U4 分块 GEMM，或实现按需回退，降低当前 FP16 副本的常驻内存。
- 执行跨机 prefill/decode 分离，用同一组混合负载对比单机尾延迟，同时记录 KV Cache 传输耗时。[现有单机基线](results/mixed_load/w3_mixed_load_baseline.json)

[MIT 许可证](LICENSE)为发布前占位，最终许可及权利人待确认。基础模型按其上游许可单独取得。[Qwen 许可证](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE)

