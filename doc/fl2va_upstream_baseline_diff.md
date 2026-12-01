# 相对上游基线的改动核对与性能说明

本文比较 `final_submission` 中的 FL2VA 实现与四个上游源码基线，记录八卡运行环境、算子与推理流程改动、性能数据和下一步工作。启动、手动复跑比较和产物路径见仓库入口。 [README](../README.md)

## 1. 上游基线与本仓位置

| 项目 | 上游基线提交 | 本仓目录 |
|---|---|---|
| InfiniCore（`minimax-h3`） | [f32e2fbb2a9b2ca912b5711f4f3836c403196a74](https://github.com/InfiniTensor/InfiniCore/commit/f32e2fbb2a9b2ca912b5711f4f3836c403196a74) | [InfiniCore/](../InfiniCore) |
| InfiniLM（`minimax_h3`） | [65deb91f840ebaef752d028fad2f3217ce0950f4](https://github.com/InfiniTensor/InfiniLM/commit/65deb91f840ebaef752d028fad2f3217ce0950f4) | [InfiniLM/](../InfiniLM) |
| NineToothed | [da3078814e92fbad1f45a90c446244bd680d4fad](https://github.com/InfiniTensor/ninetoothed/commit/da3078814e92fbad1f45a90c446244bd680d4fad) | [ninetoothed/](../ninetoothed) |
| FlagTree | [47970467c4d75a9cfffb84426383c7e7a9f2557a](https://github.com/flagos-ai/FlagTree/commit/47970467c4d75a9cfffb84426383c7e7a9f2557a) | [构建补丁与离线 wheel](../third_party/h3) |

NineToothed 首次导入的 165 个文件已与上游逐一核对，包含两处 Triton 源码改动和一处换行差异。FlagTree 以固定的 HCU wheel 随仓分发，构建补丁和许可证见依赖说明。 [构建依赖](build_dependencies.md)

## 2. 运行环境与依赖

- 平台使用单节点 8 张海光加速卡（gfx936）、Linux x86_64、CPython 3.11.9、PyTorch 2.9.0、HIP 6.3.26093 和 DTK。MiniMax-H3 权重由平台共享模型目录提供。 [统一用例启动命令](../README.md#上传和运行)
- 仓库包含 59 个锁定的离线 Python wheel，以及 HCU FlagTree 0.7.0+hcu3.6、clang 18/lld、xmake 3.0.3 和 CPython 头文件。运行入口自动准备依赖并在节点构建，原生库、编译对象和 JIT 缓存保存在节点。 [Python 依赖锁](../requirements/h3_linux_cp311.lock.json) · [构建依赖](build_dependencies.md)
- 编译默认请求 120 并发，脚本按节点进程上限分配实际任务数。最近一次八卡复测的进程上限为 128，InfiniCore 与 InfiniLM 分别使用 14 和 34 个编译任务。 [编译入口](../scripts/build_hygon.sh)

## 3. 相对上游的主要改动

### 3.1 InfiniCore 算子

| 算子或内核 | 实现与作用 |
|---|---|
| `h3_modulation` | 按词元模态索引查表完成 shift、scale、gate 调制，避免展开完整调制表 |
| `h3_rms_modulation` | 融合 RMSNorm 与 AdaLN 调制，输出归一化结果和门控残差所需结果 |
| `h3_qk_norm_rope` | 融合 Q/K 的 RMSNorm 与三轴 MRoPE。运行时检查批大小、头维度、BF16 和步幅，按资格条件选择融合路径 |
| `h3_ordered_gate` | 在支持的八卡行分片路径上，按固定环序读取各卡部分和，融合归约、调制和门控残差 |
| `h3_pack_value` | 将 Attention 的 V 转成专用布局，为长序列特化内核提供输入 |
| `h3_packed_swiglu` | 在 packed 布局下执行 SwiGLU 激活 |
| `h3_addcmul_rows` | 执行按行的残差门控，配合行分片路径 |
| `h3_ring_fill`、`h3_ring_check` | 在设备上生成并校验 RCCL 资格探针的数据，向主机回传差异计数 |

四个 H3 公共算子和相应的 InfiniOp 实现位于 InfiniCore。V 重排、SwiGLU、按行残差和资格探针也通过 NineToothed AOT 生成内核。 [公共算子头文件](../InfiniCore/include/infiniop/ops) · [原生算子](../InfiniCore/src/infiniop/ops) · [AOT 生成脚本](../scripts/build_h3_ninetoothed.py)

FlashAttention 依据实际张量形状、步幅和 V 布局选择 H3 专用变体，其余输入使用通用路径。长序列变体启用 HCU 线程内转置，部分配置使用 64 行 KV tile。有序门控使用设备端资格校验和事件同步，未通过资格检查时回到现有归约路径。 [FlashAttention 规则](../InfiniCore/src/infiniop/ops/flash_attention/ninetoothed/h3_policy.h) · [有序门控资格检查](../InfiniLM/csrc/models/minimax_h3/h3_ordered_gate_qualification.hpp)

### 3.2 InfiniLM 模型与推理流程

| 改动位置 | 实现与作用 |
|---|---|
| [DiT 主干](../InfiniLM/csrc/models/minimax_h3/minimax_h3_transformer.cpp) | 在兼容的八卡布局下沿序列分片。各 Attention 层共用一条独立拷贝流，将输入传输与 QKV 投影重叠，按需拉取 Attention head 切片。本卡完成本地 MLP 和预测投影，末端分别汇聚低维视频和音频预测 |
| [Qwen 视觉注意力](../InfiniLM/csrc/models/qwen3_vl/qwen3_vl_attention.cpp) | 接入 NineToothed 注意力，并对符合资格的头维度使用填充布局 |
| [模型加载](../InfiniLM/python/infinilm/multimodal/minimax_h3.py) · [生成入口](../InfiniLM/examples/minimax_h3.py) | 条件编码器与 DiT 复用进程内通信器。RCCL 建连与 CPU 侧 VAE 准备并行，建连完成后并行加载模型权重。Qwen 词嵌入表由 rank 0 持有并广播查表结果。正式入口启用 BLAS 延迟创建和 DNN 首用初始化 |
| [静态 KV 缓存](../InfiniLM/python/infinilm/multimodal/minimax_h3_cache.py) | 统一管理静态注意力缓存，在 Hygon 设备流上组织初始化与更新 |
| [视频 VAE](../InfiniLM/python/infinilm/multimodal/minimax_h3_vae_parallel.py) · [生成入口](../InfiniLM/examples/minimax_h3.py) | 扩散结束后释放序列分片所用的临时权重副本。视频 VAE 按空间分块并行解码，音频解码与视频解码重叠，再完成 RGB 打包和 MP4 写入 |
| [音频内核](../InfiniLM/python/infinilm/multimodal/audio_kernels.py) | 使用 NineToothed JIT 执行 SnakeBeta，并复用编译计划 |

### 3.3 NineToothed 与 FlagTree

随仓 NineToothed 源码提供 Triton 内核生成与缓存能力。FlagTree 构建补丁使 profiler 遵循关闭选项、补足生成目标依赖，并将开发工具排除出默认构建目标。八卡正式启动直接安装固定 wheel。 [NineToothed 源码](../ninetoothed) · [FlagTree 构建补丁](../third_party/h3/patch_flagtree_build.py)

### 3.4 发布与构建脚本

| 职责 | 文件 |
|---|---|
| 节点环境、离线安装与工具链 | `h3_bootstrap.py`、`h3_pip.py`、`h3_repro_env.sh`、`h3_clang.sh`、`h3_dtk_nvcc.sh`、`h3_python_sdk.py`、`h3_python_sdk_cc.sh` |
| 编译配置与缓存 | `build_hygon.sh`、`h3_build_settings.py`、`h3_install_cache.py`、`h3_triton_cache.py` |
| H3 专用内核生成 | `build_h3_ninetoothed.py` 定义 AOT 特化形状和编译选项，调用 NineToothed 生成内核及 C 接口。原生算子和运行时派发在 InfiniCore |
| 暂存、运行与保存 | `h3_source_stage.py`、`h3_source_identity.py`、`h3_preflight.py`、`h3_submission_common.sh`、`h3_submission_record.py`、`h3_delivery.py` |

根目录的 `run_submission.sh` 是唯一推理入口。它校验输入，从 AFS 暂存源码和依赖，编译并生成成片。统一用例会自动调用官方比较器。成片、参数、评分和日志保存在 AFS 的 `songshanbei-contest/result/` 下。暂存、预留输出空间和保存期间每 10 秒提示阶段及已用时间。 [运行入口](../run_submission.sh) · [脚本目录](../scripts)

## 4. 八卡性能与质量

### 4.1 全流程实测

统一用例生成 768×928、124 帧、24 FPS，使用 50 步请求并实际执行 49 次 DiT。推理端到端计时包含模型加载、生成和 MP4 写入。各行记录当时的源码和运行条件。

| 测试 | 端到端推理（秒） | 模型加载（秒） | DiT 49 步（秒） | DiT 平均（秒/步） | 官方平均 SSIM |
|---|---:|---:|---:|---:|---:|
| 远端 `main` 文档收录的历史冷跑 | 713.249 | — | 411.476 | 8.397 | 95.826% |
| `ceba32e` 通信优化阶段 | 190.748 | — | 119.674 | 2.442 | 97.621% |
| `c09cbbf` 通信优化基线 | 176.374 | — | 116.027 | 2.368 | 96.998% |
| `2e48801` 序列并行 MLP 试验 | 173.581 | — | 109.304 | 2.231 | 97.337% |
| `0633846` 历史最快推理，复用 xmake 配置 | **141.185** | **24.155** | 94.254 | 1.924 | 97.394% |
| `b4b861c` 八卡复测 | 148.383 | 31.183 | **93.836** | **1.915** | 96.658% |
| `0cdeb52` 最近留存的空工作区复测 | 147.136 | 30.200 | 94.045 | 1.919 | 97.805% |

`0cdeb52` 复测从一键命令启动到官方比较结束并保存至 AFS 共 23 分 18 秒。官方尺寸和帧数通过，视频与 AAC 双声道音频完整解码，AFS 清单的 13 项产物均已回读。测量数据按原始运行版本列出，当前发布分支包含同一模型、算子与依赖，以及之后增加的启动阶段提示。 [运行产物字段](../README.md#获取结果)

### 4.2 单项历史对照

| 改进 | 对照结果 |
|---|---|
| HCU 线程内转置 `afece9f` | 单层从 32.49 降至 27.42 毫秒，DiT 累计从 154.168 降至 142.114 秒 |
| KV tile 64 行 `a1e3891` | 单层下降 4.79%，DiT 累计下降 2.48%，该轮 SSIM 96.488% |
| V 重排专用化 `ee438ab` | 最快夹具的算子中位耗时从 0.418 降至 0.172 毫秒，10 组导出配置与参考逐位一致 |
| 行分片 `7b054cd` | DiT 累计从 165.967 降至 154.168 秒 |
| 序列并行 MLP `2e48801` | 对照 `c09cbbf`，DiT 累计从 116.027 降至 109.304 秒，SSIM 97.337% |
| 静态 KV 流化 `c09cbbf` | 该组对照中，推理端到端从 189.456 降至 176.374 秒 |

单项数据来自对应版本和运行条件，适合用于比较该组对照的变化。

### 4.3 评测口径

已核对交付分支的官方比较器、首帧和参考视频与远端 `main` 的 `e557a4d` 使用相同 Git blob。统一用例的评分保存在 `compare/compare.log`，分阶段推理耗时保存在 `generation.log`。 [官方比较器](../InfiniLM/examples/minimax_h3_compare.py) · [参考用例](reference.md)

## 5. 后续改进

- 分开记录 AFS 暂存和首次编译耗时，定位冷启动中时间最长的环节。
- 优化权重分片读取和设备传输，减少各卡完成模型加载的时间差。
- 细分 Attention 跨卡传输、流间等待和算子耗时，继续增加可重叠的计算和通信。
- 细分视频 VAE 与成片写入耗时，扩大首帧、分辨率、帧数和音频质量的复验范围。
