# MiniMax-H3 环境与运行说明

上传、启动和产物获取见 [README](README.md#上传和运行)。

## 运行环境与目录

平台环境为 Linux x86_64、CPython 3.11.9、PyTorch 2.9.0/HIP 6.3、DTK/gfx936，并提供共享 MiniMax-H3 权重。脚本使用平台 PyTorch，自动安装仓库内的 Python 依赖和构建工具，无需手工激活环境。

AFS 保存上传的仓库与最终结果。环境、原生库和编译对象位于节点盘；节点目录在初始 `workspace` 内自动创建：

| 节点目录 | 内容 |
|---|---|
| `source/` | 源码与编译对象 |
| `work/venv/`、`work/python/` | Python 入口与依赖 |
| `work/downloads/` | 从仓库复制的 59 个 wheel |
| `work/install/` | 本轮构建的原生库 |
| `work/toolchain/`、`work/xmake/`、`work/jit/` | 编译工具与 JIT 缓存 |
| `runs/` | 本次节点产物，完成后保存到 AFS |

同节点、同源码目录重试可复用环境与未变化的编译对象。依赖锁或平台版本变化时，使用新的节点工作目录。每次运行在 `songshanbei-contest/result/` 下使用独立的 AFS 结果目录。编译默认请求 120 并发，进程上限较低的节点会自动限流。构建日志记录请求值、实际并发和进程上限。

## 源码目录

| 路径 | 内容 |
|---|---|
| run_submission.sh | 唯一运行入口，接收 README 中的全部参数 |
| scripts/ | 源码暂存、离线安装、编译、验收和结果保存 |
| InfiniLM/ | FL2VA 流程、模型和分布式推理引擎 |
| InfiniCore/、ninetoothed/ | 原生算子、设备通信和内核编译 |
| requirements/、third_party/ | 离线依赖锁定清单与安装包 |
| inputs/、reference/ | 公开用例首帧、参数和参考成片 |

## 依赖与实现

- Python 依赖位于 `third_party/offline-wheels/`，文件名、版本和大小见 [依赖清单](requirements/h3_linux_cp311.lock.json)。运行时只从本地文件安装，缺失文件直接报错。
- HCU FlagTree、clang/lld 和 xmake 位于 `third_party/h3/`，用途、来源与许可见 [构建依赖说明](third_party/h3/README.md)。
- [CPython 3.11.9 头文件归档](third_party/h3/python-3.11.9-headers.tar.gz)供原生构建和音频 JIT 使用，构建时根据平台解释器生成 `pyconfig.h`。
- DiT 使用 InfiniLM/InfiniCore 和 NineToothed AOT。兼容的 Hygon 八卡布局自动启用序列分片，使用独立的拷贝流将 Attention 输入传输与 QKV 投影重叠，再通过同一拷贝流拉取各卡需要的 Attention head 切片并重排。各卡计算本地序列的 MLP 和最终预测，只聚合视频和音频预测。其他布局使用原有张量并行或行分片路径。
- Hygon 启动时，条件编码器与 DiT 复用进程内通信器。RCCL 建连与 CPU 侧 VAE 加载并行，建连后并行搬运权重与预热 BLAS。Qwen 词嵌入表由 rank 0 持有并广播查表结果。正式入口启用 BLAS 延迟创建和 DNN 首用初始化。
- DiT 扩散完成后释放序列分片所需的临时权重副本，为视频解码回收显存。音频 SnakeBeta 使用 NineToothed JIT，条件编码、VAE 和调度沿用 PyTorch/Diffusers。
