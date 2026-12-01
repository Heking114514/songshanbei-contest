# H3 固定第三方构建依赖

仓库在 `third_party/offline-wheels/` 提供 59 个 Python wheel，在 `third_party/h3/` 提供 HCU 编译后端和构建工具。运行入口自动从随仓文件准备依赖。 [工具清单](../third_party/h3/manifest.json) · [Python 依赖锁](../requirements/h3_linux_cp311.lock.json)

安装流程检查文件存在性、大小、归档格式、CRC 和可运行版本。H3 原生库由源码编译，JIT 缓存在计算节点生成。

| 文件 | 字节数 | 用途 |
|---|---:|---|
| `python-3.11.9-headers.tar.gz` | 221,723 | CPython 头文件、配置模板和许可证 |
| `flagtree-0.7.0+hcu3.6-cp311-cp311-linux_x86_64.whl` | 72,231,003 | CPython 3.11 / Linux x86_64 的 HCU 编译后端 |
| `hcu-jit-clang18-minimal.tar.gz` | 74,463,838 | clang-18、lld 及相对链接 |
| `xmake-v3.0.3.gz.run` | 3,030,123 | xmake 3.0.3 源码回退工具 |
| `xmake-bundle-v3.0.3.linux.x86_64` | 2,761,352 | 优先使用的官方自包含 xmake 工具 |

## FlagTree 来源与构建补丁

FlagTree 固定使用上游提交 `47970467c4d75a9cfffb84426383c7e7a9f2557a`。 [上游提交](https://github.com/flagos-ai/FlagTree/commit/47970467c4d75a9cfffb84426383c7e7a9f2557a)

构建补丁使 profiler 遵循关闭选项、补足生成目标的依赖，并将开发工具设为 `EXCLUDE_FROM_ALL`。正式启动安装 `third_party/h3/` 中的固定 wheel。 [构建补丁](../third_party/h3/patch_flagtree_build.py) · [FlagTree 许可证](../third_party/h3/LICENSE.flagtree)

## JIT 工具链与 xmake

clang/lld 来自厂商镜像 `harbor.baai.ac.cn/flagtree/flagtree-hcu-py310-torch2.10.0-dtk26.04-ubuntu22.04`。脚本将工具展开到节点，按清单核对大小，并使用平台 DTK。 [LLVM 许可证](../third_party/h3/LICENSE.llvm)

xmake 优先使用官方 v3.0.3 Linux x86_64 自包含工具，必要时用随仓 v3.0.3 源码工具构建安装。 [自包含工具](https://github.com/xmake-io/xmake/releases/download/v3.0.3/xmake-bundle-v3.0.3.linux.x86_64) · [源码工具](https://github.com/xmake-io/xmake/releases/download/v3.0.3/xmake-v3.0.3.gz.run) · [xmake 许可证](../third_party/h3/LICENSE.xmake)

运行及产物说明见仓库入口。 [README](../README.md)
