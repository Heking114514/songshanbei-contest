# MiniMax-H3 FL2VA 八卡推理

## 八卡实测性能

决赛 FL2VA 统一用例于 2026 年 12 月 1 日在单节点 8 张海光加速卡（gfx936）上实测。生成规格为 768×928、124 帧、24 FPS，使用 50 步请求，DiT 实际执行 49 次迭代。三轮均通过官方比较器的分辨率和帧数检查。

| 测试 | 实测提交 | 端到端推理 | 模型加载 | DiT 平均 | 官方平均 SSIM |
|---|---|---:|---:|---:|---:|
| 历史最快推理（复用 xmake 配置） | `0633846` | **141.185 秒** | 24.155 秒 | 1.924 秒/步 | 97.394% |
| 八卡复测 | `b4b861c` | 148.383 秒 | 31.183 秒 | **1.915 秒/步** | 96.658% |
| 空工作区冷启动 | `b4b861c` | 154.842 秒 | 37.468 秒 | 1.919 秒/步 | **98.394%** |

端到端推理包含模型加载、生成和 MP4 写入。空工作区冷启动从开始编译到成片约 **18 分 20 秒**，从执行一键命令到评测结束并保存至 AFS 共 **21 分 44 秒**。

复现时，推理计时见本次结果目录的 `generation.log`，官方评分见 `compare/compare.log`。

## 上传和运行

在本地空目录中用 Bash 执行以下命令。从公开仓库克隆并切换到 `final_submission` 分支，再导出同一提交的发布文件。

```bash
(
  set -euo pipefail
  git clone --no-checkout --depth 1 --single-branch --branch final_submission \
    https://github.com/Heking114514/songshanbei-contest.git songshanbei-contest-git
  git -C songshanbei-contest-git switch final_submission
  mkdir songshanbei-contest
  git -C songshanbei-contest-git archive --format=tar HEAD | tar -xf - -C songshanbei-contest
)
```

在平台文件管理中打开个人 AFS 根目录，上传导出的 `songshanbei-contest/` 整个目录，包括隐藏文件。已有同名发布时，先备份旧目录，再回到 AFS 根目录上传。上传完成后，按下列目录树核对，`run_submission.sh` 应直接位于 `$IFAB_AFS_HOME/songshanbei-contest/run_submission.sh`。

```text
songshanbei-contest/
├── .gitattributes
├── .gitignore
├── .h3-release
├── README.md
├── REPRODUCE.md
├── UPLOAD.md
├── run_submission.sh
├── InfiniCore/
├── InfiniLM/
│   └── examples/
│       └── minimax_h3_compare.py
├── ninetoothed/
├── scripts/
├── inputs/
│   └── first_frame.png
├── reference/
│   ├── README.md
│   ├── case.json
│   └── reference_fl2va.mp4
├── requirements/
│   ├── h3_linux_cp311.lock.json
│   └── h3_linux_cp311.lock.txt
└── third_party/
    ├── h3/
    └── offline-wheels/
```

上面列出了发布目录的顶层结构和运行相关路径。运行后会自动创建 `result/`，保存成片、评测结果和日志。

在平台八卡独占 Bash 的初始目录执行以下命令，复现决赛 FL2VA 统一用例。

```bash
release="${IFAB_AFS_HOME:-$HOME}/songshanbei-contest"
bash "$release/run_submission.sh" \
  --model-path /public/home/aclsylqidf/shared/MiniMax-H3 \
  --gpus 0,1,2,3,4,5,6,7 \
  --first-frame "$release/inputs/first_frame.png" \
  --text 'A dog falls asleep' \
  --steps 50 --seed 42 --num-frames 124 --width 768 --height 928
```

`run_submission.sh` 是唯一生成入口。脚本自动准备离线依赖、编译源码、生成并检查成片，并将结果保存到 AFS。

输入校验通过后，终端会立即显示正在把源码和离线依赖暂存到计算节点。暂存、预留输出空间和保存结果时，每 10 秒刷新当前阶段和已用时间。这些阶段会自动进行，无需再次输入。

## 官方比较

**一键脚本会在决赛统一用例成片后自动调用原版 `InfiniLM/examples/minimax_h3_compare.py`。** 首帧文件内容、提示词、步数、随机种子、帧数和画布宽高均与统一用例一致时触发。终端显示 `H3_PHASE_BEGIN compare`，原始结果保存在本次运行目录的 `compare/compare.log`。

### 手动复跑比较

一键运行成功后，在同一个终端中按下面两步取得路径。手动比较会读取本次成片和随仓 PyTorch 参考，终端显示 `Size`、`Length` 和 `Average SSIM`。

**1. 取得本次结果目录 `run_dir`。** 在终端找到包含 `pipeline_rc=0 save_rc=0` 的 `H3_FORMAL_END` 行。先运行下面的命令，再把这一整行粘贴到提示符后，按回车。命令会提取 `afs=` 后的路径。

```bash
read -r -p '粘贴本次 H3_FORMAL_END 整行后回车: ' h3_receipt && run_dir="${h3_receipt##* afs=}" && printf 'run_dir=%s\n' "$run_dir"
```

**2. 取得节点工作目录 `node_root`。** 复制执行下面的命令。它读取本次结果旁的 `invocation.json`，取 `source_root` 的上一级目录，即一键运行打印的 `H3_NODE_ROOT`。

```bash
node_root="$(/usr/local/bin/python3 -c 'import json, sys; from pathlib import Path; receipt = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")); print(Path(receipt["source_root"]).parent)' "$run_dir/invocation.json")" && printf 'node_root=%s\n' "$node_root"
```

两个路径打印成功后，在同一个终端直接执行官方比较器命令。

```bash
PYTHONPATH="$node_root/work/python" /usr/local/bin/python3 -Bu \
  "${IFAB_AFS_HOME:-$HOME}/songshanbei-contest/InfiniLM/examples/minimax_h3_compare.py" \
  --tasks fl2va \
  --model-path /public/home/aclsylqidf/shared/MiniMax-H3 \
  --reference-fl2va-video "${IFAB_AFS_HOME:-$HOME}/songshanbei-contest/reference/reference_fl2va.mp4" \
  --infinilm-fl2va-video "$run_dir/result.mp4" \
  --output-dir /tmp/minimax-h3-compare
```

## 更换输入或生成参数

**运行决赛统一用例时，在平台八卡独占 Bash 中完整粘贴「上传和运行」的一键命令，按回车即可。** 统一首帧 `inputs/first_frame.png` 和评测用的 PyTorch 参考视频 `reference/reference_fl2va.mp4` 已随仓备好。

**请保留 `songshanbei-contest/` 的原始目录结构和文件名。** `run_submission.sh` 位于发布根目录，源码、`inputs/`、`reference/` 和离线依赖目录均保留在原位置。更换首帧时，把新图以新文件名放入 `inputs/`，例如 `inputs/my_first_frame.png`，再将一键命令里的 `--first-frame` 改为 `"$release/inputs/my_first_frame.png"`。

**更换用例只改对应的参数值。按一键命令逐项传参，每项传一次，不得多传、少传或漏传。缺少必填参数、漏填参数值、传入未列出的参数，或参数值不符合以下要求时，脚本会报错退出。**

- `--first-frame` 指向存在的非空图片，`--text` 填写带引号的非空提示词。
- `--steps` 填正整数，`--seed` 填整数。`--num-frames` 须在 124 至 345 之间，且满足 `17*n+5`。
- `--width` 和 `--height` 指定输出画布的宽高，均须为正的 32 倍数。
- `--model-path` 指向平台模型目录。`--gpus` 填写以逗号分隔的 4 或 8 个互不重复的可见设备序号。决赛复现使用一键命令中的八卡配置。

自定义用例生成并检查成片，跳过与统一参考视频的比较。

## 获取结果

终端打印 `pipeline_rc=0 save_rc=0` 表示运行和保存均成功。脚本默认在个人 AFS 的 `songshanbei-contest/result/` 下为每次运行创建独立目录，完整路径见终端末尾的 `afs=`。

| 文件 | 内容 |
|---|---|
| `result.mp4` | 24 FPS 成片，含 32 kHz AAC 双声道音频 |
| `compare/compare.log` | 统一用例的官方比较器原始输出，含 `Size`、`Length` 和 `Average SSIM` |
| `evaluation.json` | 统一用例的评测摘要 |
| `invocation.json` | 实际运行参数 |
| `workflow.log` | 本次运行日志 |
| `saved-manifest.json` | AFS 保存清单 |

填写决赛报告时，使用上面统一用例的一键命令作为复现指令，并将 `compare/compare.log` 中的 FL2VA 结果原样填入报告。

运行环境、依赖和实现见 [技术说明](REPRODUCE.md)。

## 第三方源码基线

决赛报告须列出各改动项目对应的公开仓库地址、分支和提交。下表记录本仓所用的上游源码基线和改动位置。

| 项目 | 上游基线或来源提交 | 本仓改动位置 |
|---|---|---|
| InfiniCore（`minimax-h3`） | [f32e2fbb2a9b2ca912b5711f4f3836c403196a74](https://github.com/InfiniTensor/InfiniCore/commit/f32e2fbb2a9b2ca912b5711f4f3836c403196a74) | [InfiniCore/](InfiniCore) |
| InfiniLM（`minimax_h3`） | [65deb91f840ebaef752d028fad2f3217ce0950f4](https://github.com/InfiniTensor/InfiniLM/commit/65deb91f840ebaef752d028fad2f3217ce0950f4) | [InfiniLM/](InfiniLM) |
| NineToothed（随仓源码基线） | [da3078814e92fbad1f45a90c446244bd680d4fad](https://github.com/InfiniTensor/ninetoothed/commit/da3078814e92fbad1f45a90c446244bd680d4fad) | [ninetoothed/](ninetoothed) |
| FlagTree（离线 wheel 源码） | [47970467c4d75a9cfffb84426383c7e7a9f2557a](https://github.com/flagos-ai/FlagTree/commit/47970467c4d75a9cfffb84426383c7e7a9f2557a) | [patch_flagtree_build.py](third_party/h3/patch_flagtree_build.py) |

NineToothed 首次导入的 165 个文件与该上游提交逐一比对，差异为两处 Triton 源码修改和一处换行格式。FlagTree wheel 来源、构建补丁和许可证见 [构建依赖说明](third_party/h3/README.md)。
