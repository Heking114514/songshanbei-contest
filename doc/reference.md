# FL2VA 参考视频

`reference/reference_fl2va.mp4` 为官方 legacy 后端生成的完整参考视频，对应 `inputs/first_frame.png`、提示词 `A dog falls asleep`、随机种子 42、50 步请求及 124 帧。

`reference/case.json` 保存输入、生成参数、视频规格与参考端运行配置。参考端使用 `math_bf16`，`reference_max_heads` 为 4。 [用例参数](../reference/case.json)

按仓库 README 的命令传入首帧和生成参数。输入匹配公开用例时，脚本在生成和规格检查后自动调用官方比较器，将新成片与参考视频比较。 [上传和运行](../README.md#上传和运行)
