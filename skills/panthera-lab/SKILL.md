---
name: panthera-lab
description: 查询 Panthera 的 A100 显存、训练进度和权重，对照实验配置，分析实机 RTC 日志和人工修正训练标签。
---

# Panthera 实验排查

优先运行对应子命令。使用 Mac 上的 `panthera-lab`，也可直接执行与本文件同目录的 `scripts/panthera-lab`。工具通过 SSH 在数据所在机器计算，只返回摘要。需要脚本间传递结果时加 `--json`。

| 用户要查什么 | 用哪个命令 |
| --- | --- |
| 4A100 和 6A100 哪些卡可用 | `panthera-lab gpu` 默认显示两台机器的物理卡 0–3，并列出显存低于 200 MiB 的卡。可指定主机和 `--below`。 |
| 训练进度、退出结果或权重位置 | `panthera-lab status <run>`。用户要求等目标步数时加 `--at-step`。 |
| 两次训练是否控制变量 | `panthera-lab compare <run-a> <run-b>` |
| 模型实机卡住、抖动或不动 | `panthera-lab jobs` 找会话，再用 `panthera-lab trace <job>` 查实际执行间隔、RTC 合并和关节命令拒绝。 |
| 人工修正去哪了、单网络学的是否为实际下发动作 | `panthera-lab labels v5 --against <run>` |

- 用实测显存回答占用情况。已知的团队预留以用户当次约束为准。
- 训练状态以日志、进程和退出回执为依据。最终权重以实际存在的 checkpoint 为准。报告实验一致性时，保留 `compare` 显示的差异与证据缺项。
- 解读实机摘要时，区分 RPC 合并拒绝和关节命令拒绝。右臂有运动命令指关节目标发生变化。实际位移需查状态反馈。
- `labels` 核对有效窗口的原始下发动作，并统计人工修正的去向。涉及归一化张量、部署或实时推理的结论，查对应环节的证据。

遇到异常时，按摘要里的路径和索引只读相关回执或日志段。需要配置本机的 SSH 入口、训练别名或解释器时，读 [本地配置](references/setup.md)。
