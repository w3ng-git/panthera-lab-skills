# Panthera Lab Skills

面向 Panthera 机器人实验的 Codex 技能集合。

| 技能 | 用途 |
| --- | --- |
| [panthera-lab](skills/panthera-lab/SKILL.md) | 查 A100 显存、训练进度和权重，对照实验配方，核对实机 RTC 日志与人工修正标签。 |

## 使用

在 Codex 中用 `$skill-installer` 安装此仓库的 `skills/panthera-lab`，再用 `$panthera-lab` 调用。

也可以在仓库根目录直接运行 CLI。

```sh
./skills/panthera-lab/scripts/panthera-lab --help
```

查询通过已有 SSH 配置在数据所在机器执行。训练别名、归档路径和 Python 环境由本机配置提供。[配置说明](skills/panthera-lab/references/setup.md)
