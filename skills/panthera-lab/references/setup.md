# 本地配置

技能目录包含 CLI 和远端探针。Mac 用 Python 3 运行 CLI，通过已有 SSH 配置连接 `4A100`、`6A100` 和 `jixiebi`。4A100 优先经 jixiebi 跳转，6A100 优先直连。常规查询使用数据所在机器的 Python 3。标签核对还使用 NumPy。

在 `~/.config/panthera-lab/config.json` 保存本机的实验别名、源归档和 NumPy 环境。若设置了 `XDG_CONFIG_HOME`，使用该目录下的 `panthera-lab/config.json`。下面的路径按现场部署替换。

```json
{
  "runs": {
    "noisy20k": "4A100:/path/to/noisy-run"
  },
  "v5_requests": "~/experiments/example/inputs/pi05_v5_requests.npz",
  "numpy_python": {
    "jixiebi": "/path/to/collection-env/bin/python",
    "4A100": "/path/to/training-env/bin/python"
  }
}
```

- 训练参数可以直接用 `4A100:/绝对路径` 或 `6A100:/绝对路径`，也可以在 `runs` 里留短别名。支持 Direct/Noisy 的 `reports/preflight.json` 和 V5 的 `run_config.json`。有 clean 和 noisy 两组的目录需指定对应子目录。
- `v5_requests` 配置 `labels v5` 的数据源。可直接给请求归档的 NPZ 路径。`--jobs-root` 可指定来源日志目录。未配置远端 NumPy 解释器时使用远端的 `python3`。
- 实机日志来自 jixiebi 上的 `~/Dual_Arm_Data_Collection/viewer/.viewer/jobs`。可用会话唯一前缀或 trace 路径定位一轮。已结束会话的摘要缓存在 Mac 上。需要重读时加 `--refresh`。
