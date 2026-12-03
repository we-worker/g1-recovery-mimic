# 第 800 步恢复策略评估

此标签保存 Viser 8087 的源码及 EMA 推理权重。训练实现见 [main 分支](https://github.com/we-worker/g1-recovery-mimic/tree/main)。原始配对结果和输入哈希见 [`results.json`](results.json)。

```bash
uv sync --locked
sha256sum -c repro/checkpoint.sha256
uv run --no-sync python tools/evaluate_live_push.py \
  checkpoints/g1_recovery_amp_support_0800.pt --motion-dir /path/to/held_out
```

配对比较从相同缓存落地状态启动，所有策略使用同一跟踪器。以原实验文件执行下列命令，其中 `shared_tracker.pt`、`fall_snapshots.pt` 和 `amp_baseline_0800.pt` 分别对应结果文件中的 `shared_tracker`、`fall_snapshots` 和 `amp_baseline`。`--policy` 的第一项作为比较基线。

```bash
uv run --no-sync python tools/compare_recovery.py \
  --tracker /path/to/shared_tracker.pt \
  --fall-snapshots /path/to/fall_snapshots.pt \
  --motion-dir /path/to/held_out --trace-output paired_traces.pt \
  --policy accepted_0800 /path/to/amp_baseline_0800.pt \
  --policy support_0800 checkpoints/g1_recovery_amp_support_0800.pt
```
