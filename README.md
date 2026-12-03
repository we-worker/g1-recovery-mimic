# G1 倒地起身与全身动作跟踪

Unitree G1 在 MuJoCo 仿真中跟踪全身动作，受推倒地后等待落稳，自主起身，站稳后接回仍在播放的跟踪指令。策略以 [PartyMimic](https://github.com/Roboparty/PartyMimic) 为基础，结合落地状态回放、世界模型梯度、AMP 专家动作和低位支撑约束。

| Git 引用 | 内容 |
| --- | --- |
| `main` | 最新训练代码、从随机初始化开始的分阶段训练配置、动作校验清单和评估结果 |
| `g1-recovery-amp-support-0800` | Viser 8087 对应的运行源码、第 800 步 EMA 权重及评估脚本 |
| `g1-curriculum-source` | 跟踪、联合训练和仰卧精练三阶段使用的源码 |
| `g1-amp-baseline-source` | 上一版 AMP 基线使用的训练源码 |
| `g1-recovery-bptt-0800` | 历史 BPTT 起身版本，标签指向 `9e3361f` |

## 回放第 800 步

使用 Linux 或 WSL、可用的 CUDA GPU 和 `uv`。从仓库根目录运行。`/path/to/g1_recovery_floor` 指向整理好的 G1 动作目录，清单位于 [`repro/motion_sha256.json`](repro/motion_sha256.json) 的 `viser` 项。

```bash
git switch --detach g1-recovery-amp-support-0800
uv sync --locked
uv run --no-sync --with 'viser==1.1.1' --with 'mjviser==0.0.14' \
  python tools/viser/viser_live_v2.py \
  --checkpoint checkpoints/g1_recovery_amp_support_0800.pt \
  --motion-dir /path/to/g1_recovery_floor --port 8087
```

打开 [本机 Viser](http://localhost:8087)，点击「复现推倒起身」。在本机已有 Viser 服务的情况下，可用 `--port` 选择空闲端口。动作准备、训练和评估方法见 [算法与复现实验](docs/algorithm.md)。

代码沿用上游 MIT 许可与第三方声明。动作数据由其来源分别授权，仓库提供文件名、哈希与转换入口。详见 [LICENSE](LICENSE) 和 [第三方声明](THIRD_PARTY_NOTICES.md)。
