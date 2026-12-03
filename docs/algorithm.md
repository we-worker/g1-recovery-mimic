# G1 倒地起身算法与复现实验

## 策略与训练目标

跟踪与恢复共享动作解码器。跟踪端使用参考动作和本体观测历史，恢复端使用本体观测历史并屏蔽跟踪参考误差。训练更新共享解码器，不需要足底力作为策略输入。运行时按倒地检测、落稳、起身、站稳及混合交接推进，恢复期间参考时间继续前进。

- **落地回放与 BPTT。** 在仿真中推倒机器人，把落稳后的状态纳入复位分布。最终训练的落地回放参数为 `0.45`。策略通过世界模型展开 32 步，以时间反向传播优化恢复收益，终段不施加向上辅助力。
- **AMP 动作先验。** 将 `pm01_amp` 的两条起身动作重定向至 G1。327 个十帧专家窗口用于训练判别器，特征包含骨盆高度、根部姿态、局部线速度和角速度、关节角和关节速度。窗口完整处于恢复段且最后一帧骨盆低于 0.66 m 时，风格奖励参与 BPTT，权重为 `0.5`。判别器有独立的优化步骤，在策略反传时固定其参数，保留对状态的梯度。
- **低位支撑约束。** 用左右手脚碰撞胶囊到地面的间隙及其切向速度计算可微支撑分数。在低位、支撑不足且骨盆上升速度超过 0.45 m/s 时施加惩罚，权重为 `2.5`。评估另用 MuJoCo 竖直接触力识别持续承重。当前几何近似面向 G1 平地场景。

核心实现见 [`train.py`](../src/partymimic/train.py)、[`recovery_amp.py`](../src/partymimic/recovery_amp.py)、[`mdp.py`](../src/partymimic/mdp.py)、[`networks.py`](../src/partymimic/networks.py) 与 [`recovery.py`](../src/partymimic/recovery.py)。最后一次训练代码来自本地 PartyMimic 提交 `61960166031c0c3addc39f6ad4c31c7122d57d96`。发布标签对应 Viser 实际运行的源码快照，训练时的奖励实现以 `main` 为准。

## 数据与训练

[`motion_sha256.json`](../repro/motion_sha256.json) 保存四套原始实验输入的文件名和校验值。动作使用 G1 29 自由度顺序和 50 Hz 采样，NPZ 的最小字段为 `fps`、`joint_pos`、`body_pos_w` 和 `body_quat_w`，位姿四元数为 `wxyz`。

1. 从 [LAFAN1 G1 重定向数据](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/main/g1) 准备原始 CSV。用 `tools/data/prep_motions.py --format lafan --src <CSV目录> --out <NPZ目录>` 转换跟踪动作，`tools/data/prep_recovery.py <NPZ目录> <输出目录>` 提供起身切段与地面穿透修正。精确复现优先使用清单中的原始实验文件及其哈希。
2. `tracking` 对应 `data/tracking`，`joint` 对应 `data/joint`。后者包含运动跟踪和起身片段，并需要两条从 [pm01_amp 的 Recovery 数据](https://github.com/jiaanp/pm01_amp/tree/main/data/pm01/Recovery) 重定向到 G1 的 `getup_pm01_cycle1.npz` 和 `getup_pm01_cycle2.npz`。这两条处理后的历史文件需随实验数据另行提供。`held_out` 用于评估，`viser` 用于交互回放。
3. [`training.json`](../repro/training.json) 记录实际运行参数。跟踪阶段以随机参数初始化，后续阶段从本轮课程的 `last.pt` 接续。`amp_baseline` 和 `support_order` 从同一个仰卧精练输出起跑，可各自运行。`support_order` 训练 1000 步，发布权重取第 800 步。

从 `main` 在仓库根目录执行以下命令。`--dry-run` 可查看任一阶段命令。

```bash
uv sync --locked
git worktree add --detach ../g1-curriculum-source g1-curriculum-source
git worktree add --detach ../g1-amp-baseline-source g1-amp-baseline-source
for stage in tracking joint supine_refine; do
  uv run --no-sync python repro/train_stage.py "$stage" --source ../g1-curriculum-source || break
done
uv run --no-sync python repro/train_stage.py amp_baseline --source ../g1-amp-baseline-source
uv run --no-sync python repro/train_stage.py support_order
```

## 评估结果

| 相同落地状态下的指标 | 上一版 AMP | 增加支撑约束 |
| --- | ---: | ---: |
| 完成起身并重新接回跟踪 | 34/34 | 34/34 |
| 骨盆抬升前，手部持续承重 | 14/34 | 21/34 |
| 初始非俯卧，先翻为俯卧再抬升 | 3/24 | 8/24 |
| 骨盆上升峰速中位数 | 1.415 m/s | 1.158 m/s |
| 站稳时间中位数 | 1.62 s | 1.94 s |

72 次独立跟踪推击中，上一版有 40 次实际倒地，新版有 50 次，实际倒地后均成功接回。两版倒地样本集合不同。新版仰卧组的脚部承重前伸膝峰值仍偏高。上述结果均来自仿真。[逐项结果与输入哈希](../repro/results.json)。

切换至发布标签后，`tools/evaluate_live_push.py` 可复现实测推击矩阵。`tools/compare_recovery.py` 使用相同的缓存落地状态和统一跟踪器比较多个恢复策略，运行原始配对实验需要本机归档的共用跟踪器、落地状态和基线权重。评估入口和参数见标签下的 [`repro/evaluation.md`](https://github.com/we-worker/g1-recovery-mimic/blob/g1-recovery-amp-support-0800/repro/evaluation.md)。
