# G1 全身跟踪与倒地起身

当前版本是 `g1-recovery-amp-support-0800`，对应 Viser 8087 的运行源码和第 800 步策略权重。系统在 MuJoCo 平地中执行全身跟踪，受推倒地后等待落稳，自主起身，站稳后接回仍在推进的参考动作。方法沿用 PartyMimic 的全身跟踪与可微世界模型，在恢复阶段加入两项训练信号。对抗式动作先验（Adversarial Motion Priors，AMP）学习专家在低位的动作分布，可微支撑惩罚约束机器人何时快速抬升骨盆。[PartyMimic 上游](https://github.com/Roboparty/PartyMimic) · [当前发布标签](https://github.com/we-worker/g1-recovery-mimic/tree/g1-recovery-amp-support-0800)

```mermaid
flowchart LR
    Track[全身跟踪] -->|检测到倒地| Settle[保持当前关节位置并等待落稳]
    Settle -->|连续 8 帧满足落稳条件| Recover[自主起身]
    Recover -->|连续 15 帧满足站稳条件| Blend[10 帧混合交接]
    Blend --> Track
```

## 1. 共享策略与运行时接管

跟踪和恢复共享同一个动作解码器，两路都使用最近 10 帧本体观测。跟踪路径还编码参考动作目标，并通过关节参考跳连输出基于参考关节位置的残差动作。恢复路径用关节位置和速度、惯性测量单元（IMU）的角速度和重力方向、上一控制动作生成关节目标，屏蔽参考特征，并关闭参考关节跳连。共享解码器参与策略优化。接触力用于仿真评估，策略和运行时切换均使用本体信息。[策略网络](../src/partymimic/networks.py) · [观测与奖励](../src/partymimic/mdp.py)

发布版本的切换逻辑在 50 Hz 控制循环运行，通过编码器进行踝部正运动学计算，再结合 IMU 重力方向和角速度估计相对地面高度和速度。等待落稳时控制器以当前关节位置为目标，参考时间继续推进。机器人连续 8 帧满足落稳条件才启用恢复分支。连续 15 帧满足站稳条件后，恢复动作与跟踪动作混合 10 帧。混合结束后，连续 25 帧满足未触发终止、全身位置均方误差低于 $0.12^2$ 平方米，才确认接回跟踪。[切换逻辑](https://github.com/we-worker/g1-recovery-mimic/blob/g1-recovery-amp-support-0800/src/partymimic/recovery.py) · [Viser 控制循环](https://github.com/we-worker/g1-recovery-mimic/blob/g1-recovery-amp-support-0800/tools/viser/viser_live_control.py)

## 2. 恢复训练目标

### 倒地回放与世界模型

训练在全身跟踪期间随机施加推击。`RecoveryDrill` 检测到受推倒地时，保存当时的仿真状态，包括姿态和速度，并为这一状态匹配恢复参考帧、记录中断时的跟踪指令位置。复位时按 `0.45 × 姿态权重` 采样已有记录，俯卧权重为 `0.3`，其他姿态为 `1.0`。这里保存的是触发倒地检测时的状态。部署端另行判断落稳时机，配对评估则从统一的落稳快照开始。[训练回放实现](../src/partymimic/recovery.py)

世界模型用仿真采样的状态转移更新。策略更新时在世界模型中展开 32 步，利用时间反向传播（Backpropagation Through Time，BPTT）优化折扣回报和末端价值，并使用仿真回放中的有效高回报动作做自模仿。恢复奖励保留动作跟踪项，并额外奖励骨盆抬升、躯干直立和站稳。策略反传时世界模型、价值网络与 AMP 判别器的参数保持固定，梯度仍经由这些模块传回策略。各模块按自己的训练目标更新。最终支撑阶段的向上辅助力为 0 N。[训练循环](../src/partymimic/train.py) · [策略目标](../src/partymimic/objective.py)

### AMP 专家动作先验

使用 `pm01_amp` 的 `data/pm01/Recovery`，将两条动作重定向到 G1，得到 `getup_pm01_cycle1.npz` 和 `getup_pm01_cycle2.npz`。两条轨迹提供 327 个十帧专家窗口。每帧特征包含骨盆高度、机身坐标中的世界竖直方向、局部线速度和角速度、关节位置和速度。窗口按专家数据的统计量标准化后送入判别器。判别器以最小二乘拟合专家标签 `+1` 和策略标签 `−1`，并对专家样本施加梯度惩罚。[专家原始动作](https://github.com/jiaanp/pm01_amp/tree/main/data/pm01/Recovery) · [判别器与特征实现](../src/partymimic/recovery_amp.py)

令 $D(w_t)$ 为判别器对以第 $t$ 帧结束的窗口给出的分数。窗口十帧均处于恢复段，且末帧骨盆高度低于 0.66 m 时，使用以下风格奖励。其余窗口的风格奖励为零。

$$
r_{\mathrm{AMP},t} = \operatorname{softplus}\!\bigl(D(w_t)\bigr)-\operatorname{softplus}(-1).
$$

训练将该项按 `0.5 × 控制步长` 加入 BPTT 回报。判别器给连续状态的组合评分，因此专家提供的是低位动作先验，无需在运行时指定一条起身轨迹。

### 低位支撑惩罚

用 G1 手脚碰撞胶囊的地面间隙 $d_i$ 和切向速度 $u_{i,xy}$ 构造第 $i$ 个部位的支撑分数 $c_i$。胶囊靠近地面且切向运动较慢时，分数较高。

$$
c_i = \sigma\!\left(\frac{0.018-d_i}{0.012}\right)
      \exp\!\left(-\frac{\lVert u_{i,xy}\rVert^2}{0.45^2}\right).
$$

手脚共同支撑分数 $s_{hf}$ 取手部分数最大值与脚部分数最大值的乘积。双脚支撑分数 $s_{ff}$ 取两脚分数的乘积，再乘以由胸部朝向决定的门控。整体支撑分数为 $s=1-(1-s_{hf})(1-s_{ff})$。令 $h$ 为骨盆高度、$v_z$ 为骨盆向上速度，低位快速抬升惩罚为

$$
L_{\mathrm{rise}} = \sigma\!\left(\frac{0.61-h}{0.045}\right)(1-s)
   \operatorname{clamp}(v_z-0.45,0,1.5)^2.
$$

恢复奖励扣除 $2.5\,L_{\mathrm{rise}}$，再统一按控制步长缩放。AMP 提供连续动作的风格信号，支撑项直接压低低位、支撑不足时的骨盆快速抬升收益。仿真评估另外使用 MuJoCo 的竖直接触力测量实际承重。[支撑计算与奖励实现](../src/partymimic/mdp.py)

## 3. 数据与训练课程

| 阶段 | 迭代次数 | 初始化与目标 |
| --- | ---: | --- |
| `tracking` | 4000 | 随机初始化，学习全身参考跟踪 |
| `joint` | 6000 | 接续本轮 `tracking`，联合训练跟踪与受推恢复 |
| `supine_refine` | 2400 | 接续本轮 `joint`，增加仰卧恢复的教师样本权重 |
| `support_order` | 1000 | 接续本轮 `supine_refine`，启用倒地回放、AMP、低位支撑惩罚，发布第 800 步指数滑动平均（EMA）权重 |
| `amp_baseline` | 2400 | 独立对照分支，同样接续本轮 `supine_refine`，启用倒地回放与 AMP，配对评估使用其第 800 步权重 |

`tracking` 使用 `data/tracking`，其余阶段使用 `data/joint`。训练从本轮随机初始化的跟踪器开始，后续阶段使用本轮产物。完整启动参数和数据校验值随仓库保存。[阶段配置](../repro/training.json) · [动作文件与校验值](../repro/motion_sha256.json)

跟踪数据来自 LAFAN1 的 G1 重定向版本。可用 `tools/data/prep_motions.py --format lafan --src <CSV目录> --out <NPZ目录>` 转换跟踪动作，再用 `tools/data/prep_recovery.py <NPZ目录> <输出目录>` 切出起身片段并校正地面穿透。动作按 G1 29 自由度顺序组织，采样率为 50 Hz。NPZ 的最小字段为 `fps`、`joint_pos`、`body_pos_w` 和 `body_quat_w`，四元数顺序为 `wxyz`。两条已重定向的 PM01 专家轨迹需从实验归档取得。需要精确复现时，使用清单对应的原始处理后文件。[LAFAN1 G1 数据](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/main/g1) · [转换脚本](../tools/data/prep_motions.py) · [恢复切段脚本](../tools/data/prep_recovery.py)

## 4. 评估结果

### 相同落稳快照的配对比较

两版从相同的 34 个落稳状态开始，并使用同一个跟踪控制器。站稳和接回跟踪分别计数。脚部持续承重要求竖直接触力至少约 39.25 N 并连续达到 3 帧，手部持续承重以至少一只手达到约 19.62 N 并连续达到 3 帧判定。表中的抬升时刻取骨盆比初始快照抬高 20 cm 的第一帧。速度和时间取逐例统计的中位数。[配对评估脚本](https://github.com/we-worker/g1-recovery-mimic/blob/g1-recovery-amp-support-0800/tools/compare_recovery.py)

| 指标 | AMP 基线 | AMP + 低位支撑 |
| --- | ---: | ---: |
| 站稳 | 34/34 | 34/34 |
| 接回全身跟踪 | 34/34 | 34/34 |
| 抬升前手部持续承重 | 14/34 | 21/34 |
| 抬升前出现俯卧姿态（初始非俯卧） | 3/24 | 8/24 |
| 抬升前至少一只脚持续承重 | 24/34 | 24/34 |
| 站稳前骨盆上升峰速中位数 | 1.415 m/s | 1.158 m/s |
| 站稳时间中位数 | 1.62 s | 1.94 s |
| 脚部承重前伸膝峰速中位数 | 5.078 rad/s | 7.265 rad/s |

在这组配对样本中，新版更常在抬高骨盆前形成手部承重，也更常从非俯卧转到俯卧。骨盆上升峰速下降约 18%，站稳中位时间增加 0.32 s。脚部承重前伸膝峰速仍上升，因此改善主要体现在低位抬升与支撑时序。[逐项结果](../repro/results.json)

### 跟踪过程中在线推击

两版各执行 72 次在线推击。AMP 基线实际倒地 40 次并接回 40 次，当前版实际倒地 50 次并接回 50 次。两版实际倒地的样本集合不同，配对表用于比较相同初态下的起身过程。以上结果覆盖 MuJoCo 平地仿真。[推击参数](../repro/kick_cases.json) · [在线评估脚本](https://github.com/we-worker/g1-recovery-mimic/blob/g1-recovery-amp-support-0800/tools/evaluate_live_push.py)

## 5. 复现入口

### 回放发布模型

在 Linux 或 WSL 中使用 CUDA 和 `uv`。从仓库根目录运行。`/path/to/g1_recovery_floor` 对应动作清单中的 `viser` 组。

```bash
git switch --detach g1-recovery-amp-support-0800
uv sync --locked
sha256sum -c repro/checkpoint.sha256
uv run --no-sync --with 'viser==1.1.1' --with 'mjviser==0.0.14' \
  python tools/viser/viser_live_v2.py \
  --checkpoint checkpoints/g1_recovery_amp_support_0800.pt \
  --motion-dir /path/to/g1_recovery_floor --port 8087
```

打开 Viser，点击「复现推倒起身」。[Viser 8087](http://localhost:8087)

### 训练当前版本

在 `main` 的仓库根目录准备 `data/tracking` 和 `data/joint`，然后依次执行以下命令。给任一 `train_stage.py` 命令追加 `--dry-run` 可打印完整训练参数。`main` 的训练代码归档自原 PartyMimic 提交 `61960166031c0c3addc39f6ad4c31c7122d57d96`。[训练入口](../repro/train_stage.py) · [阶段配置](../repro/training.json)

```bash
uv sync --locked
git worktree add --detach ../g1-curriculum-source g1-curriculum-source
uv run --no-sync python repro/train_stage.py tracking --source ../g1-curriculum-source &&
uv run --no-sync python repro/train_stage.py joint --source ../g1-curriculum-source &&
uv run --no-sync python repro/train_stage.py supine_refine --source ../g1-curriculum-source &&
uv run --no-sync python repro/train_stage.py support_order
```

复现 AMP 对照时，从同一个 `supine_refine` 输出运行基线阶段。

```bash
git worktree add --detach ../g1-amp-baseline-source g1-amp-baseline-source
uv run --no-sync python repro/train_stage.py amp_baseline --source ../g1-amp-baseline-source
```

### 运行评估

在 `g1-recovery-amp-support-0800` 标签下，`tools/evaluate_live_push.py` 使用 `held_out` 动作和仓库内的推击矩阵评估在线接回。`tools/compare_recovery.py` 接收共同跟踪器、落稳状态缓存与待比较的恢复权重。重现原配对实验时，从实验归档取得共同跟踪器、落稳状态缓存和第 800 步 AMP 基线权重，并对照结果文件内的 SHA-256。[评估命令](https://github.com/we-worker/g1-recovery-mimic/blob/g1-recovery-amp-support-0800/repro/evaluation.md) · [评估输入校验值](../repro/results.json)
