# HD-1910 BAM 训练基线（Cerik）

> 物理特性 → 训练参数的完整对照（含测量方法与导入位置）见
> [训练参数与物理特性对照手册.md](训练参数与物理特性对照手册.md)。

本仓默认的 XL330 任务（`Mjlab-*-MicroDuck`）**不匹配** Radxa Zero 3W + Feetech HD-1910
硬件。`hd-1910` 分支增加 `-HD1910` 任务族（12 个 task id），并把 `scripts_cui/train_all.py`
指到它们。实现只有三处：

| 位置 | 作用 |
|---|---|
| `bam/params/feetech_hd1910_7_4V/m6.json`（**在 BAM 仓**） | LuwuDynamics 公开的 M6 参数，逐字节原样（SHA 固定），随包分发 |
| `src/mjlab_microduck/robot/hd1910_actuators.py` | 执行器配置（`motor_name` / `model` + 电压 + 延迟） |
| `src/mjlab_microduck/tasks/microduck_hd1910_env_cfg.py` | 换执行器 + 伺服相关 DR，**只作用于 HD-1910 任务** |

> 前提：BAM 钉在分支 **`feetech_hd1910`**（Rhoban/bam `main` + 这个模型 + XL330 金属齿）。
> 不再需要 `FeetechBamActuator` 子类——`main` 的 `STS3215Actuator` 是 `stateful` 的，
> `q_target_smooth` 会在第一次 `compute_control` 时惰性建出来。

## 参数与来源

| 项 | 值 | 可信度 |
|---|---|---|
| 电机模型 | BAM 自带 `params/feetech_hd1910_7_4V/m6.json` | **高** — LuwuDynamics 公开辨识原样（SHA 固定） |
| `kp_fw` | **5.0** | **中高** — 与该 JSON 配套；≠ 官方 BAM kp=32，≠ robotd P≈100 |
| `vin_range` | **(6.6, 8.4)** | **高** — 规格书上限 8.4 V + robotd `BATTERY_EMPTY_V=6.6`（可用包络，不是 4 V 化学下限） |
| `vin_min` | **6.0** | **高** — 压降后地板，与 robotd `voltage_adapt` 下限一致 |
| `vin_drop_resistance_range` | **(0, 0.124752) Ω** | **中** — Luwu 的 `0.2 V/Nm × kt`；本仓 BAM 分支用电阻写法 |
| 命令延迟 | **3–6** sim steps（15–30 ms） | **中高** |
| 策略接口 | 50 Hz，**65 → 15**（`mouth-v1`，嘴是第 15 个动作），`action_scale=1.0` | **高** — 板端 robotd 仍是 61/14，见文末 |
| 几何 / 质量 | 2026-12 最终 CAD（16 body、含电池、**820.7 g**） | **高** |
| 舵机刚度 | `kp_fw=5`，DR **(0.5, 2.0)** | **中** — 实机 P 未标定 |
| 部署 | `action_scale/head_lowpass/legs_lowpass = 1.0` | **高** |

### 质量偏差为什么必须靠 DR 覆盖

MJCF 名义整机 **820.7 g**（`robot_walk.xml` 各 body 实算，XL330 18 g/颗）。HD-1910 单只
**21 ± 2 g**：

```
系统偏差  15 颗 × (+3 g)          = +45 g   →  866 g
单颗离散  15 颗 × (±2 g)          = ±30 g   →  836 – 896 g
真机 / 名义                        = 1.02 – 1.09
```

XL330 配方里的 `(0.95, 1.05)` 只作用在 `trunk_base`（220 g / 821 g），对整机只有
**±1.35 %**，覆盖不到上面这段。HD-1910 任务因此做两件事：把范围放到 `(0.98, 1.12)`，
并去掉 `body_names` 限制——覆盖 804 – 919 g，把真机包住。

没有改 MJCF 的刚体质量：那要重算每个含舵机 body 的质心与惯量，收益远小于用 DR 覆盖。
**装机后实称若与 21 g 差得多，应回来改这一段。**

### 增益 DR 为什么打开

板上等效 P = `policy.gain × bus.feetech.p_scale`，从未与 `kp_fw` 标定过
（实测 `runKp=100`，而 `kp_fw=5`）。训练里关掉 KP DR 等于**零容差**去面对一个
数量级不确定的真机参数。现取 `(0.5, 2.0)`，覆盖等效 P = 2.5 – 10。
**上板前必须把板上 P 拉进这个区间**，否则 DR 再宽也没用。

## 规格书指标：改了什么 / 故意不改什么

HD-1910-C001 规格书条目对训练与安全的用法：

| 规格书 | 对训练/安全的作用 | 本仓处理 |
|---|---|---|
| 工作电压 4–8.4 V；典型 4.8/6/7.4 | 决定仿真电压 DR 与板上电压自适应钳位 | **已调** `vin_range=(6.6,8.4)`、`vin_min=6.0`；runtime clamp 上限 **8.4**（见 microduck） |
| 空载速度 @7.4 ≈ 0.088 s/60°（≈11.9 rad/s） | 校验真实带宽；**不是** BAM `max_velocity` | **不改** JSON 的 `max_velocity=100`（只用于关掉目标斜率限幅） |
| 空载/额定/堵转电流 | 台架过流保护与健康监控；BamActuatorCfg 无对应字段 | **文档常量**；保护仍走舵机 EEPROM |
| 堵转 15 kg·cm、Kg=7.5 kg·cm/A | 与 BAM 拟合 `kt` 量级对照（≈0.74 N·m/A） | **不覆盖** JSON `kt`（辨识参数化不同） |
| 齿轮虚位 ≤0.5° | 真机回差上界 | **不把** backlash 训练 DR 收到 0.5°（仍用更大 DR 更鲁棒） |
| 中位 2048、0.088°/step | 运行时角度换算 | **已匹配**；训练侧无额外旋钮 |
| 出力轴/螺丝 | 纯机械 | 不影响 RL |

此前 Luwu 窄带 `(7.4, 8.0)/vin_min=7.0` **从不覆盖** 中低电量；实机 2S 会掉到 6.6–7.4，
策略没见过会偏硬/抽风。按规格书上限 + robotd 空包络放宽，是为了 sim2real 电压一致性。

## 仿真回归：两个测试

都是在踩了坑之后加的，都**能跑 CPU**（MuJoCo Warp 有 CPU 后端，只是慢；这套约 30 s/测试）。

### 1. `tests/test_hd1910_stance.py` — 站姿必须真的是平衡点

AGENTS.md §2 要求：目标姿态要「从带噪声的初始状态保持 3 s，并且**看倾角**，不只看
高度」——只记 z 的测试会把已经倒下的机器人当成「稳稳站着」。

做法：固定 7.4 V、无压降、无 DR、无推力、基座倾角 ±0.01 rad，零动作（= HOME）保持
150 步，断言最大倾角与躯干高度。同时有一条反向断言：**把电压砍到 3.7 V（等效扭矩减半）
姿态必须明显变差**，否则这个测试对"舵机被限扭"这类故障是瞎的。

实测基线（2026-12-09，本机 CPU，4 环境，seed 7）：

| | 最大倾角 | 躯干 z |
|---|---|---|
| 本仓当前 | **4.68 / 3.68 / 4.65 / 4.69°** | **0.1156 – 0.1158 m** |
| 旧分支（同一个 HD-1910 执行器、旧模型） | 4.18 / 6.11 / 5.88 / 4.83° | 0.1153 – 0.1157 m |

断言边界是 **倾角 < 8°、z ∈ [0.110, 0.120] m**：真回归（倒下）第一秒就会超过 10°，
下沉的会掉到 0.10 m 以下。

> 改了执行器参数、MJCF 质量或电压包络，**都要重跑并更新上面这张表**。
> 倾角显著变大 = 新参数让站姿不再是平衡点。

### 2. `tests/test_hd1910_rollout.py` — 执行器的运行状态是对的

`test_hd1910_cfg.py` 只读配置，看不到执行器的**运行状态**。HD-1910 曾因此在旧分支上
**完全无法构建**：

```
AttributeError: 'STS3215Actuator' object has no attribute 'q_target_smooth'
```

原因：BAM 的 `STS3215Actuator` 只在 `load_log()` 里创建 `q_target_smooth`，而 mjlab 从不
调用它；`compute_control` 却直接读它。任何 `ManagerBasedRlEnv(cfg)` 都会在第一步之前抛错，
配置测试完全看不出来。旧分叉为此加了 `FeetechBamActuator` 子类；现在这件事由 BAM
本身负责（`main` 的 `STS3215Actuator` 是 `stateful` 的），本仓不再需要它。

该测试覆盖：obs 形状 `(4, 65)`、动作维 15、`q_target_smooth` 在**部分 reset** 时只清被
重置的世界（其余保留），以及 20 步 NaN-free 步进（中途重置一个环境）。

```bash
uv run --with pytest python -m pytest tests/test_hd1910_cfg.py tests/test_hd1910_rollout.py \
                                      tests/test_hd1910_stance.py -q
```

## 入口

| 用途 | Task ID |
|---|---|
| 平地走路 | `Mjlab-Velocity-Flat-MicroDuck-HD1910` |
| VelStand（走 + 摔倒恢复 + 身体姿态） | `Mjlab-VelStand-Flat-MicroDuck-HD1910` |
| 起身 / 坐站 / 叼物 / 踢球 / 滚翻 | 同名 + `-HD1910` |

```bash
uv run list-envs | findstr HD1910
uv run train Mjlab-Velocity-Flat-MicroDuck-HD1910 --env.scene.num-envs 64 --agent.max_iterations 5
uv run python scripts_cui/train_all.py --dry-run
```

## 必读限制

1. **旧 XL330 / 旧 61/14 checkpoint 不要续训**（布局和电压 DR 都变了）。
   同理：**BAM 不能退回 `xl330m288t-mg-rl` 之前的版本**，否则 `q_target_smooth` 的
   `AttributeError` 会回来，而这个子类已经不在了。
2. **`kp_fw=5` ≠ 板上 Feetech P**；板上仍是 `gain` × `p_scale`。
   **上板前**把板上等效 P 调进 DR 区间 (0.5, 2.0) × `kp_fw` = **2.5 – 10**：
   ```bash
   sudo robotctl configure     # policy.gain = 12    →  P = 12 × 0.5 = 6
   sudo systemctl restart robotd
   ```
3. **本分支导出的策略是 65/15，板端 robotd 仍是 61/14**
   （`duck-ipc-proto::POLICY_OBS_LEN / POLICY_ACTION_LEN`）：在 robotd 升到 `mouth-v1`
   布局之前，65/15 的 ONNX 会被**拒绝加载**。这是当前唯一挡在上板前面的东西。
4. 换执行器或电压包络后必须重训并重新导出 ONNX。
5. **改了舵机参数 / MJCF 质量 / 电压包络，先跑三个测试再开训**。
   站姿基线变了就是参数变了；环境构建不过就是 BAM 版本漂移了。
