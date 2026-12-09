# doc_cerik —— 本机（Radxa Zero 3W + 15× HD-1910）的训练与上板记录

这个目录**不是**上游 `microduck_rl` 的一部分，是本机复刻工作的记录与工具：上游的 `docs/`
讲的是原厂 XL330 机器人，这里的数字都是这台机器上量出来的。

> **机器分工**：训练与仿真在这台 **Windows** 工作站（`E:\Work\Microduck`）；robotd 的 aarch64
> 二进制在 Ubuntu 编译机上交叉编译（[编译机与部署.md](编译机与部署.md)）；板子是 Radxa Zero 3W。
> 所以这里的脚本默认按 Windows 运行来写，只有 `tools/` 里少数几个是拷到板上执行的。

## 文档

| 文件 | 内容 | 性质 |
|---|---|---|
| [训练参数与物理特性对照手册.md](训练参数与物理特性对照手册.md) | 每一个物理量（质量、CoM、舵机电气、摩擦、延迟、IMU）落到训练栈的哪一层、怎么测、换件后要改哪几处 | **参考手册，随代码更新** |
| [hd1910-baseline.md](hd1910-baseline.md) | HD-1910 训练基线的总览：参数与来源、质量/增益 DR 的理由、规格书条目怎么用、三份回归测试 | **参考手册，随代码更新** |
| [policy上板测试记录.md](policy上板测试记录.md) | 逐步给 `action_scale` 提权的上板记录、每一次发散的原因、观测一致性检查 | **历史记录，不追改**（见文首迁移说明） |
| [重心测量方法.md](重心测量方法.md) | 悬挂法测整机 CoM：布置、计算、误差 | 参考 |
| [编译机与部署.md](编译机与部署.md) | 用哪台机器编译、二进制怎么到板上 | 参考 |

重心三张图（`重心测量布置图.png` / `重心实测结果.png` / `重心复核结果.png`）是
[重心测量方法.md](重心测量方法.md) 的原始证据。

## tools/

**策略 / 观测诊断**（配合本仓 `scripts/infer_policy.py`、`scripts/export.py`）：

| 脚本 | 用途 |
|---|---|
| `_capture_state.py` | 趁策略在跑时抓连续 `robot.state` 帧，供离线重放 |
| `check_obs.py` | 用 robotd 自己相信的观测过一遍 ONNX，与它实际发出的目标比对（0.49° 那次就是这么得出的） |
| `gap_analysis.py` | 把跟踪缺口拆成"幅度不到位"和"响应滞后"两部分，逐关节 |
| `policy_probe.py` | 不建仿真，直接构造站姿观测问网络：速度指令从 0 到 0.3 时动作到底动没动 |
| `policy_sim_bam.py` | 用训练时的 BAM 执行器**无界面**跑部署策略（要 GUI 就用 `scripts/infer_policy.py`，它已支持 Windows） |
| `policy_watch.py` | 板上限时开策略，按电流/姿态掐断（watchdog 不依赖 SSH 链接） |
| `posture_check.py` | 用一帧 monitor 数据复现 robotd 的 posture 判定 |
| `uyvy_to_png.py` | 把 `robotctl frame` 的裸 UYVY 转成 PNG |

**板端运维**（这些本质属于 [`microduck`](https://github.com/cerik/microduck) 仓库的
`doc-cerik/tools/`，先放这里以免随旧仓库丢掉）：

| 脚本 | 用途 |
|---|---|
| `rsh.py` | 重刷后没有密钥时用密码 SSH |
| `ser.ps1` | 走 USB-C 串口控制台的裸 shell |
| `wifi-set.py` | 用 netplan 换/加 WiFi（`robotctl net` 在这块板上不工作） |
| `fixed-ip.py` | 一个 wlan0、两个网络、各一个固定地址 |
| `restore_config.py` | 从备份重建 `robotd.toml`，并用丢缓存验证它真的落盘了 |
| `deploy_servoweb.py` | 把舵机台架控制台部署到板上并以 1 Mbps 常驻 |

## 迁移说明（2026-12-09，从 Gitee 分叉搬进 `develop` 的 `hd-1910` 分支）

旧分叉基于 `improve_velstand2`（2026-10-05），无法合并，只能把内容按新代码重写。搬过来之后：

| | 旧分叉 | 现在（本分支） |
|---|---|---|
| 策略 I/O | 61 观测 / 14 动作 | **65 / 15**（`layout.py` 的 `mouth-v1`，嘴是第 15 个动作） |
| MJCF | 手工改过惯量的 771.5 g 模型 | 2026-12 最终 CAD，16 body、含电池、**820.7 g** |
| BAM 压降字段 | `vin_drop_resistance_range`（欧姆，配本地 BAM 主线） | **同样是 `vin_drop_resistance_range`（欧姆）**——钉的 `feetech_hd1910` 是从 BAM `main` 切的 |
| HD-1910 模型放在哪 | 本仓 `robot/hd1910/1910_m6.json` + `actuator/feetech_bam.py` 子类 | **搬进 BAM**：`bam/params/feetech_hd1910_7_4V/m6.json`；子类删除（BAM `main` 的 Feetech 执行器已是 stateful） |
| DR（kp / 质量） | 改 velocity、standup 的共享常量 | 只在 `tasks/microduck_hd1910_env_cfg.py` 里覆盖，XL330 任务不受影响 |

> ⚠️ **上板还差一步**：板端 `robotd` 仍是 61/14（`duck-ipc-proto::POLICY_OBS_LEN / POLICY_ACTION_LEN`），
> 本分支导出的 65/15 策略会被拒绝加载。训练这一侧已经就绪，robotd 得先升到同一布局。
