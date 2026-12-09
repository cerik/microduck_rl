# scripts_cui —— 个人脚本（不属于 `microduck_rl` 的正式工具链）

正式脚本在 `../scripts/`；这个目录放**一条命令跑完整流程**的便捷入口。

| 脚本 | 用途 |
|---|---|
| [`train_all.py`](#train_allpy--一次训练全部技能并导出到一个目录) | 一次训练全部可部署技能（默认：能续训就续训，缺什么训什么），然后自动扫描各任务最新 run、按 slot 规范导出 ONNX 到**一个目录** |
| [`train_local.py`](#train_localpy--velstand-的本地热启动--bc-教师) | `train` 的薄壳：给 VelStand 注入本地 warm-start checkpoint 和本地 BC 教师（官方代码不改） |

> **已删除**：`train-all.ps1`（批量训练）和 `train-resume.ps1`（单任务续训）。
> 两者功能已合并进 `train_all.py`（单任务续训用 `--tasks <slot>` 即可）。
> 换 Python 而不是继续用 PowerShell 的原因：
> 1. VelStand 的 BC 教师必须走 Python 的 `train_local.py`（在注册表里改 cfg 实例），编排器本身也在 Python 里就不用跨语言来回传；
> 2. 目录扫描、checkpoint 迭代号解析、`manifest.json`/sha256/表格输出都是 Python 标准库的日常；
> 3. 避免 PowerShell 在 Windows 中文控制台上的编码坑（UTF-8 文件/管道被 GBK 二次解码——之前 README 和 `Tee-Object` 都踩过）；
> 4. 同一套脚本可在 Linux / HF Jobs 上用；ps1 只能在 Windows。
>
> 训练本身仍然调用官方 `uv run train`（VelStand 走 `uv run python scripts_cui/train_local.py`），**不改任何官方代码**。

> ⚠️ **与板端 robotd 的维度契约**：本分支（develop 2026-12）导出的是 **65 维观测 / 15 维动作**
> （`layout.py` 的 `mouth-v1`，嘴是第 15 个动作）。板端 `robotd` 此刻仍是 **61/14**
> （`duck-ipc-proto::POLICY_OBS_LEN / POLICY_ACTION_LEN`），**65/15 的策略会被拒绝加载**。
> 也就是说：训练/导出这一侧已经就绪，上板还差 robotd 升到同一布局（或在 robotd 侧接受 65/15）。
> `train_all.py` 的 `POLICY_OBS_SHAPE / POLICY_ACTION_SHAPE` 就是这两个数，别为了让警告消失去改它。

---

## `train_all.py` —— 一次训练全部技能，并导出到一个目录

### 它做什么

1. **训练**：按固定顺序跑每个技能（一个技能 = 一个策略 = 一份 ONNX，不会合并网络）：
   `velocity → standup → sitstand → ground_pick → kick_* → roulade → walk(VelStand)`
   - **默认 = 继续训练（continue）**：每个任务扫描 `logs/rsl_rl/<experiment>/<run>/model_*.pt`，
     取最新 checkpoint 续训；没有 checkpoint 的任务才新开 run。
   - `--fresh` = **全部从零重训**（旧 run 不删，只是新开 run 目录）。
   - 某个任务的最新 checkpoint 迭代号已 ≥ 官方预算 → 直接跳过（不会白跑）。
   - 每个任务用自己 cfg 里的**官方迭代数**（velocity 50k / ground_pick 20k / standup 15k /
     sitstand 15k / ball_kick & roulade 10k / velstand 6k）；`--max-iterations` 才覆盖（冒烟用）。
   - 全程 `--agent.logger tensorboard` + `WANDB_MODE=disabled`，**不需要 wandb 账号**。
   - VelStand 的链条：从**最新 walk checkpoint** 热启动（`MICRODUCK_WARM_START_CKPT`，由
     `train_local.py` 暂存到 `logs/rsl_rl/velstand/_warmstart/` 再把 cfg 的 resume 指过去，
     因为 mjlab 的 `--agent.load-run` 只在当前 experiment 目录里找），BC 教师用本机
     standup（专家）+ velocity（锚点）checkpoint，全部本地文件。
2. **导出**：训练结束后（或 `--export-only`）**总是扫描全部技能**的最新 checkpoint（不受
   `--tasks` 限制——只跑两个任务也不会让 `exports/src_files/` 缩水），用 `scripts/export.py`（观测
   归一化器已烘焙）导出并**按 slot 命名**写进 `exports/src_files/`。导出期间 VelStand 的 expert-BC
   会被自动禁用（教师 checkpoint 只是训练用：否则离线导出会因为 `distill.py` 去 wandb
   找教师而失败）；导出失败会让整批以退出码 1 结束，并写进 manifest 的 `export_failures`。

   | 文件 | 来源任务 | 机器人 slot |
   |---|---|---|
   | `walk.onnx` | VelStand（优先）／Velocity（回退） | `walk` |
   | `velocity.onnx` | Velocity | （不直接上机，walk 的基础策略） |
   | `standup.onnx` | StandUp | `stand`（可选；官方默认 `stand="none"`） |
   | `sitstand.onnx` | SitStand | `sitstand` |
   | `ground_pick.onnx` | GroundPick | `ground_pick` |
   | `kick_left.onnx` / `kick_right.onnx` | BallKick（KICK_FOOT=left/right） | `kick_left` / `kick_right` |
   | `roulade.onnx` | Roulade | `roulade` |

   同时写 `exports/src_files/manifest.json`（每个文件的来源 run/checkpoint/迭代号/大小/sha256）和
   `exports/src_files/README.md`（部署命令）。导出会用 onnxruntime 校验 `[1,65] -> [1,15]`。
3. **本地策略集**：把导出的文件改成 robotd 的出厂名，写进 `exports/policy_set/`
   （`manifest.json` + `install.sh` + `README.md`）。**这就是上板的东西**，纯离线、不碰 Hub。
   和 `exports/src_files/`（原始导出）并列放在 `exports/` 里，两个目录名自解释：
   `src_files/` 给人看，`policy_set/` 给机器人用。
   生成后会按 robotd 的 `SetManifest` 规则做校验（槽位名、技能、phase/posture_flag），
   不通过则退出码 1 并提示"不要拷上板"。见下面「部署」一节。
4. **日志**：每个任务的完整控制台日志在 `logs/train_all/<时间戳>/NN-<slot>.log`，
   导出日志是 `export-<slot>.log`，结束时打汇总表。

### 命令

```powershell
cd e:\Work\Microduck\microduck_rl

# 0) 先看清单与当前状态（哪些已有 checkpoint、哪些要新训、哪个被跳过）
uv run python scripts_cui/train_all.py --list-tasks
uv run python scripts_cui/train_all.py --dry-run

# 1) 默认：继续训练缺的技能，然后导出到 exports/src_files/ 并生成 exports/policy_set/
uv run python scripts_cui/train_all.py

# 2) 全部从零重训（旧 run 保留）
uv run python scripts_cui/train_all.py --fresh

# 3) 只补几个技能（slot 名或 task id 均可；实际执行顺序按内部固定顺序）
uv run python scripts_cui/train_all.py --tasks sitstand,ground_pick,roulade

# 4) 只刷新导出 + 重建 exports/policy_set（不训练）——已有 checkpoint 换了/想重新导时用
uv run python scripts_cui/train_all.py --export-only

# 5) 冒烟：64 envs × 5 iterations，只跑一个任务，不导出（几分钟）
uv run python scripts_cui/train_all.py --tasks roulade --fresh --num-envs 64 --max-iterations 5 --no-export

# 6) 只训练不导出 / 换容器目录（里面仍是 src_files/ + policy_set/）/ 首个失败就停
uv run python scripts_cui/train_all.py --no-export
uv run python scripts_cui/train_all.py --exports-dir D:\deploy\microduck-policies
uv run python scripts_cui/train_all.py --stop-on-error
```

### 常用参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--fresh` | 关 | 全部从零重训；不加 = **继续训练**（能续就续、缺什么训什么） |
| `--tasks` | 全部部署槽 | 逗号分隔的 slot（`velocity,walk,standup,sitstand,ground_pick,kick_left,kick_right,roulade`）或 task id；**只影响训练，导出总是全量扫描** |
| `--num-envs` | `4096` | 默认并行环境数；`sitstand` / `walk` 在 8 GB 卡上默认降到 1024（见 `--task-envs`） |
| `--task-envs` | `sitstand=1024,walk=1024` | 按任务覆盖环境数，例：`--task-envs walk=2048,sitstand=2048`；OOM 时脚本还会自动折半重试（最低 512） |
| `--max-iterations` | `0` | 0 = 用各任务 cfg 的官方预算；>0 = 覆盖**所有**任务（只用于冒烟） |
| `--export-only` | — | 跳过训练，重新扫描**全部**技能，重导 `exports/src_files/` 并重建 `exports/policy_set/` |
| `--no-export` | — | 跳过导出和策略集 |
| `--exports-dir` | `<repo>/exports` | **容器目录**：里面固定是 `src_files/`（原始导出）+ `policy_set/`（上板） |
| `--policy-set-dir` | `<exports>/policy_set` | **上板目录**：robotd 格式 manifest + 出厂名 ONNX + `install.sh` |
| `--set-name` | `hd1910-v1` | 板上 `releases/<name>` 的默认套装名（`install.sh` 也可临时传参数覆盖） |

> **Cerik：** `train_all.py` 的任务表已切到 `*-MicroDuck-HD1910`（LuwuDynamics
> `1910_m6.json`，`kp_fw=5`）。原 XL330 任务 ID 仍注册，可手工 `uv run train Mjlab-Velocity-Flat-MicroDuck …` 做对照。细节见 [`doc_cerik/hd1910-baseline.md`](../doc_cerik/hd1910-baseline.md)。
| `--no-policy-set` | — | 只导出、不生成上板目录 |
| `--bc-expert` / `--bc-anchor` | 自动 | 手动指定 VelStand 的 BC 专家/锚点 `.pt`（默认取本机最新 standup / velocity） |
| `--stop-on-error` | 关 | 第一个任务失败就终止整批（默认记录失败继续下一个） |
| `--dry-run` / `--list-tasks` | — | 只打印计划/状态，不训练 |

### 部署（用自动生成的离线策略集 `exports/policy_set/`）

导出之后会在 `exports/` 下生成两个目录：**`src_files/` 是原始产物，`policy_set/` 才是上板的东西**
（纯离线，不碰 Hub）。

```
microduck_rl/
└── exports/
    ├── src_files/      ← 原始导出（不上板）：<slot>.onnx + 来源 manifest.json/README.md
    └── policy_set/     ← 唯一要拷给机器人的目录
        ├── manifest.json
        ├── velstand.onnx / alpha_stand.onnx / alpha_sitstand.onnx / …
        ├── install.sh
        └── README.md
```

- 里面的 `.onnx` 已经改成 robotd 的**出厂文件名**：`walk.onnx`→`velstand.onnx`、
  `sitstand.onnx`→`alpha_sitstand.onnx`、`ground_pick.onnx`→`alpha_ground_pick.onnx`、
  `kick_right.onnx`→`ball_kick_right.onnx`、`roulade.onnx`→`roulade.onnx`、
  `standup.onnx`→`alpha_stand.onnx`。所以**不需要任何 `policy load`**。
- `manifest.json` 是 robotd 认的 `{"policies":[...]}`（每项 `file/kind/duration_s/…`），
  `install.sh` 负责上板安装。

```bash
# 训练机上，在仓库根（microduck_rl/）执行；<BOARD_IP>/用户按板子实际填，本机板子上是 user
scp -r exports/policy_set user@<BOARD_IP>:/tmp/

# 板上：装进 releases/、切 current、清掉旧的 policy load 路径、写训练侧参数、重启 robotd
ssh user@<BOARD_IP> 'sudo sh /tmp/policy_set/install.sh'

robotctl policy list            # 7 个 slot 的文件名
robotctl health                 # 不应有 policy unavailable
```

`install.sh` 会把 `[policy]` 的 `action_scale / head_lowpass / legs_lowpass` 改成
**`1.0 / 1.0 / 1.0`**（本仓库策略训练时就是 1.0 且**不加动作低通**；robotd 出厂
`0.9 / 0.5 / 0.7` 是上游 alpha 策略的值，不改会静默降低迁移效果），修改前备份
`/etc/robot/robotd.toml.bak-…`。`--set-name` 可改默认的 release 名（默认 `hd1910-v1`）。

细节（文件↔槽位、manifest 字段、回滚、可选 `stand`）见 `exports/policy_set/README.md`。

> **只在临时对比一个文件时才用 `policy load`**：放一个持久的绝对路径，例如
> `/home/user/walk_v2.onnx`（`/tmp` 会被清理）；`manifest.json` 只认
> `/opt/robot/policies/current/`。回退：`sudo robotctl policy reset <slot>`，整组回退是
> 把 `current` 指回上一套 `releases/…` 再重启 robotd。
>
> 本项目**不用** `uv run publish` / Hugging Face：要联网，且 `publish` 只能发常量指令的
> 单策略（`ground_pick` 的 phase、`sitstand` 的 posture_flag 本来就发不了）。

### 必须知道的三件事

1. **一个技能一个策略，不会合并**。`walk` slot 官方默认是 VelStand（走 + 摔倒恢复 + 身体姿态）；
   没有 VelStand 时 `walk` 槽直接指向 `velocity.onnx`（**没有摔倒恢复**），`src_files/` 不会
   再多出一份同内容的 `walk.onnx`；manifest 与导出 warning 都会标注这件事。
2. **BallKick 两只脚都能训，一脚一个 run**：`microduck_ball_kick_env_cfg.py:41 KICK_FOOT`
   只是默认值 "right"；`MICRODUCK_KICK_FOOT=left/right` 环境变量按进程覆盖。`train_all.py`
   对 `kick_left` / `kick_right` 任务分别设置该变量（训练和导出都设），所以：
   `--tasks kick_left` 会真训进 `ball_kick_left/`，`--tasks kick_right,kick_left` 两只一起补，
   互不覆盖。**不用再手改常量**；只有直接手跑 `uv run train` 时才需要自己带环境变量。
3. **官方预算不要随手砍**：`--max-iterations` 只用于冒烟；正式训练跑完 cfg 预算（脚本默认）。
   1024 envs 下大致量级：velocity 50k ≈ 16 h、standup/sitstand 15k ≈ 5 h、ground_pick 20k ≈ 6.5 h、
   kick/roulade 10k ≈ 3 h、velstand 6k ≈ 2 h（4096 envs 约 2× 时间）。
4. **训练成功 ≠ 导出成功，反之亦然**。导出是独立的一步：它只扫描磁盘上**已有 checkpoint** 的技能
   逐个导出。某个任务训练失败时 `exports/src_files/` 仍会包含其它任务的文件，`walk` 槽还会回退到
   `velocity.onnx`——这是正常行为，不代表那个任务成功。判断成败只看三处：终端 Summary 的 `FAILED: ...`、
   进程退出码（有失败 = 1）、`exports/src_files/manifest.json` 的 `train_failures`。

### 常见问题

**Q: 跑完报 `FAILED: sitstand, walk`，但 `exports/src_files/` 里有 6 个 onnx，到底成功没有？**

没有全成功：`sitstand` 和 `walk`（VelStand）这次训练失败，所以没有它们自己的 ONNX
（`walk` 槽回退到 `velocity.onnx`，导出时有 warning）。原因是 8 GB 显存不够：
这两个任务 cfg 强制 `nconmax=200` + 全碰撞模型，mujoco_warp 的 CCD 数组按
`nconmax × nworld` 分配（`naccdmax = naconmax`，`nccdmax` 默认=nconmax，mjlab 未暴露），
4096 环境时单次分配 1.34 GB，必然 OOM（实测 2048 也 OOM，1024 峰值约 4.5–5.0 GB）。

**已修好**：`sitstand`/`walk` 默认用 **1024 envs**，且任何任务 OOM 时会自动把 envs 折半重试
（4096→2048→1024，最多 2 次，日志里打 `[retry]`）。

**Q: 现在怎么把这两个补上？**

```powershell
uv run python scripts_cui/train_all.py --tasks sitstand,walk
# 训练完自动重导 exports/；walk 槽会从 velocity 回退升级成 VelStand 自己的 walk.onnx
```

**Q: 显卡更大，想 4096 跑这两个任务？**

`--task-envs walk=4096,sitstand=4096`（真 OOM 仍会自动降档重试）。

**Q: 训练成功了，但 `walk.onnx` 导出失败、报 `No API key configured ... wandb.Api()`？**

这是 VelStand 的导出路径问题（已修）：VelStand 的算法类是 `PpoWithExpertBc`，构造函数会
**立即加载两个 BC 教师**，默认从 wandb 下载。导出只需要 actor 权重，现在
`run_export` 在构造 runner 前会把 `agent_cfg.algorithm.bc_cfg` 置空
（日志打 `[export] expert-BC disabled for export`），因此**离线也能导出 VelStand**。
如果只导出、不想重训，随时可以：

```powershell
uv run python scripts_cui/train_all.py --export-only
```

它会重新扫描**全部**技能并覆盖 `exports/src_files/` + `exports/policy_set/`。

> 注意：`uv run play Mjlab-VelStand-Flat-MicroDuck` 也走同一个 runner 构造路径，
> 离线看 VelStand 回放时同样会因为 BC 教师找 wandb 而失败——回放前可先
> `$env:MICRODUCK_BC_EXPERT=...; $env:MICRODUCK_BC_ANCHOR=...` 并用
> `scripts_cui/train_local.py` 的同类方式（或临时 wandb login）。

---

## `train_local.py` —— VelStand 的本地热启动 + BC 教师

官方 `distill.py` 默认从 wandb 下载两个 BC 教师（`alpha_stand` / `alpha_walking`）；
这个薄壳在 `train` 启动前把注册表里的 VelStand RL cfg 指向本地文件，**官方代码一行不改**。
其余参数原样透传，行为与 `uv run train` 一致。

```powershell
# VelStand：从本地 walk 热启动 + 本机 standup/velocity 当 BC 教师
$env:MICRODUCK_WARM_START_CKPT = "logs\rsl_rl\velocity\2026-10-25_09-38-01_velocity\model_99998.pt"
$env:MICRODUCK_BC_EXPERT       = "logs\rsl_rl\microduck_stand\<run>\model_15000.pt"
$env:MICRODUCK_BC_ANCHOR       = $env:MICRODUCK_WARM_START_CKPT
uv run python scripts_cui/train_local.py Mjlab-VelStand-Flat-MicroDuck `
    --env.scene.num-envs 4096 --agent.logger tensorboard
Remove-Item Env:MICRODUCK_WARM_START_CKPT, Env:MICRODUCK_BC_EXPERT, Env:MICRODUCK_BC_ANCHOR
```

| 环境变量 | 作用 |
|---|---|
| `MICRODUCK_WARM_START_CKPT` | 本地 `.pt` 热启动源：复制到 `logs/rsl_rl/velstand/_warmstart/`，把 cfg 的 `resume/load_run/load_checkpoint` 指过去，并置 `MICRODUCK_WARM_START=1`（Patch 5 让计数器/课程从 0 开始） |
| `MICRODUCK_BC_EXPERT` | 摔倒恢复的 BC 专家 checkpoint（默认用本机 standup 最新） |
| `MICRODUCK_BC_ANCHOR` | 走路的 BC 锚点 checkpoint（默认用本机 velocity 最新） |

> 不设这些变量时它是纯透传（普通 `train`）。恢复**本任务自己的** run 时直接
> `--agent.resume True --agent.load-run <velstand run> --agent.load-checkpoint model_N.pt`，
> 不要设 `MICRODUCK_WARM_START*`（会把本任务的课程重置到 0）。

---

## 相关文档

- [`../AGENTS.md`](../AGENTS.md) —— 环境搭建、奖励设计规则、Invariants（必读）
- `microduck/doc-cerik/README.md`（另一个仓）—— 上机手册总览（物料清单、三台机器、9 步安装顺序）；正文在 `doc-cerik/01`–`05`，舵机部分见其中的 `02-舵机-配置与校准.md`
- [`../scripts/infer_policy.py`](../scripts/infer_policy.py) —— 训练完在 CPU MuJoCo 里排练策略。**Windows 上直接能跑**（`termios` 已按平台屏蔽，按键走 `msvcrt` + viewer 的 `key_callback`）；无界面的自动化跑法见 [`../doc_cerik/tools/policy_sim_bam.py`](../doc_cerik/tools/policy_sim_bam.py)
- [`../src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py`](../src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py) —— 主动作/奖励配方
