#!/usr/bin/env python
"""Train every deployable Microduck skill, then export them into one directory.

ONE command, three phases:

  1. TRAIN — run each task sequentially (one policy per task; nothing is merged). By
     DEFAULT it CONTINUES each task from its newest existing checkpoint, and starts a
     fresh run only when that task has no checkpoint yet. `--fresh` retrains all of them
     from scratch.
  2. EXPORT — scan `logs/rsl_rl/<experiment>/<run>/model_<N>.pt`, take the newest
     checkpoint per task, export it with `scripts/export.py` (obs normalizer baked in)
     and write SLOT-NAMED files (walk.onnx, sitstand.onnx, ground_pick.onnx,
     kick_left/right.onnx, roulade.onnx, standup.onnx, velocity.onnx) into
     `exports/src_files/`, plus `manifest.json` + `README.md` describing provenance.
     One file per trained model: a slot with no checkpoint of its own (`walk` today, whose
     VelStand fine-tune is optional) is recorded as *pointing at* the file it runs rather
     than copied to a second identical one, so `walk` naming `velocity.onnx` is the honest
     statement that this robot's walk policy has no fall recovery.
  3. POLICY SET — rename those files to robotd's default names, write a robotd-format
     `manifest.json` and a board-side `install.sh` into `exports/policy_set/`. That
     directory is the only thing you copy to the robot; `src_files/` is for humans.

Why this exists (and why it replaces scripts_cui/train-all.ps1 + train-resume.ps1):
`uv run train` trains one task, and the deployable set is up to 8 tasks; every task keeps
its own env cfg, reward, checkpoint and ONNX. The runtime hot-swaps those ONNX files per
slot (walk / stand / sitstand / ground_pick / kick_left / kick_right / roulade), so
"train everything" is N jobs + N exports + N slot loads, never one merged network.

Offline by design: every job uses `--agent.logger tensorboard` and WANDB_MODE=disabled.
VelStand's expert-BC teachers (stand-up expert + walk anchor) come from the local
checkpoints this script just trained/continues, via scripts_cui/train_local.py (see its
docstring). No wandb account is required.

Usage (from the microduck_rl repo root):
    uv run python scripts_cui/train_all.py --list-tasks
    uv run python scripts_cui/train_all.py --dry-run
    uv run python scripts_cui/train_all.py                 # continue all, then export
    uv run python scripts_cui/train_all.py --fresh         # retrain all from scratch
    uv run python scripts_cui/train_all.py --tasks walk,sitstand
    uv run python scripts_cui/train_all.py --export-only   # just refresh exports/
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOG_ROOT = REPO / "logs" / "rsl_rl"
BATCH_LOG_ROOT = REPO / "logs" / "train_all"
# `exports/` is only a container; these are the two directories inside it, and each one
# says what it is:
#   exports/src_files/   the raw exports: <slot>.onnx + provenance manifest.json + README.md
#   exports/policy_set/  exactly what gets copied to the robot: robotd manifest, the same
#                        ONNX under robotd's default file names, install.sh, README.md
DEFAULT_EXPORTS = REPO / "exports"
EXPORTS_SRC_DIR = "src_files"
EXPORTS_SET_DIR = "policy_set"
TRAIN_LOCAL = REPO / "scripts_cui" / "train_local.py"
EXPORT_SCRIPT = REPO / "scripts" / "export.py"
KICK_CFG = REPO / "src" / "mjlab_microduck" / "tasks" / "microduck_ball_kick_env_cfg.py"

# --------------------------------------------------------------------------------------
# Offline policy set — what actually gets copied onto the robot.  Fully local: no Hub.
#
# Contract (verified against the runtime, not guessed):
#   * robotd reads ONLY `POLICY_DIR/manifest.json` (`robotd_params::set_manifest()`),
#     deserialized into `SetManifest { policies: Vec<SetPolicy> }`. Anything that fails to
#     parse (e.g. this tool's own provenance manifest) silently falls back to the THREE
#     built-in skills and the prototype's timings — no log line at all.
#   * `walk` defaults to `velstand.onnx`, `sitstand` to `alpha_sitstand.onnx`,
#     `ground_pick` to `alpha_ground_pick.onnx` inside POLICY_DIR; `stand` defaults to none.
#     `kick_left` / `kick_right` / `roulade` take their path from the set's skill entries.
#     => naming the files as robotd's defaults makes the set ZERO-CONFIG (no `policy load`).
#   * SetPolicy fields: file, name, kind, duration_s, chain, action_scale, unwind_s, ramp_s,
#     mode, command{encoding, idle, period_s, end_phase, sit, stand}. `deny_unknown_fields`
#     is NOT on the set structs, so extra keys are ignored — but wrong types kill the whole
#     manifest, so the builder validates below.
# --------------------------------------------------------------------------------------
SET_FILENAMES: dict[str, str] = {
    "walk": "velstand.onnx",
    "standup": "alpha_stand.onnx",          # optional: stand slot defaults to "none"
    "sitstand": "alpha_sitstand.onnx",
    "ground_pick": "alpha_ground_pick.onnx",
    "kick_left": "ball_kick_left.onnx",
    "kick_right": "ball_kick_right.onnx",
    "roulade": "roulade.onnx",
}
SET_DEFAULT_NAME = "hd1910-v1"
# Runtime numbers the trained policies need. Our policies are trained UNFILTERED with
# action_scale 1.0 (AGENTS.md); robotd's factory 0.9 / 0.5 / 0.7 belong to the upstream
# alpha set — training-time / deployment-time mismatch silently degrades transfer.
SET_POLICY_KEYS: dict[str, str] = {
    "action_scale": "1.0",
    "head_lowpass": "1.0",
    "legs_lowpass": "1.0",
}
# Timings the env cfgs were trained around (see the trainer defaults in this folder's
# README and the `docs/policy-manifest.md` contract in the runtime repo).
SET_SITSTAND_RISE_S = 1.0
SET_SITSTAND_RAMP_S = 2.0
SET_GROUND_PICK_PERIOD_S = 4.0
SET_GROUND_PICK_END_PHASE = 0.7
SET_KICK_DURATION_S = 0.5
SET_ROULADE_DURATION_S = 1.0

CKPT_RE = re.compile(r"^model_(\d+)\.pt$")

# What this branch exports: layout.py's `mouth-v1` layout (65-D obs -> 15 actions, the
# mouth is a policy joint since the 2026-12 model). The board's robotd is still the
# legacy 61/14 contract (duck-ipc-proto::POLICY_OBS_LEN / POLICY_ACTION_LEN), so these
# two numbers are also the deployment gate: keep them honest, not convenient.
POLICY_OBS_SHAPE = (1, 65)
POLICY_ACTION_SHAPE = (1, 15)


# --------------------------------------------------------------------------------------
# Task table. `experiment` mirrors `experiment_name=` in the task's *RlCfg; `budget`
# mirrors `max_iterations=` in that cfg (the official training budget — do not shrink
# it for a real run, it is the recipe the released policies were trained with).
# Order matters: velocity first (Walk/VelStand warm-start + BC anchor), standup before
# velstand (BC expert), velstand last.
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Task:
    slot: str          # output file name (exports/<slot>.onnx) and robot slot name
    task_id: str
    experiment: str
    budget: int
    title: str
    trainable: bool = True
    needs_chain: bool = False   # Warm-starts from the walk checkpoint + local BC teachers


# Cerik / Radxa Zero 3W: HD-1910 Feetech BAM (LuwuDynamics 1910_m6.json).
# XL330 task ids remain registered for A/B; this table is what install/export uses.
TASKS: tuple[Task, ...] = (
    Task("velocity", "Mjlab-Velocity-Flat-MicroDuck-HD1910", "microduck_hd1910_velocity", 50_000,
         "HD-1910 平地走路（速度 + 头/身姿态）— walk 热启动源"),
    # standup BEFORE walk, because walk's `needs_chain` needs the standup checkpoint as its
    # BC expert and the executor SKIPS a blocked task rather than deferring it. The comment
    # above always said "standup before velstand"; the tuple said otherwise, so a fresh
    # machine trained standup after walk had already been skipped.
    Task("standup", "Mjlab-StandUp-Flat-MicroDuck-HD1910", "microduck_hd1910_stand", 15_000,
         "HD-1910 起身 — VelStand 的 BC 教师；也可选填 stand slot"),
    Task("walk", "Mjlab-VelStand-Flat-MicroDuck-HD1910", "microduck_hd1910_velstand", 6_000,
         "HD-1910 走 + 摔倒恢复 + 身体姿态（walk slot）",
         needs_chain=True),
    Task("sitstand", "Mjlab-SitStand-Flat-MicroDuck-HD1910", "microduck_hd1910_sitstand", 15_000,
         "HD-1910 坐 <-> 站（posture flag）"),
    Task("ground_pick", "Mjlab-GroundPick-Flat-MicroDuck-HD1910", "microduck_hd1910_ground_pick", 20_000,
         "HD-1910 下蹲用嘴尖触地"),
    Task("kick_right", "Mjlab-BallKick-Flat-MicroDuck-HD1910", "microduck_hd1910_ball_kick_right", 10_000,
         "HD-1910 右脚踢球（MICRODUCK_KICK_FOOT=right）"),
    Task("kick_left", "Mjlab-BallKick-Flat-MicroDuck-HD1910", "microduck_hd1910_ball_kick_left", 10_000,
         "HD-1910 左脚踢球（MICRODUCK_KICK_FOOT=left）"),
    Task("roulade", "Mjlab-Roulade-Flat-MicroDuck-HD1910", "microduck_hd1910_roulade", 10_000,
         "HD-1910 前滚翻"),
)

TASK_BY_SLOT = {t.slot: t for t in TASKS}
SLOT_ORDER = [t.slot for t in TASKS]

# Per-task env overrides for small GPUs. The tasks whose cfg forces nconmax=200
# (sitstand / velstand, both full-collision models) blow up the per-world constraint and
# CCD arrays: mujoco_warp sizes them by nconmax * nworld (naccdmax = naconmax), so 4096
# envs x nconmax=200 needs >8 GiB on its own (measured: "Failed to allocate 1.34 GB").
# Measured on an 8 GiB RTX 4060: 2048 envs -> OOM, 1024 envs -> OK (~4.5-5.0 GiB peak).
# On a bigger GPU override with --task-envs walk=4096,sitstand=4096 (or --num-envs).
DEFAULT_TASK_ENVS: dict[str, int] = {
    "sitstand": 1024,
    "walk": 1024,
}
OOM_RETRY_MIN_ENVS = 512
OOM_RETRY_LIMIT = 2


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def _log(msg: str = "") -> None:
    print(msg, flush=True)


def _banner(msg: str) -> None:
    _log("")
    _log("=" * 78)
    _log(msg)
    _log("=" * 78)


def _human_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _task_envs(task: Task, args: argparse.Namespace) -> int:
    """Explicit --task-envs > built-in per-task default (small-GPU safe) > --num-envs."""
    override = getattr(args, "task_envs_map", {}) or {}
    if task.slot in override:
        return int(override[task.slot])
    return int(DEFAULT_TASK_ENVS.get(task.slot, args.num_envs))


def _source_kick_foot() -> str:
    """The `KICK_FOOT` default written in the task cfg (`MICRODUCK_KICK_FOOT` overrides it)."""
    try:
        text = KICK_CFG.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "right"
    if re.search(r"^KICK_FOOT\s*=\s*\(?os\.environ", text, flags=re.M):
        m = re.search(r'MICRODUCK_KICK_FOOT"\)\s*or\s*["\'](\w+)["\']', text)
        return m.group(1) if m else "right"
    m = re.search(r'^KICK_FOOT\s*=\s*["\'](\w+)["\']', text, flags=re.M)
    return m.group(1) if m else "right"


def _kick_foot() -> str:
    """Effective BallKick foot for a child process: `MICRODUCK_KICK_FOOT` beats the cfg default."""
    override = (os.environ.get("MICRODUCK_KICK_FOOT") or "").strip().lower()
    if override in ("right", "left"):
        return override
    return _source_kick_foot()


def _kick_env(slot: str) -> dict[str, str]:
    """Env for a BallKick job: each foot is trained/exported in its own process."""
    if slot in ("kick_left", "kick_right"):
        return {"MICRODUCK_KICK_FOOT": slot.removeprefix("kick_")}
    return {}


def _iter_of(ckpt: Path) -> int:
    m = CKPT_RE.match(ckpt.name)
    return int(m.group(1)) if m else -1


def _runs(experiment: str) -> list[Path]:
    root = LOG_ROOT / experiment
    if not root.is_dir():
        return []
    # "_"-prefixed dirs are tooling scratch space (e.g. velstand's "_warmstart"
    # staging dir created by train_local.py), not real training runs.
    return sorted((p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")),
                  key=lambda p: (p.stat().st_mtime, p.name), reverse=True)


def _checkpoints(run: Path) -> list[Path]:
    return sorted((p for p in run.glob("model_*.pt") if CKPT_RE.match(p.name)),
                  key=_iter_of)


@dataclass
class State:
    """Newest checkpoint of one task, if any."""

    run: Path
    ckpt: Path

    @property
    def iteration(self) -> int:
        return _iter_of(self.ckpt)

    @property
    def run_name(self) -> str:
        return self.run.name


def latest_state(experiment: str) -> State | None:
    """Newest run that actually holds a checkpoint (newest checkpoint inside it)."""
    for run in _runs(experiment):
        ckpts = _checkpoints(run)
        if ckpts:
            return State(run=run, ckpt=ckpts[-1])
    return None


def latest_state_any(experiments: list[str]) -> State | None:
    best: State | None = None
    for exp in experiments:
        st = latest_state(exp)
        if st is not None and (best is None or st.run.stat().st_mtime > best.run.stat().st_mtime):
            best = st
    return best


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# Subprocess plumbing
# --------------------------------------------------------------------------------------
def _child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["WANDB_MODE"] = "disabled"          # never touch wandb
    env["PYTHONIOENCODING"] = "utf-8"       # avoid GBK console mojibake in logs
    env["PYTHONUTF8"] = "1"
    env.pop("MICRODUCK_WARM_START", None)
    env.pop("MICRODUCK_BC_EXPERT", None)
    env.pop("MICRODUCK_BC_ANCHOR", None)
    if extra:
        env.update({k: str(v) for k, v in extra.items()})
    return env


def _uv() -> str:
    return shutil.which("uv") or "uv"


def run_streaming(cmd: list[str], log_path: Path, extra_env: dict[str, str] | None = None,
                  cwd: Path = REPO, append: bool = False) -> int:
    """Run a child process, stream its output to the console and to `log_path`."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    printable = " ".join(f'"{c}"' if " " in c else c for c in cmd)
    _log(f"$ {printable}")
    mode = "a" if append else "w"
    with log_path.open(mode, encoding="utf-8", errors="replace") as log:
        if append:
            log.write(f"\n$ (retry) {printable}\n\n")
        else:
            log.write(f"$ {printable}\n\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=_child_env(extra_env),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            log.write(line + "\n")
            log.flush()
            _log(f"| {line}")
        proc.wait()
    return proc.returncode


def _log_has_oom(log_path: Path) -> bool:
    """True if the child's log shows a Warp/CUDA out-of-memory failure."""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")[-400_000:]
    except OSError:
        return False
    return any(marker in text for marker in (
        "out of memory", "CUDA error 2", "CUDA error 600", "Failed to allocate",
    ))


# --------------------------------------------------------------------------------------
# Command construction (mirrors the documented `uv run train` / `train_local.py` calls)
# --------------------------------------------------------------------------------------
@dataclass
class Job:
    task: Task
    action: str                 # train | resume | done | blocked
    reason: str = ""
    cmd: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


def _resume_flags(state: State | None) -> list[str]:
    if state is None:
        return []
    return ["--agent.resume", "True",
            "--agent.load-run", state.run_name,
            "--agent.load-checkpoint", state.ckpt.name]


def _budget(task: Task, args: argparse.Namespace) -> int:
    return args.max_iterations if args.max_iterations > 0 else task.budget


def plan_job(task: Task, args: argparse.Namespace, kick_foot: str,
             bc_expert: str, bc_anchor: str,
             batch_walk: State | None, batch_stand: State | None,
             planned_slots: frozenset[str] = frozenset(),
             num_envs: int | None = None) -> Job:
    """Decide train/resume/skip for one task and build its command line.

    `planned_slots` is only used for the UP-FRONT display plan: a dependency that is
    produced earlier in this same batch (e.g. standup for velstand) has no checkpoint
    yet, so it must not be reported as "blocked". Execution recomputes every job right
    before running it, with the real checkpoints (empty `planned_slots`).

    `num_envs` overrides the per-task env count (used by the OOM retry, which halves it
    when Warp runs out of GPU memory at env construction).
    """
    budget = _budget(task, args)
    nenvs = _task_envs(task, args) if num_envs is None else int(num_envs)
    own = latest_state(task.experiment)

    # Already at/over the budget -> nothing to do (continue mode only; --fresh retrains).
    # rsl_rl stops after `max_iterations` and its last saved file is `model_<budget-1>.pt`,
    # so allow a 1-iteration tolerance: otherwise every finished task would be resumed
    # just to run one more iteration (re-building a 40-env-… env for nothing).
    if not args.fresh and own is not None and own.iteration >= max(0, budget - 1):
        return Job(task, "done", f"checkpoint {own.ckpt.name} >= budget {budget}")

    if task.needs_chain:
        # VelStand always needs a walk to start from plus two BC teachers.
        # Resolve by the Task table's experiment dirs (HD1910 uses
        # microduck_hd1910_*), not the upstream XL330 names.
        walk = batch_walk or latest_state(TASK_BY_SLOT["velocity"].experiment)
        stand = batch_stand or latest_state(TASK_BY_SLOT["standup"].experiment)
        expert = Path(bc_expert).expanduser() if bc_expert else (stand.ckpt if stand else None)
        anchor = Path(bc_anchor).expanduser() if bc_anchor else (walk.ckpt if walk else None)
        pending_walk = walk is None and "velocity" in planned_slots
        pending_stand = expert is None and "standup" in planned_slots
        if walk is None and not pending_walk:
            return Job(task, "blocked", "需要 walk checkpoint（先训练 velocity，或给 --bc-anchor）")
        if expert is None and not pending_stand:
            return Job(task, "blocked", "需要 standup checkpoint 作为 BC 教师（先训练 standup，或给 --bc-expert）")
        if pending_walk or pending_stand:
            missing = "+".join(x for x, p in (("velocity", pending_walk), ("standup", pending_stand)) if p)
            return Job(task, "train",
                       f"warm start + BC teachers from this batch ({missing}; resolved when it runs)")
        if not Path(expert).is_file():
            return Job(task, "blocked", f"BC expert 不存在: {expert}")
        if not Path(anchor).is_file():
            return Job(task, "blocked", f"BC anchor 不存在: {anchor}")

        resume_own = (not args.fresh) and own is not None
        cmd = [_uv(), "run", "python", str(TRAIN_LOCAL), task.task_id,
               "--env.scene.num-envs", str(nenvs),
               "--agent.logger", "tensorboard"]
        env = {"MICRODUCK_BC_EXPERT": str(expert),
               "MICRODUCK_BC_ANCHOR": str(anchor)}
        if resume_own:
            # Same experiment -> ordinary --agent.load-run resume; do NOT set
            # MICRODUCK_WARM_START (that would restart this run's curricula).
            cmd += _resume_flags(own)
            note = f"resume {own.run_name}/{own.ckpt.name}"
        else:
            # Warm start: train_local.py stages the walk checkpoint under
            # logs/rsl_rl/velstand/_warmstart and pins resume to it, because mjlab
            # resolves --agent.load-run only inside the velstand experiment dir.
            env["MICRODUCK_WARM_START_CKPT"] = str(walk.ckpt)
            note = f"warm start from walk {walk.run_name}/{walk.ckpt.name}"
        note += f"; BC expert={Path(expert).name} anchor={Path(anchor).name}"
        if args.max_iterations > 0:
            cmd += ["--agent.max-iterations", str(args.max_iterations)]
            note += " (iteration override)"
        return Job(task, "train", note, cmd, env)

    cmd = [_uv(), "run", "train", task.task_id,
           "--env.scene.num-envs", str(nenvs),
           "--agent.logger", "tensorboard"]
    if not args.fresh and own is not None:
        cmd += _resume_flags(own)
        note = f"resume {own.run_name}/{own.ckpt.name}"
        if args.max_iterations > 0:
            note += f" (TOTAL budget override {args.max_iterations})"
    else:
        note = "fresh run"
    if args.max_iterations > 0:
        cmd += ["--agent.max-iterations", str(args.max_iterations)]
    return Job(task, "train", note, cmd, _kick_env(task.slot))


def print_plan(jobs: list[Job], args: argparse.Namespace) -> None:
    _log("")
    _log(f"mode        : {'FRESH (retrain all)' if args.fresh else 'CONTINUE (resume newest checkpoint)'}")
    overrides = dict(DEFAULT_TASK_ENVS)
    overrides.update(getattr(args, "task_envs_map", {}) or {})
    ov_txt = ", ".join(f"{k}={v}" for k, v in sorted(overrides.items())) or "none"
    _log(f"num envs    : global {args.num_envs}; per-task {ov_txt}")
    _log(f"iterations  : {'official per-task budgets' if args.max_iterations == 0 else f'OVERRIDE {args.max_iterations} for every task'}")
    _log(f"exports     : {args.exports_dir}  (container: {EXPORTS_SRC_DIR}/ + {EXPORTS_SET_DIR}/)")
    _log("")
    header = (f"{'#':>2}  {'slot':<12} {'envs':>6} {'action':<8} {'budget':>7}  "
              f"{'experiment':<17} what")
    _log(header)
    _log("-" * len(header))
    for i, job in enumerate(jobs, 1):
        budget = "skip" if job.action == "done" else f"{_budget(job.task, args):,}"
        envs = "skip" if job.action in ("done", "blocked") else f"{_task_envs(job.task, args):,}"
        _log(f"{i:>2}  {job.task.slot:<12} {envs:>6} {job.action:<8} {budget:>7}  "
             f"{job.task.experiment:<17} {job.reason}")


# --------------------------------------------------------------------------------------
# Export phase
# --------------------------------------------------------------------------------------
def _onnx_dims(path: Path) -> tuple[tuple[int, ...], tuple[int, ...]]:
    import onnxruntime as ort  # local dependency; installed by the project env

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = tuple(sess.get_inputs()[0].shape)
    out = tuple(sess.get_outputs()[0].shape)
    return inp, out


def export_all(tasks: list[Task], exports_dir: Path, log_dir: Path) -> tuple[list[dict], list[str], list[dict]]:
    """Export the newest checkpoint of every task into slot-named ONNX files.

    Returns (entries, warnings, failures). `warnings` are skips (no checkpoint yet);
    `failures` are tasks that HAD a checkpoint but whose export crashed — those must
    make the batch exit non-zero (an export failure is a real problem, unlike a
    not-yet-trained skill).
    """
    exports_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    warnings: list[str] = []
    failures: list[dict] = []

    for task in tasks:
        if task.slot == "walk":
            continue  # handled after velocity/velstand are known
        state = latest_state(task.experiment)
        if state is None:
            warnings.append(f"{task.slot}: 没有找到 checkpoint（{task.experiment}），跳过导出")
            continue
        out = exports_dir / f"{task.slot}.onnx"
        rc = run_streaming(
            [_uv(), "run", "scripts/export.py", task.task_id,
             "--checkpoint-file", str(state.ckpt), "--onnx-file", str(out)],
            log_dir / f"export-{task.slot}.log", extra_env=_kick_env(task.slot))
        if rc != 0 or not out.is_file():
            log = log_dir / f"export-{task.slot}.log"
            failures.append({"slot": task.slot, "checkpoint": str(state.ckpt),
                             "exit": rc, "log": str(log), "reason": "export command failed"})
            warnings.append(f"{task.slot}: 导出失败 (exit {rc})，见 {log}")
            continue
        try:
            inp, outp = _onnx_dims(out)
            if inp != POLICY_OBS_SHAPE or outp != POLICY_ACTION_SHAPE:
                warnings.append(f"{task.slot}: ONNX 维度异常 input={inp} output={outp}")
        except Exception as exc:  # pragma: no cover - defensive
            warnings.append(f"{task.slot}: 无法用 onnxruntime 校验（{exc}）")
        entries.append({
            "slot": task.slot, "file": out.name, "task_id": task.task_id,
            "experiment": task.experiment, "run": state.run_name,
            "checkpoint": state.ckpt.name, "iteration": state.iteration,
            "size_bytes": out.stat().st_size, "sha256": sha256(out),
        })
        _log(f"[export] {task.slot:<12} {out.name:<20} <- {state.run_name}/{state.ckpt.name}")

    # walk slot: prefer VelStand (walk + fall recovery + body pose); fall back to velocity.
    walk_task = TASK_BY_SLOT["walk"]
    walk_state = latest_state(walk_task.experiment)
    velocity_state = latest_state(TASK_BY_SLOT["velocity"].experiment)
    walk_out = exports_dir / "walk.onnx"
    if walk_state is not None:
        rc = run_streaming(
            [_uv(), "run", "scripts/export.py", walk_task.task_id,
             "--checkpoint-file", str(walk_state.ckpt), "--onnx-file", str(walk_out)],
            log_dir / "export-walk.log")
        if rc == 0 and walk_out.is_file():
            entries.append({
                "slot": "walk", "file": walk_out.name, "task_id": walk_task.task_id,
                "experiment": walk_task.experiment, "run": walk_state.run_name,
                "checkpoint": walk_state.ckpt.name, "iteration": walk_state.iteration,
                "size_bytes": walk_out.stat().st_size, "sha256": sha256(walk_out),
            })
            _log(f"[export] {'walk':<12} {walk_out.name:<20} <- {walk_state.run_name}/{walk_state.ckpt.name}")
        else:
            failures.append({"slot": "walk", "checkpoint": str(walk_state.ckpt),
                             "exit": rc, "log": str(log_dir / "export-walk.log"),
                             "reason": "VelStand export command failed"})
            warnings.append(f"walk: VelStand 导出失败 (exit {rc})")
    elif velocity_state is not None:
        src = exports_dir / "velocity.onnx"
        if src.is_file():
            # One artifact, two slots. Without a VelStand checkpoint the walk slot *is* the
            # velocity policy, so it names that file instead of writing the same bytes to a
            # second one. A `walk.onnx` byte-identical to `velocity.onnx` reads as a walk
            # policy until someone hashes both, which is the wrong way to learn that this
            # robot has no fall recovery. `build_policy_set` already resolves a slot through
            # the entry's `file`, so nothing downstream needed the copy.
            walk_out.unlink(missing_ok=True)
            entries.append({
                "slot": "walk", "file": src.name,
                "task_id": TASK_BY_SLOT["velocity"].task_id,
                "experiment": TASK_BY_SLOT["velocity"].experiment,
                "run": velocity_state.run_name, "checkpoint": velocity_state.ckpt.name,
                "iteration": velocity_state.iteration,
                "size_bytes": src.stat().st_size, "sha256": sha256(src),
            })
            warnings.append(
                "walk 槽回退到 velocity 策略本身（没有 VelStand，因此没有摔倒恢复）；"
                "训练 Mjlab-VelStand-Flat-MicroDuck 后重新导出即可升级")
            _log(f"[export] {'walk':<12} {src.name:<20} <- velocity (fallback, no recovery)")
    else:
        warnings.append("walk: 没有任何 walk 相关 checkpoint，跳过")
    return entries, warnings, failures


# --------------------------------------------------------------------------------------
# Offline policy set: a directory that goes straight onto the robot (no Hub, no network)
# --------------------------------------------------------------------------------------
def _write_text(path: Path, text: str) -> None:
    # LF on purpose: install.sh has to run under `sh` on the board, CRLF would break it.
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _set_manifest_policies(available: set[str]) -> list[dict]:
    """`SetPolicy` entries robotd reads, in the order the official set uses.

    Timings are the ones the env cfgs were trained around: sitstand on the 2 s slewed target,
    the pick at GP_PERIOD=4.0 with its 0.7 cutoff, the 0.5 s kick window, one 1.0 s roulade
    that chains while the button is held.
    """
    entries: list[dict] = []
    if "walk" in available:
        entries.append({"file": SET_FILENAMES["walk"], "kind": "perpetual"})
    if "sitstand" in available:
        entries.append({
            "file": SET_FILENAMES["sitstand"], "name": "sitstand", "kind": "scripted",
            "unwind_s": SET_SITSTAND_RISE_S, "ramp_s": SET_SITSTAND_RAMP_S,
            "command": {"encoding": "posture_flag", "sit": 1.0, "stand": 0.0},
        })
    if "ground_pick" in available:
        entries.append({
            "file": SET_FILENAMES["ground_pick"], "name": "ground_pick", "kind": "episodic",
            "command": {"encoding": "phase", "period_s": SET_GROUND_PICK_PERIOD_S,
                        "end_phase": SET_GROUND_PICK_END_PHASE},
        })
    for slot in ("kick_left", "kick_right"):
        if slot in available:
            entries.append({"file": SET_FILENAMES[slot], "name": slot, "kind": "episodic",
                            "duration_s": SET_KICK_DURATION_S, "chain": False})
    if "roulade" in available:
        entries.append({"file": SET_FILENAMES["roulade"], "name": "roulade", "kind": "episodic",
                        "duration_s": SET_ROULADE_DURATION_S, "chain": True})
    return entries


def _validate_policy_set(set_dir: Path, manifest: dict, available: set[str]) -> list[str]:
    """Re-implement robotd's `SetManifest` rules so a bad set fails HERE, loudly.

    A manifest robotd cannot deserialize is dropped with no log line, and the robot runs its
    three built-in skills instead — the exact silent failure this check exists to prevent.
    """
    problems: list[str] = []
    policies = manifest.get("policies")
    if not isinstance(policies, list) or not policies:
        return ["policies[] is missing/empty -> robotd would silently use its 3 built-ins"]

    kinds_ok = {"episodic", "perpetual", "scripted"}
    seen_files: set[str] = set()
    seen_names: set[str] = set()
    skills: list[str] = []
    phase_entries = sitstand_entries = 0
    by_file: dict[str, dict] = {}

    for entry in policies:
        name_of_file = entry.get("file")
        if not isinstance(name_of_file, str) or not name_of_file or any(
                ch in name_of_file for ch in ("/", "\\")) or name_of_file.startswith("."):
            problems.append(f"file must be a plain name, got {name_of_file!r}")
            continue
        if name_of_file in seen_files:
            problems.append(f"duplicate file {name_of_file!r}")
        seen_files.add(name_of_file)
        by_file[name_of_file] = entry
        if not (set_dir / name_of_file).is_file():
            problems.append(f"{name_of_file}: missing in the set directory")

        kind = entry.get("kind")
        if kind not in kinds_ok:
            problems.append(f"{name_of_file}: kind {kind!r} is not one of {sorted(kinds_ok)}")

        command = entry.get("command") or {}
        encoding = command.get("encoding")
        is_phase = encoding == "phase" or "period_s" in command
        is_posture = encoding == "posture_flag"
        if is_phase:
            phase_entries += 1
            if not isinstance(command.get("period_s"), (int, float)) or command["period_s"] <= 0:
                problems.append(f"{name_of_file}: phase entry needs command.period_s > 0")
        if is_posture:
            sitstand_entries += 1
        if kind == "episodic" and not is_phase and not is_posture:
            duration = entry.get("duration_s")
            if not isinstance(duration, (int, float)) or duration <= 0:
                problems.append(f"{name_of_file}: a constant-command episodic skill needs duration_s > 0")
            skill_name = entry.get("name") or Path(name_of_file).stem
            if skill_name in ("ground_pick", "sit_toggle"):
                problems.append(f"{name_of_file}: skill name {skill_name!r} is daemon-owned and dropped")
            if skill_name in seen_names:
                problems.append(f"{name_of_file}: duplicate skill name {skill_name!r}")
            seen_names.add(skill_name)
            skills.append(skill_name)

    if phase_entries > 1:
        problems.append("more than one phase entry: robotd only reads the first walking one")
    if sitstand_entries > 1:
        problems.append("more than one posture_flag entry: robotd only reads the first")

    # Zero-config depends on the default file names; a load-bearing entry must not be missing.
    expected_kind = {"walk": "perpetual", "sitstand": "scripted", "ground_pick": "episodic"}
    for slot, kind in expected_kind.items():
        if slot not in available:
            continue
        entry = by_file.get(SET_FILENAMES[slot])
        if entry is None:
            problems.append(f"{slot}: no entry for {SET_FILENAMES[slot]} (robotd's default file name)")
        elif entry.get("kind") != kind:
            problems.append(f"{slot}: kind must be {kind!r}, got {entry.get('kind')!r}")

    if "sitstand" in available:
        entry = by_file.get(SET_FILENAMES["sitstand"], {})
        if (entry.get("command") or {}).get("encoding") != "posture_flag":
            problems.append("sitstand: command.encoding must be posture_flag, else ramp_s/unwind_s are ignored")
    if "ground_pick" in available:
        entry = by_file.get(SET_FILENAMES["ground_pick"], {})
        if (entry.get("command") or {}).get("encoding") != "phase":
            problems.append("ground_pick: command.encoding must be phase, else robotd never drives the cycle")

    want_skills = {s for s in ("kick_left", "kick_right", "roulade") if s in available}
    if set(skills) != want_skills:
        problems.append(f"skill entries {sorted(skills)} != available one-shots {sorted(want_skills)}")

    return problems


def _install_sh(set_name: str) -> str:
    """Board-side installer: copy the set, switch `current`, normalise [policy], restart."""
    return """#!/bin/sh
# Install this Microduck policy set on the robot. Fully offline — no Hub, no network.
#
#   scp -r exports/policy_set user@<BOARD_IP>:/tmp/
#   ssh user@<BOARD_IP> 'sudo sh /tmp/policy_set/install.sh'
#   ssh user@<BOARD_IP> 'sudo sh /tmp/policy_set/install.sh my-set-v2'   # other release name
#
# What it does, in order:
#   1. copies the set into /opt/robot/policies/releases/<name>
#   2. points /opt/robot/policies/current at it (the only place robotd reads)
#   3. returns every slot to its default, so a stale `policy load` path cannot win
#   4. writes the tuning numbers the trained policies need (backup of robotd.toml kept)
#   5. restarts robotd
set -eu

NAME="${1:-__SET_NAME__}"
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=/opt/robot/policies
DEST="$ROOT/releases/$NAME"
CONF=/etc/robot/robotd.toml
SLOTS="walk,stand,sitstand,ground_pick,kick_left,kick_right,roulade"

# $DEST gets rm -rf'd below: never let a stray argument widen that.
case "$NAME" in
    ""|"."|".."|*/*) echo "!! bad release name: '$NAME'" >&2; exit 2 ;;
esac

echo "==> copy set: $HERE -> $DEST"
sudo mkdir -p "$ROOT/releases"
sudo rm -rf "$DEST"
sudo cp -a "$HERE" "$DEST"
sudo chmod -R a+rX "$DEST"

if [ ! -f "$DEST/velstand.onnx" ]; then
    echo "!! $DEST has no velstand.onnx (the walk slot) - refusing to switch current" >&2
    exit 1
fi

if [ -e "$ROOT/current" ] && [ ! -L "$ROOT/current" ]; then
    echo "!! $ROOT/current is not a symlink; moving it aside first"
    sudo mv "$ROOT/current" "$ROOT/current.bak-$(date +%Y%m%d-%H%M%S)"
fi

echo "==> current -> releases/$NAME"
sudo ln -sfn "releases/$NAME" "$ROOT/current"

# Our policies are trained UNFILTERED with action_scale 1.0 (AGENTS.md). robotd's factory
# 0.9 / 0.5 / 0.7 are the upstream alpha set's values and would silently soften the joints.
SETS="set:action_scale=__ACTION_SCALE__ set:head_lowpass=__HEAD_LOWPASS__ set:legs_lowpass=__LEGS_LOWPASS__"
if [ ! -f "$DEST/ball_kick_left.onnx" ]; then
    # Optional slot with no trained policy in this set: switch it off instead of leaving it
    # pointing at a file that is not there (that is what reports the robot degraded).
    SETS="$SETS set:kick_left=none"
fi

if [ -f "$CONF" ]; then
    echo "==> [policy]: slots -> defaults, tuning $SETS"
    sudo cp -a "$CONF" "$CONF.bak-$(date +%Y%m%d-%H%M%S)"
    sudo python3 - "$CONF" "unset:$SLOTS" $SETS <<'PY'
import re
import sys

conf, unset, sets = sys.argv[1], [], {}
for arg in sys.argv[2:]:
    if arg.startswith("unset:"):
        unset = [s for s in arg.split(":", 1)[1].split(",") if s]
    elif arg.startswith("set:"):
        key, value = arg.split(":", 1)[1].split("=", 1)
        sets[key] = value

# utf-8-sig on the way in: a robotd.toml written by some editor may carry a BOM, which a
# TOML parser rejects; reading and writing it back without one is the safe direction.
with open(conf, encoding="utf-8-sig") as handle:
    original = handle.read()
lines = original.splitlines()

# A [policy] with a trailing comment is still the [policy] table; missing it would append a
# second one and every key under it would land in the last table of the file instead.
start = next((i for i, line in enumerate(lines)
              if re.match(r"^\\[policy\\]\\s*(#.*)?$", line.strip())), None)
if start is None:
    lines += ["", "[policy]"]
    start = len(lines) - 1


try:
    import tomllib
except ModuleNotFoundError:
    # pre-3.11 python on the board: the duplicate-key guard is skipped, nothing else changes.
    tomllib = None


def section_end():
    for i in range(start + 1, len(lines)):
        text = lines[i].strip()
        if text.startswith("[") and text.endswith("]"):
            return i
    return len(lines)


def unparsable(document):
    if tomllib is None:
        return None
    try:
        tomllib.loads(document)
    except Exception as error:
        return str(error)
    return None


# A stale absolute path from an older `policy load` beats the defaults inside the new set,
# so the slot keys go first.
if unset:
    drop = re.compile(r"^\\s*(" + "|".join(re.escape(s) for s in unset) + r")\\s*=")
    lines[:] = [line for i, line in enumerate(lines)
                if not (start < i < section_end() and drop.match(line))]

# Only an UNCOMMENTED key is the live one. `# action_scale = 0.9` is documentation: matching
# it uncomments the example and leaves the real value further down the same table, which is a
# duplicate key - robotd then rejects the whole file and never opens its socket.
for key, value in sets.items():
    end = section_end()
    pattern = re.compile(r"^\\s*" + re.escape(key) + r"\\s*=")
    hit = next((i for i in range(start + 1, end) if pattern.match(lines[i])), None)
    rendered = '"none"' if value == "none" else value
    line = key + " = " + rendered
    if hit is None:
        lines.insert(end, line)
    else:
        lines[hit] = line

text = "\\n".join(lines) + "\\n"

# Never hand robotd a config it cannot parse: that is a daemon that exits on start, a socket
# that never appears, and nothing on the board saying why. The backup above is the way back.
broken = unparsable(original)
if broken:
    sys.exit("%s does not parse as shipped (%s); leaving it alone - restore %s.bak-*"
             % (conf, broken, conf))
broken = unparsable(text)
if broken:
    sys.exit("refusing to write %s: this edit would not parse (%s)" % (conf, broken))

with open(conf, "w", encoding="utf-8") as handle:
    handle.write(text)
print("[policy] slots reset; tuned: " + ", ".join(sorted(sets)))
PY
else
    echo "!! $CONF missing: set [policy] by hand: $SETS" >&2
fi

echo "==> restart robotd"
sudo systemctl restart robotd
sleep 2

# `systemctl restart` returns 0 once Type=exec has forked, so a robotd that exits immediately
# still looks like success here - and the only symptom left is robotctl complaining about a
# socket nobody is listening on. Say what actually happened instead.
if ! sudo systemctl is-active --quiet robotd; then
    echo "!! robotd is not running: the set is installed but nothing is using it" >&2
    sudo journalctl -u robotd -n 20 --no-pager >&2 || true
    echo "undo:  sudo cp -a $CONF.bak-<stamp> $CONF && sudo systemctl restart robotd" >&2
    exit 3
fi

echo "==> installed '$NAME'"
robotctl policy list || true
echo
echo "next:  robotctl health"
echo "then:  robotctl robot init ; robotctl robot enable    (hand on the robot!)"
echo "undo:  sudo ln -sfn releases/<previous> $ROOT/current && sudo systemctl restart robotd"
""".replace("__SET_NAME__", set_name).replace("__ACTION_SCALE__", SET_POLICY_KEYS["action_scale"]) \
   .replace("__HEAD_LOWPASS__", SET_POLICY_KEYS["head_lowpass"]) \
   .replace("__LEGS_LOWPASS__", SET_POLICY_KEYS["legs_lowpass"])


def _set_readme(set_name: str, available: set[str]) -> str:
    table = []
    order = ["walk", "standup", "sitstand", "ground_pick", "kick_left", "kick_right", "roulade"]
    loaded = {
        "walk": "walk 槽（常驻）",
        "standup": "stand 槽（默认 none，可选加载）",
        "sitstand": "sitstand 槽（posture flag）",
        "ground_pick": "ground_pick 槽（phase 周期 4.0 s）",
        "kick_left": "kick_left 槽 + `robot do kick_left`（0.5 s）",
        "kick_right": "kick_right 槽 + `robot do kick_right`（0.5 s）",
        "roulade": "roulade 槽 + `robot do roulade`（1.0 s，按住连翻）",
    }
    for slot in order:
        if slot not in available:
            continue
        table.append(f"| `{SET_FILENAMES[slot]}` | {loaded[slot]} |")
    missing = [] if "kick_left" in available else [
        "- 本套没有 `ball_kick_left.onnx`（左脚还没练过）→ 安装脚本会把 `kick_left` 槽设为 `none`。"
        "要补：`uv run python scripts_cui/train_all.py --tasks kick_left`（工具会自动设 "
        "`MICRODUCK_KICK_FOOT=left`，**不用手改常量**），训完再 `--export-only` 重新生成策略集。",
    ]
    return f"""# Microduck 本地策略集（离线，`{set_name}`）

这个目录是**直接上板**用的：7 个槽的策略 + 一份 `robotd` 认的 `manifest.json` + 安装脚本。
全程不联网、不碰 Hugging Face。

## 装到机器人（三条命令）

在**仓库根目录**（`microduck_rl/`）执行：

```bash
# 训练机上（把 <BOARD_IP> 换成板子 IP，用户是 user）
scp -r exports/policy_set user@<BOARD_IP>:/tmp/

# 板上：拷进 releases/、切 current、归一化 [policy]、重启 robotd
ssh user@<BOARD_IP> 'sudo sh /tmp/policy_set/install.sh'

# 板上验收
robotctl policy list
robotctl health
```

安装脚本做的事：拷到 `/opt/robot/policies/releases/{set_name}/` → `current` 指向它 →
**清掉七个槽上残留的 `policy load` 绝对路径**（否则旧路径会赢）→ 写
`action_scale=1.0 / head_lowpass=1.0 / legs_lowpass=1.0`（修改前备份 `/etc/robot/robotd.toml.bak-…`）
→ 重启 `robotd`。

写 `[policy]` 只用**未注释**的那一行做锚点：`# action_scale = 0.9` 这类是文档示例，
把它们取消注释会和下面的真值撞成重复键，`robotd` 会拒绝整个文件、直接退出，
表现就是 `/run/robotd.sock` 不存在、`robotctl health` 报 "cannot reach robotd"。
脚本写完会用 `tomllib` 复核一遍（原文件或结果任一解析不了就不写、直接报错退出），
重启后再确认 `robotd` 真的 active，否则打印 `journalctl -u robotd` 尾部并以 3 退出。

> 文件名已经改成 robotd 的出厂默认名（`velstand.onnx`、`alpha_sitstand.onnx`、
> `alpha_ground_pick.onnx`、`ball_kick_*.onnx`、`roulade.onnx`），所以**不需要任何
> `policy load`**。manifest 里的 `file` 与磁盘文件一一对应。

## 文件与槽位

| 板上的文件 | 作用 |
|---|---|
{chr(10).join(table)}

## manifest.json（robotd 唯一的入口）

- `walk` → `kind: perpetual`（常驻步态）
- `sitstand` → `kind: scripted` + `command.encoding: posture_flag`，
  `ramp_s: {SET_SITSTAND_RAMP_S}`、`unwind_s: {SET_SITSTAND_RISE_S}`
- `ground_pick` → `kind: episodic` + `command.encoding: phase`，
  `period_s: {SET_GROUND_PICK_PERIOD_S}`、`end_phase: {SET_GROUND_PICK_END_PHASE}`
- `kick_left/right` → `episodic`，`duration_s: {SET_KICK_DURATION_S}`（不连发）
- `roulade` → `episodic`，`duration_s: {SET_ROULADE_DURATION_S}`，`chain: true`（按住连翻）

> 注意：`robotd` 解析失败时**没有任何日志**，会静默退回 3 个内置技能。
> 所以只在**这个目录**里改这些字段；不要用训练仓库 `exports/src_files/manifest.json`
> （那是来源记录，形状完全不同）。

## 验证 / 回滚

```bash
robotctl policy list                    # 七个槽都应指向本套文件
robotctl health                         # 不应出现 policy unavailable
robotctl robot init                     # 走到默认站姿（纯位置控制，不需要策略）
robotctl robot enable                   # 交给策略 —— 手扶着机器人！
robotctl monitor                        # mode=walk / loop 50 Hz / applied 有值

# 整组回滚到上一套
sudo ln -sfn releases/<上一套> /opt/robot/policies/current
sudo systemctl restart robotd
# 只回滚某槽
sudo robotctl policy reset walk
```

## 备注

- `stand` 槽默认是 `none`（VelStand 自己会站）。本套附带了 `alpha_stand.onnx`
  （起身/站立网络），要启用：`sudo robotctl policy load stand /opt/robot/policies/current/alpha_stand.onnx`
  ——注意它训练时按走路增益，启用后会比官方 alpha_stand 硬，先在吊架上试。
- `gain` 保持出厂 `200` 先试；抖/嗡往下调、软/顶不住往上调，一次只改一个数。
- 本套 `action_scale` 必须保持 `1.0`（训练时就是 1.0，`AGENTS.md`：策略不加动作低通）。
{chr(10).join(missing)}
"""


def build_policy_set(entries: list[dict], src_dir: Path, set_dir: Path,
                     set_name: str) -> tuple[Path, list[str]]:
    """Build the on-robot policy set at `set_dir` from the raw exports in `src_dir`.

    `exports/` holds exactly two directories and they are not interchangeable:
    `src_files/` (raw, slot-named, plus the provenance record) and `policy_set/`
    (robotd's default names + robotd-format manifest + install.sh). Returns (dir, problems).
    """
    if set_dir.exists():
        shutil.rmtree(set_dir)
    set_dir.mkdir(parents=True)

    available: set[str] = set()
    for entry in entries:
        target_name = SET_FILENAMES.get(entry["slot"])
        if target_name is None:
            continue  # velocity: not loaded by the daemon
        src = src_dir / entry["file"]
        if not src.is_file():
            continue
        shutil.copy2(src, set_dir / target_name)
        available.add(entry["slot"])

    manifest = {"schema_version": 2, "policies": _set_manifest_policies(available)}
    _write_text(set_dir / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    _write_text(set_dir / "install.sh", _install_sh(set_name))
    _write_text(set_dir / "README.md", _set_readme(set_name, available))
    problems = _validate_policy_set(set_dir, manifest, available)
    return set_dir, problems


EXPORTS_README = """# Microduck 策略导出目录

本目录由 `scripts_cui/train_all.py --export-only`（或一次完整训练结束时）自动生成，
**不要手工编辑**。每个文件都是一个 65 维观测 -> 15 维动作的策略；导出时观测归一化器
已烘焙进图，只能用 `scripts/export.py` 生成，不能手工转换 checkpoint。

> **导出成功 ≠ 训练成功**。导出阶段只扫描"磁盘上已有的最新 checkpoint"逐个导出：
> 某个训练任务失败（例如 8 GB 显存 OOM）时，它只会缺失对应的 ONNX（或 walk 槽指向
> `velocity.onnx`），其它任务照常导出。每次批次的训练结果见 `manifest.json` 的 `train_failures`
> 与终端最后的 Summary（`FAILED: ...`），别只看本目录有没有文件。
>
> **本目录（`exports/src_files/`）是"原始导出 + 来源记录"，不是给机器人的。** 上板目录是
> 同级的 `exports/policy_set/` —— 里面的 `.onnx` 已改成 robotd 的出厂文件名，`manifest.json`
> 是 `robotd` 认的 `{"policies":[...]}` 形状，并带一个板上可直接跑的 `install.sh`。
> 全离线，不需要 Hub（`uv run publish` 是另一条联网的路，这里用不到）。

## 文件与 slot 对应

（下面是 `src_files/` 里的文件名；上板用的 `policy_set/` 里已改成 robotd 的出厂名，
例如 `walk.onnx` → `velstand.onnx`，对应表见 `../policy_set/README.md`。）

| 文件 | 训练任务 | 机器人 slot | 说明 |
|---|---|---|---|
| `walk.onnx` | VelStand | `walk` | VelStand = 走 + 摔倒恢复 + 身体姿态。**没有 VelStand 时这个文件不存在**，`walk` 槽在 `manifest.json` 里指向 `velocity.onnx`（没有恢复） |
| `velocity.onnx` | Velocity | `walk`（无 VelStand 时）/（否则不直接上机） | walk 的基础策略，也是 VelStand 的热启动源 |
| `standup.onnx` | StandUp | `stand`（可选） | 官方默认 `stand = "none"`，VelStand 自己会站 |
| `sitstand.onnx` | SitStand | `sitstand` | 坐 <-> 站 |
| `ground_pick.onnx` | GroundPick | `ground_pick` | 下蹲叼物 |
| `kick_left.onnx` | BallKick（`MICRODUCK_KICK_FOOT=left`） | `kick_left` | `--tasks kick_left` 即可，工具自动切脚 |
| `kick_right.onnx` | BallKick（`MICRODUCK_KICK_FOOT=right`） | `kick_right` | 同上 |
| `roulade.onnx` | Roulade | `roulade` | 前滚翻 |

## 部署到机器人（离线本地策略集）

**别直接拷 `src_files/*.onnx` 上板。** 上板用的是同级的 `exports/policy_set/`：里面已改成
robotd 的出厂文件名、带一份 robotd 认的 `manifest.json`、以及一个板上直接跑的 `install.sh`。

```bash
# 训练机上，在仓库根目录（microduck_rl/）执行；
# <BOARD_IP>/<用户> 按板子实际填：本机板子上是 user
scp -r exports/policy_set user@<BOARD_IP>:/tmp/

# 板上：拷进 releases/、切 current、归一化 [policy]、重启 robotd（配置自动备份）
ssh user@<BOARD_IP> 'sudo sh /tmp/policy_set/install.sh'

# 板上验收
robotctl policy list
robotctl health
```

manifest 字段、文件名对应关系、回滚、可选 `stand` 加载，见 `../policy_set/README.md`。

> 本项目**完全离线**：不用 `uv run publish` / Hugging Face（那条路要联网，而且 `publish`
> 只能发常量指令的单策略，`ground_pick`/`sitstand` 这种 phase / posture_flag 的本来就发不了）。

只临时对比一个文件时才用 `policy load` 指向**持久**绝对路径：

```bash
# 没有 VelStand 时这一份就是 velocity.onnx —— 看 manifest.json 里 walk 槽指向哪个文件
scp exports/src_files/walk.onnx user@<BOARD_IP>:/home/user/walk_v2.onnx
sudo robotctl policy load walk /home/user/walk_v2.onnx    # 槽里存绝对路径，文件别删
```

> 槽位里存的是**绝对路径**；`manifest.json` 只在 `/opt/robot/policies/current/` 被读。
> 回退某槽：`sudo robotctl policy reset <slot>`；整组回退：把 `current` 指回上一套再重启 robotd。

## 校验

每个文件的输入必须是 `[1,65]`、输出 `[1,15]`，否则 `robotd` 会在加载时拒绝。

> ⚠️ **板端 robotd 目前还是 61/14**（`duck-ipc-proto::POLICY_OBS_LEN / POLICY_ACTION_LEN`）。
> 本分支训练出来的策略是 **65/15**（2026-12 起的 `mouth-v1` 布局，嘴是第 15 个动作），
> 在 robotd 升级到同一布局之前会被**拒绝加载**。上板前先确认这一条，不要把 65/15
> 的 `manifest.json` 当成“可部署”。
`manifest.json` 记录了每个文件的来源（任务/run/checkpoint/迭代数/大小/sha256）。

`policy_set/manifest.json` 额外按 robotd 的 `SetManifest` 规则校验过（槽位文件按出厂名解析、
技能条目能成为 `robot do <name>`、`phase`/`posture_flag` 条目不会被误当技能）。校验失败时
`train_all.py` 会以退出码 1 结束，并明确说"不要把这套拷上板"。
"""


def write_exports_docs(exports_dir: Path, entries: list[dict], warnings: list[str],
                       mode: str, failures: list[dict] | None = None,
                       export_failures: list[dict] | None = None) -> None:
    failures = failures or []
    export_failures = export_failures or []
    manifest = {
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": mode,
        "task_set": "Microduck deploy skills (flat)",
        "policy_contract": {"obs": [1, 65], "actions": [1, 15], "control_hz": 50},
        "exports": entries,
        "train_failures": [
            {"slot": f.get("slot"), "task": f.get("task"), "exit": f.get("exit"),
             "envs": f.get("envs"), "attempts": f.get("attempts"), "note": f.get("note")}
            for f in failures
        ],
        "export_failures": [
            {"slot": f.get("slot"), "checkpoint": f.get("checkpoint"),
             "exit": f.get("exit"), "log": f.get("log"), "reason": f.get("reason")}
            for f in export_failures
        ],
        "warnings": warnings,
    }
    (exports_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (exports_dir / "README.md").write_text(EXPORTS_README, encoding="utf-8")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def _parse_task_envs(spec: str) -> dict[str, int]:
    """Parse `--task-envs walk=1024,sitstand=1024` into {slot: envs}."""
    out: dict[str, int] = {}
    for item in (spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise SystemExit(f"--task-envs expects slot=N entries, got {item!r}")
        slot, _, raw = item.partition("=")
        slot = slot.strip()
        if slot not in TASK_BY_SLOT:
            raise SystemExit(f"--task-envs: unknown slot {slot!r}; available: {', '.join(SLOT_ORDER)}")
        try:
            n = int(raw)
        except ValueError:
            raise SystemExit(f"--task-envs: {slot} expects an integer, got {raw!r}")
        if n < 1:
            raise SystemExit(f"--task-envs: {slot} must be >= 1")
        out[slot] = n
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="train_all.py",
        description="Train all deployable Microduck skills (continue by default) and export "
                    "slot-named ONNX files into one directory.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fresh", action="store_true",
                      help="retrain every task from scratch (default: continue from newest checkpoint)")
    mode.add_argument("--continue", dest="fresh", action="store_false",
                      help="resume each task from its newest checkpoint, train only missing ones (default)")
    p.set_defaults(fresh=False)
    p.add_argument("--tasks", default="",
                   help="comma-separated slots or task ids (default: every deploy slot); e.g. walk,sitstand")
    p.add_argument("--num-envs", type=int, default=4096,
                   help="default parallel envs per training job (default 4096); heavy full-collision "
                        "tasks (sitstand, walk) default to 1024 on small GPUs - see --task-envs")
    p.add_argument("--task-envs", default="",
                   help="per-task env override, e.g. walk=2048,sitstand=2048 (defaults: "
                        + ",".join(f"{k}={v}" for k, v in DEFAULT_TASK_ENVS.items()) + ")")
    p.add_argument("--max-iterations", type=int, default=0,
                   help="override the iteration budget for every task (0 = use each task cfg's official budget)")
    p.add_argument("--export-only", action="store_true",
                   help="skip training, only refresh exports/ and the policy set")
    p.add_argument("--no-export", action="store_true", help="skip export + policy set")
    p.add_argument("--exports-dir", default=str(DEFAULT_EXPORTS),
                   help="container directory (default: <repo>/exports); inside it the tool writes "
                        f"{EXPORTS_SRC_DIR}/ (raw exports) and {EXPORTS_SET_DIR}/ (on-robot set)")
    p.add_argument("--policy-set-dir", default="",
                   help="override the on-robot directory (default: <exports-dir>/"
                        f"{EXPORTS_SET_DIR}; robotd-format manifest + default-named ONNX + install.sh)")
    p.add_argument("--set-name", default=SET_DEFAULT_NAME,
                   help="release name the board-side install script creates under "
                        f"/opt/robot/policies/releases (default: {SET_DEFAULT_NAME})")
    p.add_argument("--no-policy-set", action="store_true",
                   help="skip building the on-robot policy set directory")
    p.add_argument("--bc-expert", default="", help="override VelStand stand-up BC teacher (.pt)")
    p.add_argument("--bc-anchor", default="", help="override VelStand walk BC anchor (.pt)")
    p.add_argument("--stop-on-error", action="store_true", help="abort the batch on the first failing task")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    p.add_argument("--list-tasks", action="store_true", help="print the task table and current state, exit")
    args = p.parse_args(argv)
    args.task_envs_map = _parse_task_envs(args.task_envs)
    return args


def resolve_tasks(arg: str) -> list[Task]:
    if not arg.strip():
        return list(TASKS)
    wanted = [w.strip() for w in arg.split(",") if w.strip()]
    out: list[Task] = []
    unknown: list[str] = []
    for w in wanted:
        if w in TASK_BY_SLOT:
            out.append(TASK_BY_SLOT[w])
        else:
            hits = [t for t in TASKS if t.task_id == w]
            if not hits:
                unknown.append(w)
            for t in hits:
                if t not in out:
                    out.append(t)
    if unknown:
        raise SystemExit(f"unknown slot/task: {', '.join(unknown)}\n"
                         f"available slots: {', '.join(SLOT_ORDER)}")
    return [t for t in TASKS if t in out]  # keep canonical order


def print_task_table(kick_foot: str) -> None:
    _log(f"BallKick 默认 KICK_FOOT = \"{_source_kick_foot()}\" "
         f"({KICK_CFG.relative_to(REPO)}:41)；两只脚都能训：工具对 kick_left/kick_right 任务分别设 "
         f"MICRODUCK_KICK_FOOT=left/right（无 checkpoint 时记为 no checkpoint；当前环境覆盖 = \"{kick_foot}\"）。")
    header = f"{'slot':<12} {'task id':<34} {'experiment':<17} {'budget':>7}  state"
    _log(header)
    _log("-" * len(header))
    for t in TASKS:
        st = latest_state(t.experiment)
        if st is None:
            state = "no checkpoint"
        else:
            state = f"{st.run_name}/{st.ckpt.name}"
        flag = "" if t.trainable else "  (not trainable)"
        _log(f"{t.slot:<12} {t.task_id:<34} {t.experiment:<17} {t.budget:>7,}  {state}{flag}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    kick_foot = _kick_foot()
    if args.num_envs < 1:
        raise SystemExit("--num-envs must be >= 1")
    if args.max_iterations < 0:
        raise SystemExit("--max-iterations must be >= 0 (0 = official budgets)")
    if args.list_tasks:
        print_task_table(kick_foot)
        return 0

    selected = resolve_tasks(args.tasks)

    stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    batch_log = BATCH_LOG_ROOT / stamp
    batch_log.mkdir(parents=True, exist_ok=True)
    exports_root = Path(args.exports_dir).expanduser()
    if not exports_root.is_absolute():
        exports_root = (REPO / exports_root).resolve()
    src_dir = exports_root / EXPORTS_SRC_DIR          # raw exports: <slot>.onnx + provenance
    if args.policy_set_dir:
        deploy_dir = Path(args.policy_set_dir).expanduser()
        if not deploy_dir.is_absolute():
            deploy_dir = (REPO / deploy_dir).resolve()
    else:
        deploy_dir = exports_root / EXPORTS_SET_DIR   # on-robot set
    started = time.time()

    _banner("Microduck: train all skills -> exports/src_files/ -> exports/policy_set/")
    _log(f"repo       : {REPO}")
    _log(f"mode       : {'FRESH (retrain all)' if args.fresh else 'CONTINUE (resume newest checkpoints)'}")
    _log(f"batch log  : {batch_log}")
    _log(f"exports    : {exports_root}   (container)")
    _log(f"  src_files: {src_dir}   (raw <slot>.onnx + provenance record)")
    _log(f"  policy_set: {deploy_dir}   (the directory you copy to the robot)")

    # ---- Phase 1: training ----------------------------------------------------------
    results: list[dict] = []
    batch_state: dict[str, State] = {}

    if args.export_only:
        _log("\n[phase 1] skipped (--export-only)")
        if args.dry_run:
            _log("\n[phase 2] would export the newest checkpoint of each task (dry run).")
            for t in selected:
                st = latest_state(t.experiment)
                name = "walk.onnx (or velocity.onnx)" if t.slot == "walk" else f"{t.slot}.onnx"
                _log(f"  {name:<22} <- {st.run_name + '/' + st.ckpt.name if st else '（无 checkpoint，跳过）'}")
            return 0
    else:
        # Up-front DISPLAY plan: a dependency produced earlier in this same batch has no
        # checkpoint yet, so allow it to count as "pending" here; the real plan is
        # recomputed per task right before it runs (see below). Both kick feet are
        # trainable in one batch: each job gets its own MICRODUCK_KICK_FOOT.
        planned_slots = frozenset(t.slot for t in selected)
        display_jobs: list[Job] = []
        for t in selected:
            display_jobs.append(plan_job(t, args, kick_foot, args.bc_expert, args.bc_anchor,
                                         batch_walk=None, batch_stand=None,
                                         planned_slots=planned_slots))
        print_plan(display_jobs, args)
        if args.dry_run:
            _log("\nDry run - nothing launched.")
            return 0

        _log("")
        for i, t in enumerate(selected, 1):
            # Recompute with the checkpoints that actually exist NOW (earlier tasks done).
            job = plan_job(t, args, kick_foot, args.bc_expert, args.bc_anchor,
                           batch_walk=batch_state.get("velocity"),
                           batch_stand=batch_state.get("standup"))
            if job.action in ("done", "blocked"):
                _log(f"\n[{i}/{len(selected)}] {t.slot}: {job.action.upper()} - {job.reason}")
                results.append({"slot": t.slot, "task": t.task_id, "action": job.action,
                                "exit": 0, "duration": 0.0, "envs": 0, "attempts": 0,
                                "run": "-", "note": job.reason})
                continue
            if not job.cmd:
                _log(f"\n[{i}/{len(selected)}] {t.slot}: 跳过（没有可执行命令：{job.reason}）")
                results.append({"slot": t.slot, "task": t.task_id, "action": "blocked",
                                "exit": 0, "duration": 0.0, "envs": 0, "attempts": 0,
                                "run": "-", "note": job.reason})
                continue

            log_path = batch_log / f"{i:02d}-{t.slot}.log"
            envs = _task_envs(t, args)
            _banner(f"[{i}/{len(selected)}] {t.slot}  <-  {t.task_id}   [envs={envs}]   ({job.reason})")
            t0 = time.time()
            attempts = 1
            while True:
                rc = run_streaming(job.cmd, log_path, extra_env=job.env, append=attempts > 1)
                if rc == 0:
                    break
                # 8 GiB cards OOM on the full-collision tasks; halve and retry instead of
                # failing the whole batch. (naccdmax/naconmax scale with nconmax*nworld.)
                if (attempts <= OOM_RETRY_LIMIT and envs > OOM_RETRY_MIN_ENVS
                        and _log_has_oom(log_path)):
                    prev = envs
                    envs = max(OOM_RETRY_MIN_ENVS, envs // 2)
                    attempts += 1
                    _log(f"[retry] {t.slot}: 显存不足（{prev} envs）→ 用 {envs} envs 重试 "
                         f"({attempts - 1}/{OOM_RETRY_LIMIT})")
                    job = plan_job(t, args, kick_foot, args.bc_expert, args.bc_anchor,
                                   batch_walk=batch_state.get("velocity"),
                                   batch_stand=batch_state.get("standup"),
                                   num_envs=envs)
                    if not job.cmd:
                        break
                    continue
                break
            duration = time.time() - t0
            state = latest_state(t.experiment)
            if state is not None:
                batch_state[t.slot] = state
            results.append({
                "slot": t.slot, "task": t.task_id,
                "action": "trained" if rc == 0 else "FAILED",
                "exit": rc, "duration": duration, "envs": envs, "attempts": attempts,
                "run": state.run_name if state else "-",
                "note": job.reason,
            })
            if rc != 0:
                oom = _log_has_oom(log_path)
                hint = "（显存不足；已自动降 envs 重试过。可用 --task-envs 指定更小值）" if oom else ""
                _log(f"[error] {t.slot} 训练失败（exit {rc}）{hint}，日志 {log_path}")
                if args.stop_on_error:
                    break
            time.sleep(0.5)

    # ---- Phase 2: export -----------------------------------------------------------
    entries: list[dict] = []
    warnings: list[str] = []
    export_failures: list[dict] = []
    # Export EVERY skill that has a checkpoint, never just the ones selected for training:
    # running `--tasks sitstand,walk` must not shrink exports/ (and its manifest) to those.
    export_tasks = [t for t in TASKS if t.slot != "walk"]
    if args.no_export:
        _log("\n[phase 2] skipped (--no-export)")
    else:
        _banner("[phase 2] raw export -> exports/src_files/ (all available checkpoints)")
        entries, warnings, export_failures = export_all(export_tasks, src_dir, batch_log)
        train_failures = [r for r in results if r["exit"] != 0]
        write_exports_docs(src_dir, entries, warnings, "fresh" if args.fresh else "continue",
                           failures=train_failures, export_failures=export_failures)
        _log(f"\n[phase 2] wrote {len(entries)} ONNX file(s) to {src_dir}")
        for w in warnings:
            _log(f"[warn] {w}")
        for f in export_failures:
            _log(f"[export error] {f['slot']}: 导出失败 (exit {f['exit']}), 日志 {f['log']}")

    # ---- Phase 3: offline policy set (what actually goes on the robot) -----------------
    set_dir: Path | None = None
    set_problems: list[str] = []
    if args.no_export:
        pass
    elif args.no_policy_set:
        _log("\n[phase 3] skipped (--no-policy-set)")
    elif not entries:
        _log("\n[phase 3] skipped: nothing was exported, so there is no set to build")
    else:
        _banner("[phase 3] on-robot policy set -> exports/policy_set/")
        set_dir, set_problems = build_policy_set(entries, src_dir, deploy_dir, args.set_name)
        _log(f"[set] {set_dir}   (release name on the board: {args.set_name})")
        for path in sorted(set_dir.iterdir()):
            _log(f"  {path.name}")
        if set_problems:
            for problem in set_problems:
                _log(f"[set error] {problem}")
        else:
            _log("[set] manifest checked against robotd's SetManifest rules (slots + skills resolved)")
        _log("")
        _log(f"Install : scp -r {set_dir.name} user@<BOARD_IP>:/tmp/   (from {set_dir.parent})")
        _log(f"          ssh user@<BOARD_IP> 'sudo sh /tmp/{set_dir.name}/install.sh'")

    # ---- Summary -------------------------------------------------------------------
    _banner("Summary")
    if results:
        header = f"{'slot':<12} {'envs':>6} {'action':<9} {'exit':>4} {'time':>9}  run"
        _log(header)
        _log("-" * len(header))
        for r in results:
            _log(f"{r['slot']:<12} {r.get('envs') or 0:>6,} {r['action']:<9} {r['exit']:>4} "
                 f"{_human_duration(r['duration']):>9}  {r['run']}")
    if entries:
        _log("")
        header = f"{'slot':<12} {'file':<22} {'size':>9} {'iteration':>10}  source"
        _log(header)
        _log("-" * len(header))
        for e in entries:
            _log(f"{e['slot']:<12} {e['file']:<22} {e['size_bytes']:>9,} {e['iteration']:>10}  "
                 f"{e['run']}/{e['checkpoint']}")
    _log("")
    _log(f"total time : {_human_duration(time.time() - started)}")
    _log(f"batch log  : {batch_log}")
    if not args.no_export:
        _log(f"exports    : {exports_root}   (container; not for the robot)")
        _log(f"  src_files: {src_dir}   (raw <slot>.onnx + provenance record)")
        if set_dir is not None:
            _log(f"  policy_set: {set_dir}   (the only directory to scp to the robot)")
        _log("")
        _log("Next:")
        _log(f"  manifest : {src_dir / 'manifest.json'}  (provenance only — NOT a robotd manifest)")
        if set_dir is not None:
            _log(f"  deploy   : {set_dir / 'README.md'}  (copy policy_set/, run install.sh on the board)")

    failed = [r for r in results if r["exit"] != 0]
    if failed:
        _log(f"\nFAILED (training): {', '.join(r['slot'] for r in failed)}")
        _log("  注意：导出阶段仍会把『磁盘上已有 checkpoint』的技能全部导出，"
             "所以 exports/src_files/ 里有文件不代表这些任务训练成功；")
        _log(f"  详见 {src_dir / 'manifest.json'} 的 train_failures。")
        _log(f"  重跑失败任务：uv run python scripts_cui/train_all.py --tasks "
             f"{','.join(r['slot'] for r in failed)}")
    if export_failures:
        _log(f"\nFAILED (export): {', '.join(f['slot'] for f in export_failures)}")
        _log("  训练成功但 ONNX 没导出来，exports/src_files/ 里对应文件缺失或仍是旧文件；"
             f"日志见上面 [export error] 行，manifest 的 export_failures 也有记录。")
        _log("  只重导（不重训）：uv run python scripts_cui/train_all.py --export-only")
    if set_problems:
        _log(f"\nFAILED (policy set): {len(set_problems)} problem(s) — do NOT copy this set to the robot")
        _log("  重新生成：uv run python scripts_cui/train_all.py --export-only")
    if failed or export_failures or set_problems:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
