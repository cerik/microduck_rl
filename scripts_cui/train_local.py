"""`train` with velstand's BC teachers taken from LOCAL checkpoints.

Exists because `distill.py` (official code, not modified here) resolves its two
expert-BC teachers — the get-up expert and the walk anchor — by DOWNLOADING them
from wandb, which needs an account. This driver keeps mjlab's `train` untouched
and just points `bc_cfg["checkpoint_path"]` / `bc_cfg["anchor_checkpoint_path"]`
at local `.pt` files first:

    MICRODUCK_BC_EXPERT=<model_N.pt> \\
    MICRODUCK_BC_ANCHOR=<model_N.pt> \\
        uv run python scripts_cui/train_local.py Mjlab-VelStand-Flat-MicroDuck ...

Everything else is forwarded verbatim, so it behaves exactly like `uv run train`
(tasks, `--env.*`, `--agent.*`). Without those two env vars it is a pass-through.

Why a script and not a CLI flag: `--agent.algorithm.bc-cfg` is parsed by tyro as
a fresh key:value dict, so overriding it would drop `coef`, `gate_tilt_deg`,
`gravity_slice`, ... and distill would KeyError. Patching the registered cfg
instance before mjlab copies it (registry.load_rl_cfg deep-copies) keeps every
other field intact.

It ALSO implements VelStand's LOCAL warm start (also unmodified official code):
mjlab resolves `--agent.load-run` only under `logs/rsl_rl/<experiment>/`, so a walk
checkpoint from the `velocity` experiment cannot be passed to the `velstand`
experiment by name. With

    MICRODUCK_WARM_START_CKPT=<logs/rsl_rl/velocity/<run>/model_N.pt> \\
        uv run python scripts_cui/train_local.py Mjlab-VelStand-Flat-MicroDuck ...

the checkpoint is staged into `logs/rsl_rl/velstand/_warmstart/`, the registered
VelStand RL cfg is pinned to resume from it, and MICRODUCK_WARM_START=1 is exported
so Patch 5 (tasks/mdp.py) restarts the curricula at 0. Without that env var this is
a no-op (a normal resume of a VelStand run still uses --agent.load-run directly).

Not used for `--hf-jobs`: the flag is intercepted from the `train` entry point
(train_hook.py matches argv[0] == "train"), and env vars do not travel to the
job anyway.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WARMSTART_ENV = "MICRODUCK_WARM_START_CKPT"
_STAGED_RUN = "_warmstart"


def _velstand_rl_cfg():
    """Pick the VelStand RlCfg that matches argv's task id (XL330 or HD1910)."""
    argv = " ".join(sys.argv[1:])
    if "HD1910" in argv:
        from mjlab_microduck.tasks.microduck_hd1910_env_cfg import (
            MicroduckHD1910VelStandRlCfg,
        )
        return MicroduckHD1910VelStandRlCfg
    from mjlab_microduck.tasks.microduck_velstand_env_cfg import MicroduckVelStandRlCfg
    return MicroduckVelStandRlCfg


def _apply_local_warm_start() -> None:
    """Stage an arbitrary .pt under the velstand experiment dir and pin resume to it."""
    src = os.environ.get(WARMSTART_ENV, "").strip()
    if not src:
        return
    src_path = Path(src).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"[train_local] {WARMSTART_ENV} not found: {src_path}")
    m = re.match(r"^model_(\d+)\.pt$", src_path.name)
    if not m:
        raise ValueError(
            f"[train_local] {WARMSTART_ENV} must be a checkpoint named model_<N>.pt, got {src_path.name}")

    rl_cfg = _velstand_rl_cfg()
    experiment = rl_cfg.experiment_name  # velstand | microduck_hd1910_velstand

    staged_dir = REPO / "logs" / "rsl_rl" / experiment / _STAGED_RUN
    staged_dir.mkdir(parents=True, exist_ok=True)
    for old in staged_dir.glob("model_*.pt"):
        if old.name != src_path.name:
            old.unlink(missing_ok=True)
    dst = staged_dir / src_path.name
    if not dst.is_file() or dst.stat().st_size != src_path.stat().st_size:
        shutil.copy2(src_path, dst)

    rl_cfg.resume = True
    rl_cfg.load_run = _STAGED_RUN
    rl_cfg.load_checkpoint = dst.name
    # Patch 5 reads this at runner.load() time: restart counters/curricula at 0.
    os.environ["MICRODUCK_WARM_START"] = "1"
    print(
        f"[train_local] WARM START from {src_path}\n"
        f"              staged -> {dst}\n"
        f"              {experiment} cfg resume=True load_run={_STAGED_RUN} "
        f"load_checkpoint={dst.name}; MICRODUCK_WARM_START=1 (curricula restart at 0)",
        flush=True,
    )


def _apply_local_bc_teachers() -> None:
    expert = os.environ.get("MICRODUCK_BC_EXPERT")
    anchor = os.environ.get("MICRODUCK_BC_ANCHOR")
    if not expert and not anchor:
        return

    # Importing the module runs the package __init__ (task registration), so the
    # cfg instance below is the very object the registry holds.
    rl_cfg = _velstand_rl_cfg()

    bc_cfg = getattr(rl_cfg.algorithm, "bc_cfg", None)
    if not bc_cfg:
        print(
            "[train_local] velstand has no bc_cfg (ENABLE_EXPERT_BC off?) - ignoring "
            "MICRODUCK_BC_EXPERT/MICRODUCK_BC_ANCHOR",
            file=sys.stderr,
        )
        return
    if expert:
        bc_cfg["checkpoint_path"] = expert
    if anchor:
        bc_cfg["anchor_checkpoint_path"] = anchor
    for key in ("checkpoint_path", "anchor_checkpoint_path"):
        if bc_cfg.get(key) and not os.path.isfile(bc_cfg[key]):
            raise FileNotFoundError(f"[train_local] {key} not found: {bc_cfg[key]}")
    print(
        f"[train_local] BC teachers: expert={bc_cfg.get('checkpoint_path') or 'wandb'} "
        f"anchor={bc_cfg.get('anchor_checkpoint_path') or 'wandb'}",
        flush=True,
    )


def main() -> int | None:
    _apply_local_warm_start()
    _apply_local_bc_teachers()
    from mjlab.scripts.train import main as mjlab_train_main

    return mjlab_train_main()


if __name__ == "__main__":
    sys.exit(main())
