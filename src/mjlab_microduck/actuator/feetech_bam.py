"""Seed the stateful Feetech goal limiter in BAM's mjlab bridge.

``1910_m6.json`` selects BAM's ``STS3215Actuator`` (``actuator: "sts3215"``). Its
``q_target_smooth`` — the state behind the firmware's goal-slope limiter — is
allocated in ``load_log()`` only, which mjlab never calls. The first
``compute_control`` then raises

    AttributeError: 'STS3215Actuator' object has no attribute 'q_target_smooth'

Plain ``FrictionDRBamActuator`` + ``json_path`` cannot be used for a Feetech
model without this subclass.

The same state also has to be reseeded after every reset: after an episode
reset, the limiter would otherwise slew from the previous episode's goal. With
the HD-1910 JSON's ``max_velocity=100`` rad/s the limiter never binds (supply
voltage and back-EMF bound the speed instead), so the reseed is a safety net for
anyone who lowers that value rather than a behaviour of the current model.
"""

from dataclasses import dataclass

import torch
from mjlab.actuator.actuator import ActuatorCmd

from .friction_dr_bam import FrictionDRBamActuator, FrictionDRBamActuatorCfg


class FeetechBamActuator(FrictionDRBamActuator):
    def initialize(self, mj_model, model, data, device) -> None:
        super().initialize(mj_model, model, data, device)
        self._bam_model.actuator.q_target_smooth = torch.zeros(
            (self._num_envs, len(self._dof_ids)), dtype=torch.float32, device=device
        )
        self._goal_reset_pending = torch.ones(
            (self._num_envs, 1), dtype=torch.bool, device=device
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            self._goal_reset_pending.fill_(True)
        else:
            self._goal_reset_pending[env_ids] = True

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        actuator = self._bam_model.actuator
        # Tensor mask, not an if: keeps the other worlds' goal histories intact
        # during a partial reset and avoids a GPU sync.
        actuator.q_target_smooth = torch.where(
            self._goal_reset_pending, cmd.pos, actuator.q_target_smooth
        )
        self._goal_reset_pending.zero_()
        return super().compute(cmd)


@dataclass(kw_only=True)
class FeetechBamActuatorCfg(FrictionDRBamActuatorCfg):
    def build(self, entity, target_ids, target_names) -> FeetechBamActuator:
        return FeetechBamActuator(self, entity, target_ids, target_names)
