from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from unilab.envs.locomotion.common.base import (
    BaseNoiseConfig,
    LocomotionBaseCfg,
    LocomotionBaseEnv,
    PdControlConfig,
)

C3_HIP_INDICES = np.asarray([0, 3, 6, 9], dtype=np.int32)
C3_FOOT_SENSOR_NAMES = ("FR", "FL", "RR", "RL")
C3_JOINT_NAMES = (
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
)


@dataclass
class NoiseConfig(BaseNoiseConfig):
    pass


@dataclass
class ControlConfig(PdControlConfig):
    Kp: float = 80.0
    Kd: float = 3.0
    hip_action_scale: float = 0.125
    non_hip_action_scale: float = 0.25
    clip_actions: float = 100.0


@dataclass
class Asset:
    base_name = "base_link"
    foot_name = "foot"
    ground = "floor"


@dataclass
class C3BaseCfg(LocomotionBaseCfg):
    noise_config: NoiseConfig = field(default_factory=NoiseConfig)  # type: ignore[assignment]
    control_config: ControlConfig = field(default_factory=ControlConfig)  # type: ignore[assignment]
    asset: Asset = field(default_factory=Asset)
    sim_dt: float = 0.002
    ctrl_dt: float = 0.02


def build_action_scale_vector(control_cfg: ControlConfig, num_action: int) -> np.ndarray:
    scale = np.full((num_action,), float(control_cfg.non_hip_action_scale), dtype=np.float32)
    scale[C3_HIP_INDICES] = float(control_cfg.hip_action_scale)
    return scale


class C3BaseEnv(LocomotionBaseEnv):
    _cfg: C3BaseCfg

    def get_foot_pos(self) -> np.ndarray:
        foot_names = ["FR_pos", "FL_pos", "RR_pos", "RL_pos"]
        foot_pos = [self._backend.get_sensor_data(name) for name in foot_names]
        return np.stack(foot_pos, axis=1)

    def get_foot_vel(self) -> np.ndarray:
        foot_names = ["FR_vel", "FL_vel", "RR_vel", "RL_vel"]
        foot_vel = [self._backend.get_sensor_data(name) for name in foot_names]
        return np.stack(foot_vel, axis=1)

    def get_foot_contact(self) -> np.ndarray:
        contact_names = [
            "FR_foot_contact",
            "FL_foot_contact",
            "RR_foot_contact",
            "RL_foot_contact",
        ]
        contacts = [self._backend.get_sensor_data(name) for name in contact_names]
        stacked = np.stack(contacts, axis=1)
        return np.linalg.norm(stacked, axis=2)
