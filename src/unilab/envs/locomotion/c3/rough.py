from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from unilab.assets import ASSETS_ROOT_PATH
from unilab.base import registry
from unilab.base.np_env import NpEnvState
from unilab.base.scene import SceneCfg, TerrainSceneCfg
from unilab.dtype_config import get_global_dtype
from unilab.envs.locomotion.common import rewards
from unilab.envs.locomotion.common.height_scan import (
    HeightScanConfig,
    base_height_from_scan,
    height_scan_obs,
    init_height_scan_sensor,
    terrain_out_of_bounds,
)
from unilab.envs.locomotion.common.rewards import RewardContext
from unilab.terrains import (
    SubTerrainCfg,
    TerrainGeneratorCfg,
    flat,
    hf_pyramid_slope,
    hf_pyramid_slope_inv,
    pyramid_stairs,
    pyramid_stairs_inv,
    random_rough,
    wave_terrain,
)

from .joystick import C3Commands, C3JoystickCfg, C3JoystickEnv, C3RewardConfig


@dataclass
class C3RoughCommands(C3Commands):
    vel_limit: list[list[float]] = field(
        default_factory=lambda: [[-2.0, -1.0, -1.75], [2.0, 1.0, 1.75]]
    )


@dataclass
class C3RoughRewardConfig(C3RewardConfig):
    phase_frequency: float = 1.5
    base_height_target: float = 0.5
    stand_still_command_threshold: float = 0.1
    joint_pos_penalty_stand_still_scale: float = 2.0
    feet_height_base: float = 0.5
    feet_height_target: float = 0.075
    feet_air_time_threshold: float = 0.3
    feet_gait_std: float = np.sqrt(0.5)
    feet_gait_max_err: float = 0.2
    feet_gait_velocity_threshold: float = 0.5
    feet_gait_command_threshold: float = 0.1


@dataclass
class C3RoughTerminationConfig:
    terrain_out_of_bounds: bool = True
    terrain_distance_buffer: float = 3.0


@dataclass(kw_only=True)
class C3RoughTerrainCfg(TerrainGeneratorCfg):
    size: tuple[float, float] = (8.0, 8.0)
    num_rows: int = 6
    num_cols: int = 6
    border_width: float = 1.0
    add_lights: bool = True
    horizontal_scale: float = 0.2

    sub_terrains: dict[str, SubTerrainCfg] = field(
        default_factory=lambda: {
            "flat": flat(proportion=0.0),
            "pyramid_stairs": pyramid_stairs(
                proportion=0.1,
                step_height_range=(0.025, 0.10),
                step_width=0.4,
                platform_width=3.0,
                border_width=0.2,
            ),
            "pyramid_stairs_inv": pyramid_stairs_inv(
                proportion=0.1,
                step_height_range=(0.025, 0.10),
                step_width=0.4,
                platform_width=3.0,
                border_width=0.2,
            ),
            "hf_pyramid_slope": hf_pyramid_slope(
                proportion=0.2,
                slope_range=(0.0, 0.3),
                platform_width=2.0,
                border_width=0.2,
            ),
            "hf_pyramid_slope_inv": hf_pyramid_slope_inv(
                proportion=0.2,
                slope_range=(0.0, 0.3),
                platform_width=2.0,
                border_width=0.2,
            ),
            "random_rough": random_rough(
                proportion=0.3,
                noise_range=(0.01, 0.06),
                noise_step=0.01,
                border_width=0.2,
            ),
            "wave_terrain": wave_terrain(
                proportion=0.3,
                amplitude_range=(0.0, 0.12),
                num_waves=4,
                border_width=0.2,
            ),
        }
    )


@registry.envcfg("C3JoystickRough")
@dataclass
class C3JoystickRoughCfg(C3JoystickCfg):
    scene: SceneCfg = field(
        default_factory=lambda: SceneCfg(
            model_file=str(ASSETS_ROOT_PATH / "robots" / "c3" / "c3.xml"),
            fragment_files=[
                str(ASSETS_ROOT_PATH / "robots" / "c3" / "locomotion_task.xml"),
            ],
            terrain=TerrainSceneCfg(
                generator=C3RoughTerrainCfg(),
                hfield_name="terrain_hfield",
                geom_name="floor",
            ),
        )
    )
    commands: C3RoughCommands = field(default_factory=C3RoughCommands)
    terrain_scan: HeightScanConfig = field(default_factory=HeightScanConfig)
    termination_config: C3RoughTerminationConfig = field(default_factory=C3RoughTerminationConfig)
    reward_config: C3RoughRewardConfig | None = None


@registry.env("C3JoystickRough", sim_backend="mujoco")
class C3JoystickRoughEnv(C3JoystickEnv):
    _cfg: C3JoystickRoughCfg
    _reward_cfg: C3RoughRewardConfig

    def __init__(self, cfg: C3JoystickRoughCfg, num_envs: int = 1, backend_type: str = "mujoco"):
        super().__init__(cfg, num_envs=num_envs, backend_type=backend_type)
        self._height_scan_dim = len(cfg.terrain_scan.measured_points_x) * len(
            cfg.terrain_scan.measured_points_y
        )
        init_height_scan_sensor(self, cfg.terrain_scan, cfg.asset.base_name)

    @property
    def obs_groups_spec(self) -> dict[str, int]:
        return {"obs": 45, "critic": 48 + self._height_scan_dim}

    def _init_reward_functions(self) -> None:
        super()._init_reward_functions()
        self._reward_fns.update(
            {
                "feet_air_time": self._reward_feet_air_time,
                "feet_contact": self._reward_contact_pattern,
                "feet_stumble": self._reward_feet_stumble,
                "feet_gait": self._reward_feet_gait,
            }
        )

    def _compute_obs(
        self,
        info: dict[str, Any],
        linvel: np.ndarray,
        gyro: np.ndarray,
        gravity: np.ndarray,
        dof_pos: np.ndarray,
        dof_vel: np.ndarray,
        feet_phase: np.ndarray,
    ) -> dict[str, np.ndarray]:
        del feet_phase
        noise_cfg = self._cfg.noise_config
        diff = dof_pos - self.default_angles
        policy_gyro = self._obs_noise(gyro, noise_cfg.scale_gyro) * 0.25
        policy_gravity = self._obs_noise(-gravity, noise_cfg.scale_gravity)
        policy_diff = self._obs_noise(diff, noise_cfg.scale_joint_angle)
        policy_dof_vel = self._obs_noise(dof_vel, noise_cfg.scale_joint_vel) * 0.05
        last_actions = info.get("current_actions", np.zeros_like(diff))
        commands = info["commands"]
        obs = np.concatenate(
            [policy_gyro, policy_gravity, commands, policy_diff, policy_dof_vel, last_actions],
            axis=1,
            dtype=get_global_dtype(),
        )
        critic_base = np.concatenate(
            [linvel, gyro, -gravity, commands, diff, dof_vel, last_actions],
            axis=1,
            dtype=get_global_dtype(),
        )
        critic = np.concatenate(
            [critic_base, height_scan_obs(self, self._cfg.terrain_scan, critic_base.shape[0])],
            axis=1,
            dtype=get_global_dtype(),
        )
        return {"obs": obs, "critic": critic}

    def _compute_reward(
        self,
        info: dict[str, Any],
        linvel: np.ndarray,
        gyro: np.ndarray,
        gravity: np.ndarray,
        dof_pos: np.ndarray,
        dof_vel: np.ndarray,
    ) -> np.ndarray:
        cfg = self._reward_cfg
        ctx = RewardContext(
            info=info,
            linvel=linvel,
            gyro=gyro,
            dof_pos=dof_pos,
            num_envs=self._num_envs,
            default_angles=self.default_angles,
            tracking_sigma=cfg.tracking_sigma,
            base_height_target=cfg.base_height_target,
            base_height=base_height_from_scan(self, self._num_envs),
            gravity=gravity,
            dof_vel=dof_vel,
            joint_range=self._joint_range,
        )
        return rewards.run_reward_dispatch(
            scales=cfg.scales,
            fns=self._reward_fns,
            ctx=ctx,
            info=info,
            enable_log=self._enable_reward_log,
            ctrl_dt=self._cfg.ctrl_dt,
            only_positive=cfg.only_positive_rewards,
        )

    def _compute_truncated(self, state: NpEnvState) -> np.ndarray:
        truncated = super()._compute_truncated(state)
        if self._cfg.termination_config.terrain_out_of_bounds:
            terrain_scene = self._cfg.scene.terrain
            terrain_cfg = terrain_scene.generator if terrain_scene is not None else None
            np.logical_or(
                truncated,
                terrain_out_of_bounds(
                    self,
                    terrain_cfg,
                    float(self._cfg.termination_config.terrain_distance_buffer),
                ),
                out=truncated,
            )
        return truncated

    def _reward_feet_air_time(self, ctx: RewardContext) -> np.ndarray:
        reward = np.sum(
            (self._last_air_time - self._reward_cfg.feet_air_time_threshold)
            * self._first_foot_contact,
            axis=1,
        )
        moving = np.linalg.norm(ctx.info["commands"], axis=1) > 0.1
        return np.asarray(
            reward * moving * self._upright_scale(ctx.gravity), dtype=get_global_dtype()
        )

    def _reward_feet_stumble(self, ctx: RewardContext) -> np.ndarray:
        forces_z = np.abs(self.feet_force[:, :, 2])
        forces_xy = np.linalg.norm(self.feet_force[:, :, :2], axis=2)
        reward = np.any(forces_xy > 4.0 * forces_z, axis=1).astype(get_global_dtype())
        return np.asarray(reward * self._upright_scale(ctx.gravity), dtype=get_global_dtype())

    def _reward_feet_gait(self, ctx: RewardContext) -> np.ndarray:
        cfg = self._reward_cfg
        command_norm = np.linalg.norm(ctx.info["commands"], axis=1)
        body_vel = np.linalg.norm(ctx.linvel[:, :2], axis=1)
        enabled = (command_norm > cfg.feet_gait_command_threshold) | (
            body_vel > cfg.feet_gait_velocity_threshold
        )
        air = self._current_air_time
        contact = self._current_contact_time
        sync_fr_rl = _gait_sync_reward(air, contact, 0, 3, cfg.feet_gait_std, cfg.feet_gait_max_err)
        sync_fl_rr = _gait_sync_reward(air, contact, 1, 2, cfg.feet_gait_std, cfg.feet_gait_max_err)
        async_fr_fl = _gait_async_reward(air, contact, 0, 1, cfg.feet_gait_std, cfg.feet_gait_max_err)
        async_rr_rl = _gait_async_reward(air, contact, 2, 3, cfg.feet_gait_std, cfg.feet_gait_max_err)
        reward = sync_fr_rl * sync_fl_rr * async_fr_fl * async_rr_rl
        return np.asarray(
            reward * enabled * self._upright_scale(ctx.gravity), dtype=get_global_dtype()
        )


def _gait_sync_reward(
    air: np.ndarray,
    contact: np.ndarray,
    foot_0: int,
    foot_1: int,
    std: float,
    max_err: float,
) -> np.ndarray:
    se_air = np.clip(np.square(air[:, foot_0] - air[:, foot_1]), 0.0, max_err**2)
    se_contact = np.clip(np.square(contact[:, foot_0] - contact[:, foot_1]), 0.0, max_err**2)
    return np.exp(-(se_air + se_contact) / std)


def _gait_async_reward(
    air: np.ndarray,
    contact: np.ndarray,
    foot_0: int,
    foot_1: int,
    std: float,
    max_err: float,
) -> np.ndarray:
    se_act_0 = np.clip(np.square(air[:, foot_0] - contact[:, foot_1]), 0.0, max_err**2)
    se_act_1 = np.clip(np.square(contact[:, foot_0] - air[:, foot_1]), 0.0, max_err**2)
    return np.exp(-(se_act_0 + se_act_1) / std)


__all__ = [
    "C3JoystickRoughCfg",
    "C3JoystickRoughEnv",
    "C3RoughCommands",
    "C3RoughRewardConfig",
    "C3RoughTerrainCfg",
    "C3RoughTerminationConfig",
]
