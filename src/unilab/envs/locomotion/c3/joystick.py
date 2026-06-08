from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from unilab.assets import ASSETS_ROOT_PATH
from unilab.base import registry
from unilab.base.backend import create_backend
from unilab.base.np_env import NpEnvState
from unilab.base.scene import SceneCfg
from unilab.dtype_config import get_global_dtype
from unilab.envs.common.rotation import np_quat_apply_inverse
from unilab.envs.locomotion.common import rewards
from unilab.envs.locomotion.common.commands import (
    Commands,
    apply_heading_yaw_feedback,
    sample_heading_commands,
    zero_small_xy_commands,
)
from unilab.envs.locomotion.common.domain_rand import DomainRandConfig
from unilab.envs.locomotion.common.dr_provider import LocomotionDRProvider
from unilab.envs.locomotion.common.rewards import RewardContext
from unilab.envs.locomotion.common.terrain_spawn import (
    TerrainCurriculumCfg,
    TerrainSpawnManager,
)

from .base import C3BaseCfg, C3BaseEnv, C3_HIP_INDICES, ControlConfig, build_action_scale_vector


@dataclass
class InitState:
    pos = [0.0, 0.0, 0.7]


@dataclass
class C3DomainRandConfig(DomainRandConfig):
    randomize_kp: bool = True
    kp_multiplier_range: list[float] = field(default_factory=lambda: [0.8, 1.2])

    randomize_kd: bool = True
    kd_multiplier_range: list[float] = field(default_factory=lambda: [0.8, 1.2])

    push_body_name: str | None = "base_link"


@dataclass
class C3RewardConfig:
    scales: dict[str, float]
    tracking_sigma: float
    base_height_target: float
    phase_frequency: float = 1.7
    stand_still_command_threshold: float = 0.1
    joint_pos_penalty_stand_still_scale: float = 1.0
    joint_pos_penalty_velocity_threshold: float = 0.5
    joint_pos_penalty_command_threshold: float = 0.1
    contact_threshold: float = 1.0
    contact_forces_threshold: float = 100.0
    feet_height_base: float = 0.51
    feet_height_target: float = 0.08
    feet_radius: float = 0.0415
    feet_height_still_moment: float = 0.01
    feet_velocity_still_moment: float = 0.01
    feet_distance_stance_width: float = 0.5
    feet_distance_stance_length: float = 0.7
    only_positive_rewards: bool = False


@dataclass
class C3Commands(Commands):
    vel_limit: list[list[float]] = field(
        default_factory=lambda: [[-1.5, -1.0, -1.5], [1.5, 1.0, 1.5]]
    )
    resampling_time: float = 10.0
    heading_command: bool = True
    heading_range: list[float] = field(default_factory=lambda: [-np.pi, np.pi])
    rel_standing_envs: float = 0.15
    rel_heading_envs: float = 0.75


@dataclass
class C3JoystickSensor:
    local_linvel = "local_linvel"
    gyro = "gyro"
    upvector = "upvector"
    feet_force = ["FR_foot_contact", "FL_foot_contact", "RR_foot_contact", "RL_foot_contact"]
    feet_pos = ["FR_pos", "FL_pos", "RR_pos", "RL_pos"]
    feet_vel = ["FR_vel", "FL_vel", "RR_vel", "RL_vel"]
    undesired_contact = [
        "base1_contact",
        "FR_hip_contact",
        "FL_hip_contact",
        "RR_hip_contact",
        "RL_hip_contact",
        "FR_thigh_contact",
        "FL_thigh_contact",
        "RR_thigh_contact",
        "RL_thigh_contact",
        "FR_calf_contact1",
        "FL_calf_contact1",
        "RR_calf_contact1",
        "RL_calf_contact1",
        "FR_calf_contact2",
        "FL_calf_contact2",
        "RR_calf_contact2",
        "RL_calf_contact2",
    ]


@registry.envcfg("C3JoystickFlat")
@dataclass
class C3JoystickCfg(C3BaseCfg):
    scene: SceneCfg = field(
        default_factory=lambda: SceneCfg(
            model_file=str(ASSETS_ROOT_PATH / "robots" / "c3" / "scene_flat.xml")
        )
    )
    max_episode_seconds: float = 30.0
    init_state: InitState = field(default_factory=InitState)
    commands: C3Commands = field(default_factory=C3Commands)
    reward_config: C3RewardConfig | None = None
    sensor: C3JoystickSensor = field(default_factory=C3JoystickSensor)
    domain_rand: C3DomainRandConfig = field(default_factory=C3DomainRandConfig)
    terrain_curriculum: TerrainCurriculumCfg = field(default_factory=TerrainCurriculumCfg)
    history_length: int = 6


class C3JoystickDomainRandomizationProvider(LocomotionDRProvider):
    def _sample_commands(self, env: Any, num_reset: int) -> np.ndarray:
        low = np.asarray(env.cfg.commands.vel_limit[0], dtype=get_global_dtype())
        high = np.asarray(env.cfg.commands.vel_limit[1], dtype=get_global_dtype())
        commands = np.asarray(
            np.random.uniform(low=low, high=high, size=(num_reset, 3)), dtype=get_global_dtype()
        )
        zero_small_xy_commands(commands, threshold=0.08)
        standing_prob = float(getattr(env.cfg.commands, "rel_standing_envs", 0.0))
        if standing_prob > 0.0:
            standing = np.random.uniform(size=(num_reset,)) < min(standing_prob, 1.0)
            commands[standing] = 0.0
        if env.cfg.commands.heading_command:
            commands[:, 2] = 0.0
        return commands

    def _build_extra_info_updates(self, env: Any, num_reset: int) -> dict[str, np.ndarray]:
        updates: dict[str, np.ndarray] = {}
        if env.cfg.commands.heading_command:
            updates["heading_commands"] = sample_heading_commands(env, num_reset)
        return updates

    def _compute_reset_obs(
        self,
        env: Any,
        env_ids: np.ndarray,
        info_updates: dict[str, Any],
        linvel: np.ndarray,
        gyro: np.ndarray,
        gravity: np.ndarray,
        dof_pos: np.ndarray,
        dof_vel: np.ndarray,
    ) -> dict[str, np.ndarray]:
        feet_phase = env.feet_phase[env_ids]
        return cast(
            dict[str, np.ndarray],
            env._compute_obs(
                info_updates, linvel, gyro, gravity, dof_pos, dof_vel, feet_phase
            ),
        )


@registry.env("C3JoystickFlat", sim_backend="mujoco")
class C3JoystickEnv(C3BaseEnv):
    _cfg: C3JoystickCfg
    _reward_cfg: C3RewardConfig

    def __init__(self, cfg: C3JoystickCfg, num_envs: int = 1, backend_type: str = "mujoco"):
        if cfg.reward_config is None:
            raise ValueError("reward_config must be provided via Hydra configuration")

        self._scene_terrain_origins: np.ndarray | None = None
        scene_cfg = cfg.scene
        terrain_generator = scene_cfg.terrain.generator if scene_cfg.terrain is not None else None
        backend = create_backend(
            backend_type,
            cfg.scene,
            num_envs,
            cfg.sim_dt,
            base_name=cfg.asset.base_name,
            push_body_name=cfg.domain_rand.push_body_name,
            position_actuator_gains={"kp": cfg.control_config.Kp, "kd": cfg.control_config.Kd},
            motrix_max_iterations=cfg.motrix_max_iterations,
            post_step_forward_sensor=cfg.post_step_forward_sensor,
        )
        self._terrain_surface_sampler = getattr(backend, "terrain_surface_sampler", None)
        self._terrain_surface_sample_height = self._resolve_terrain_surface_sample_height()
        terrain_origins = getattr(backend, "terrain_origins", None)
        if terrain_origins is not None:
            self._scene_terrain_origins = terrain_origins
        super().__init__(cfg, backend, num_envs)
        self._reward_cfg = cfg.reward_config
        self._enable_reward_log = True
        self._init_reward_functions()
        self._init_domain_randomization(C3JoystickDomainRandomizationProvider())
        if self._scene_terrain_origins is not None and terrain_generator is not None:
            self._spawn = TerrainSpawnManager(
                num_envs,
                self._scene_terrain_origins,
                cell_size=float(terrain_generator.size[0]),
                cfg=cfg.terrain_curriculum,
                terrain_surface_sampler=self._terrain_surface_sampler,
            )

        self.phase = np.zeros((num_envs,), dtype=np.float32)
        self.feet_phase = np.zeros((num_envs, len(cfg.sensor.feet_force)), dtype=np.float32)
        self.gait_frequency = float(cfg.reward_config.phase_frequency)
        self.feet_force = np.zeros((num_envs, len(cfg.sensor.feet_force), 3), dtype=np.float32)
        self.feet_pos = np.zeros((num_envs, len(cfg.sensor.feet_pos), 3), dtype=np.float32)
        self.feet_vel = np.zeros((num_envs, len(cfg.sensor.feet_vel), 3), dtype=np.float32)
        self._action_scale = build_action_scale_vector(cfg.control_config, self._num_action)
        self._default_angles_actuator = np.asarray(self.default_angles, dtype=get_global_dtype())
        joint_range = self._backend.get_joint_range()
        self._joint_range = (
            np.asarray(joint_range, dtype=get_global_dtype()) if joint_range is not None else None
        )
        self._last_dof_vel_for_acc = np.zeros(
            (num_envs, self._num_action), dtype=get_global_dtype()
        )
        self._last_foot_contact = np.zeros((num_envs, len(cfg.sensor.feet_force)), dtype=bool)
        self._current_air_time = np.zeros((num_envs, len(cfg.sensor.feet_force)), dtype=np.float32)
        self._current_contact_time = np.zeros(
            (num_envs, len(cfg.sensor.feet_force)), dtype=np.float32
        )
        self._last_air_time = np.zeros((num_envs, len(cfg.sensor.feet_force)), dtype=np.float32)
        self._last_contact_time = np.zeros((num_envs, len(cfg.sensor.feet_force)), dtype=np.float32)
        self._first_foot_contact = np.zeros((num_envs, len(cfg.sensor.feet_force)), dtype=bool)

    def _resolve_terrain_surface_sample_height(
        self,
    ) -> Callable[[np.ndarray], np.ndarray] | None:
        sampler = self._terrain_surface_sampler
        if sampler is None:
            return None
        sample_height = getattr(sampler, "sample_height", None)
        if not callable(sample_height):
            raise TypeError("terrain_surface_sampler must expose sample_height(xy)")
        return cast(Callable[[np.ndarray], np.ndarray], sample_height)

    @property
    def obs_groups_spec(self) -> dict[str, int]:
        return {"obs": 49, "critic": 52}

    def reset(self, env_indices: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
        env_ids = np.asarray(env_indices, dtype=np.int32)
        obs, info = super().reset(env_ids)
        dof_vel = self.get_dof_vel()
        if dof_vel.shape[0] == self._num_envs:
            self._last_dof_vel_for_acc[env_ids] = dof_vel[env_ids]
        self._reset_contact_timers(env_ids)
        return obs, info

    def apply_action(self, actions: np.ndarray, state: NpEnvState) -> np.ndarray:
        clipped_actions = np.asarray(
            np.clip(
                actions,
                -float(self._cfg.control_config.clip_actions),
                float(self._cfg.control_config.clip_actions),
            ),
            dtype=get_global_dtype(),
        )
        state.info["last_actions"] = state.info.get(
            "current_actions", np.zeros_like(clipped_actions)
        )
        state.info["current_actions"] = clipped_actions
        exec_actions = (
            state.info["last_actions"]
            if self._cfg.control_config.simulate_action_latency
            else clipped_actions
        )
        return np.asarray(
            exec_actions * self._action_scale + self._default_angles_actuator,
            dtype=get_global_dtype(),
        )

    def update_state(self, state: NpEnvState) -> NpEnvState:
        self._update_commands(state.info)
        self.phase = np.fmod(self.phase + self._cfg.ctrl_dt * self.gait_frequency, 1.0)
        self.feet_phase[:, 0] = self.phase
        self.feet_phase[:, 3] = self.phase
        self.feet_phase[:, 1] = (self.phase + 0.5) % 1
        self.feet_phase[:, 2] = (self.phase + 0.5) % 1

        linvel = self.get_local_linvel()
        gyro = self.get_gyro()
        gravity = self._backend.get_sensor_data("upvector")
        dof_pos = self.get_dof_pos()
        dof_vel = self.get_dof_vel()
        self._refresh_feet_cache()
        self._update_contact_timers(self._foot_contact_mask())
        state.info["qacc"] = self._estimate_dof_acc(dof_vel)
        state.info["torques"] = self._estimate_pd_torques(state.info, dof_pos, dof_vel)
        terminated = self._compute_terminated(gravity)
        reward = self._compute_reward(state.info, linvel, gyro, gravity, dof_pos, dof_vel)
        obs = self._compute_obs(
            state.info, linvel, gyro, gravity, dof_pos, dof_vel, self.feet_phase
        )
        state = state.replace(obs=obs, reward=reward, terminated=terminated)
        done = state.terminated | state.truncated
        if np.any(done):
            done_indices = np.where(done)[0]
            stats = self._spawn.update_on_done(
                done_indices, self._backend.get_base_pos()[done_indices]
            )
            if stats:
                if "log" not in state.info:
                    state.info["log"] = {}
                for k, v in stats.items():
                    state.info["log"][f"terrain_curriculum/{k}"] = float(v)
        return state

    def _refresh_feet_cache(self) -> None:
        self.feet_force[:, :, :] = 0.0
        for i, name in enumerate(self._cfg.sensor.feet_force):
            self.feet_force[:, i, :] = self._backend.get_sensor_data(name)
        for i, name in enumerate(self._cfg.sensor.feet_pos):
            self.feet_pos[:, i, :] = self._backend.get_sensor_data(name)
        for i, name in enumerate(self._cfg.sensor.feet_vel):
            self.feet_vel[:, i, :] = self._backend.get_sensor_data(name)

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
        noise_cfg = self._cfg.noise_config
        diff = dof_pos - self.default_angles
        noisy_gyro = self._obs_noise(gyro, noise_cfg.scale_gyro)
        noisy_gravity = self._obs_noise(-gravity, noise_cfg.scale_gravity)
        noisy_diff = self._obs_noise(diff, noise_cfg.scale_joint_angle)
        noisy_dof_vel = self._obs_noise(dof_vel, noise_cfg.scale_joint_vel)
        commands = info["commands"]
        last_actions = info.get("current_actions", np.zeros_like(diff))
        obs = np.concatenate(
            [
                noisy_gyro,
                noisy_gravity,
                noisy_diff,
                noisy_dof_vel,
                last_actions,
                commands,
                feet_phase,
            ],
            axis=1,
            dtype=get_global_dtype(),
        )
        critic = np.concatenate(
            [gyro, -gravity, diff, dof_vel, last_actions, commands, feet_phase, linvel],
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
            base_height=self._reward_base_height_values(),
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

    def _compute_terminated(self, gravity: np.ndarray) -> np.ndarray:
        return np.asarray(gravity[:, 2] <= 0.5, dtype=bool)

    def _init_reward_functions(self) -> None:
        def _joint_pos_penalty(ctx: RewardContext) -> np.ndarray:
            cfg = self._reward_cfg
            return rewards.joint_pos_penalty(
                ctx,
                stand_still_scale=cfg.joint_pos_penalty_stand_still_scale,
                velocity_threshold=cfg.joint_pos_penalty_velocity_threshold,
                command_threshold=cfg.joint_pos_penalty_command_threshold,
            )

        def _stand_still(ctx: RewardContext) -> np.ndarray:
            return rewards.stand_still(
                ctx, command_threshold=self._reward_cfg.stand_still_command_threshold
            )

        self._reward_fns: dict[str, Any] = {
            "tracking_lin_vel": rewards.tracking_lin_vel,
            "tracking_ang_vel": rewards.tracking_ang_vel,
            "lin_vel_z": rewards.lin_vel_z,
            "ang_vel_xy": rewards.ang_vel_xy,
            "flat_orientation_l2": self._reward_flat_orientation_l2,
            "base_height": rewards.base_height,
            "action_rate": rewards.action_rate,
            "action_rate_l2": rewards.action_rate,
            "joint_acc_l2": rewards.dof_acc_l2,
            "dof_acc_l2": rewards.dof_acc_l2,
            "joint_torques_l2": rewards.dof_torques_l2,
            "dof_torques_l2": rewards.dof_torques_l2,
            "joint_power": rewards.joint_power,
            "joint_pos_limits": rewards.joint_pos_limits,
            "stand_still": _stand_still,
            "joint_pos_penalty": _joint_pos_penalty,
            "undesired_contacts": self._reward_undesired_contacts,
            "contact_forces": self._reward_contact_forces,
            "feet_slide": self._reward_feet_slide,
            "feet_height_reward": self._reward_feet_height_reward,
            "feet_vel_penal": self._reward_feet_vel_penal,
            "feet_distance_xy_exp": self._reward_feet_distance_xy_exp,
            "joint_mirror": self._reward_joint_mirror,
            "feet_contact": self._reward_contact_pattern,
            "upward": rewards.upward,
        }

    def _reward_base_height_values(self) -> np.ndarray:
        base_pos = np.asarray(self._backend.get_base_pos(), dtype=get_global_dtype())
        sample_height = self._terrain_surface_sample_height
        if sample_height is None:
            return np.asarray(base_pos[:, 2], dtype=get_global_dtype())
        surface = np.asarray(sample_height(base_pos[:, :2]), dtype=get_global_dtype())
        return np.asarray(base_pos[:, 2] - surface, dtype=get_global_dtype())

    def _update_commands(self, info: dict[str, Any]) -> None:
        commands_arr = np.asarray(info["commands"], dtype=get_global_dtype())
        resampling_time = float(self._cfg.commands.resampling_time)
        if resampling_time > 0.0:
            interval_steps = max(int(round(resampling_time / self._cfg.ctrl_dt)), 1)
            steps = np.asarray(info.get("steps", np.zeros((self._num_envs,), dtype=np.uint32)))
            resample_mask = (steps > 0) & ((steps % interval_steps) == 0)
            if np.any(resample_mask):
                num_resample = int(np.count_nonzero(resample_mask))
                low = np.asarray(self._cfg.commands.vel_limit[0], dtype=get_global_dtype())
                high = np.asarray(self._cfg.commands.vel_limit[1], dtype=get_global_dtype())
                sampled = np.random.uniform(low=low, high=high, size=(num_resample, 3)).astype(
                    get_global_dtype()
                )
                zero_small_xy_commands(sampled, threshold=0.08)
                commands_arr[resample_mask] = sampled
                standing_prob = float(getattr(self._cfg.commands, "rel_standing_envs", 0.0))
                if standing_prob > 0.0:
                    standing = np.random.uniform(size=(num_resample,)) < min(standing_prob, 1.0)
                    sampled[standing] = 0.0
                    commands_arr[resample_mask] = sampled
                if self._cfg.commands.heading_command:
                    commands_arr[resample_mask, 2] = 0.0
                    heading_commands = self._ensure_heading_commands(info, commands_arr.shape[0])
                    heading_commands[resample_mask] = sample_heading_commands(self, num_resample)
                    info["heading_commands"] = heading_commands

        if self._cfg.commands.heading_command:
            heading_commands = self._ensure_heading_commands(info, commands_arr.shape[0])
            base_quat = np.asarray(self._backend.get_base_quat(), dtype=get_global_dtype())
            if base_quat.shape[0] == commands_arr.shape[0]:
                apply_heading_yaw_feedback(
                    commands_arr,
                    base_quat,
                    heading_commands,
                    stiffness=float(self._cfg.commands.heading_control_stiffness),
                )
        info["commands"] = commands_arr

    def _ensure_heading_commands(self, info: dict[str, Any], num_obs: int) -> np.ndarray:
        heading_commands = info.get("heading_commands")
        if heading_commands is None or np.asarray(heading_commands).shape != (num_obs,):
            heading_commands = sample_heading_commands(self, num_obs)
        heading_commands = np.asarray(heading_commands, dtype=get_global_dtype())
        info["heading_commands"] = heading_commands
        return heading_commands

    def _estimate_dof_acc(self, dof_vel: np.ndarray) -> np.ndarray:
        qacc = np.asarray((dof_vel - self._last_dof_vel_for_acc) / self._cfg.ctrl_dt)
        self._last_dof_vel_for_acc[:] = dof_vel
        return np.asarray(qacc, dtype=get_global_dtype())

    def _estimate_pd_torques(
        self, info: dict[str, Any], dof_pos: np.ndarray, dof_vel: np.ndarray
    ) -> np.ndarray:
        actions = np.asarray(
            info.get("current_actions", np.zeros((dof_pos.shape[0], self._num_action))),
            dtype=get_global_dtype(),
        )
        if self._cfg.control_config.simulate_action_latency:
            actions = np.asarray(info.get("last_actions", actions), dtype=get_global_dtype())
        targets_dof = actions * self._action_scale + self._default_angles_actuator
        torques = (
            float(self._cfg.control_config.Kp) * (targets_dof - dof_pos)
            - float(self._cfg.control_config.Kd) * dof_vel
        )
        return np.asarray(torques, dtype=get_global_dtype())

    def _foot_contact_mask(self) -> np.ndarray:
        contact_force = np.linalg.norm(self.feet_force, axis=2)
        return np.asarray(contact_force > self._reward_cfg.contact_threshold, dtype=bool)

    def _reset_contact_timers(self, env_ids: np.ndarray) -> None:
        self._current_air_time[env_ids] = 0.0
        self._current_contact_time[env_ids] = 0.0
        self._last_air_time[env_ids] = 0.0
        self._last_contact_time[env_ids] = 0.0
        self._first_foot_contact[env_ids] = False
        self._last_foot_contact[env_ids] = self._foot_contact_mask()[env_ids]

    def _update_contact_timers(self, contact: np.ndarray) -> None:
        first_contact = contact & ~self._last_foot_contact
        first_air = ~contact & self._last_foot_contact
        self._first_foot_contact[:] = first_contact
        self._last_air_time[first_contact] = self._current_air_time[first_contact]
        self._last_contact_time[first_air] = self._current_contact_time[first_air]
        self._current_air_time[contact] = 0.0
        self._current_air_time[~contact] += self._cfg.ctrl_dt
        self._current_contact_time[~contact] = 0.0
        self._current_contact_time[contact] += self._cfg.ctrl_dt
        self._last_foot_contact[:] = contact

    def _upright_scale(self, gravity: np.ndarray | None) -> np.ndarray:
        return rewards.upright_scale(gravity, self._num_envs)

    def _phase_signal(self) -> np.ndarray:
        return np.asarray(np.sin(2.0 * np.pi * self.phase), dtype=get_global_dtype())

    def _reward_flat_orientation_l2(self, ctx: RewardContext) -> np.ndarray:
        gravity = ctx.gravity
        assert gravity is not None
        xy_sq = np.sum(np.square(gravity[:, :2]), axis=1)
        return np.asarray(xy_sq * self._upright_scale(gravity), dtype=get_global_dtype())

    def _reward_joint_mirror(self, ctx: RewardContext) -> np.ndarray:
        fr_rl = ctx.dof_pos[:, 1:3] - ctx.dof_pos[:, 10:12]
        fl_rr = ctx.dof_pos[:, 4:6] - ctx.dof_pos[:, 7:9]
        mirror = 0.5 * (np.sum(np.square(fr_rl), axis=1) + np.sum(np.square(fl_rr), axis=1))
        gravity = ctx.gravity
        return np.asarray(mirror * self._upright_scale(gravity), dtype=get_global_dtype())

    def _reward_undesired_contacts(self, ctx: RewardContext) -> np.ndarray:
        contacts = [
            _force_norm_columns(
                np.asarray(self._backend.get_sensor_data(name), dtype=get_global_dtype()),
                ctx.num_envs,
            )
            for name in self._cfg.sensor.undesired_contact
        ]
        if not contacts:
            return np.zeros((ctx.num_envs,), dtype=get_global_dtype())
        contact_force = np.concatenate(contacts, axis=1)
        contact_count = np.sum(contact_force > self._reward_cfg.contact_threshold, axis=1)
        return np.asarray(
            contact_count * self._upright_scale(ctx.gravity), dtype=get_global_dtype()
        )

    def _reward_contact_forces(self, ctx: RewardContext) -> np.ndarray:
        force_norm = np.linalg.norm(self.feet_force, axis=2)
        violation = np.clip(force_norm - self._reward_cfg.contact_forces_threshold, 0.0, None)
        return np.asarray(
            np.sum(violation, axis=1) * self._upright_scale(ctx.gravity), dtype=get_global_dtype()
        )

    def _relative_foot_vel_body(self) -> np.ndarray:
        base_quat = np.asarray(self._backend.get_base_quat(), dtype=get_global_dtype())
        base_linvel = np.asarray(
            self._backend.get_sensor_data("global_linvel"), dtype=get_global_dtype()
        )
        relative_vel = self.feet_vel - base_linvel[:, None, :]
        flat = relative_vel.reshape(self._num_envs * relative_vel.shape[1], 3)
        quat = np.repeat(base_quat, relative_vel.shape[1], axis=0)
        return np_quat_apply_inverse(quat, flat).reshape(relative_vel.shape)

    def _relative_foot_pos_body(self) -> np.ndarray:
        base_quat = np.asarray(self._backend.get_base_quat(), dtype=get_global_dtype())
        base_pos = np.asarray(self._backend.get_base_pos(), dtype=get_global_dtype())
        relative_pos = self.feet_pos - base_pos[:, None, :]
        flat = relative_pos.reshape(self._num_envs * relative_pos.shape[1], 3)
        quat = np.repeat(base_quat, relative_pos.shape[1], axis=0)
        return np_quat_apply_inverse(quat, flat).reshape(relative_pos.shape)

    def _reward_feet_slide(self, ctx: RewardContext) -> np.ndarray:
        foot_vel_body = self._relative_foot_vel_body()
        lateral_vel = np.linalg.norm(foot_vel_body[:, :, :2], axis=2)
        reward = np.sum(lateral_vel * self._foot_contact_mask(), axis=1)
        return np.asarray(reward * self._upright_scale(ctx.gravity), dtype=get_global_dtype())

    def _reward_feet_height_reward(self, ctx: RewardContext) -> np.ndarray:
        foot_pos_body = self._relative_foot_pos_body()
        foot_height = foot_pos_body[:, :, 2]
        phase = self._phase_signal()
        cfg = self._reward_cfg
        height_error = np.sum(
            np.abs(
                np.clip(phase - cfg.feet_height_still_moment, 0.0, None)[:, None]
                * cfg.feet_height_target
                + cfg.feet_radius
                - cfg.feet_height_base
                - foot_height[:, [0, 3]]
            ),
            axis=1,
        ) + np.sum(
            np.abs(
                np.clip(-phase - cfg.feet_height_still_moment, 0.0, None)[:, None]
                * cfg.feet_height_target
                - cfg.feet_height_base
                - foot_height[:, [1, 2]]
            ),
            axis=1,
        )
        moving = (np.linalg.norm(ctx.info["commands"], axis=1) >= 0.2) | (
            np.linalg.norm(ctx.linvel[:, :2], axis=1) >= 0.2
        )
        reward = (-height_error + 1.0) * moving
        return np.asarray(reward * self._upright_scale(ctx.gravity), dtype=get_global_dtype())

    def _reward_feet_vel_penal(self, ctx: RewardContext) -> np.ndarray:
        foot_vel = np.linalg.norm(self.feet_vel, axis=2)
        phase = self._phase_signal()
        still = self._reward_cfg.feet_velocity_still_moment
        reward = ((phase + still) >= 0.0) * np.sum(foot_vel[:, [1, 2]], axis=1) + (
            (phase - still) <= 0.0
        ) * np.sum(foot_vel[:, [0, 3]], axis=1)
        moving = (np.linalg.norm(ctx.info["commands"], axis=1) >= 0.2) | (
            np.linalg.norm(ctx.linvel[:, :2], axis=1) >= 0.2
        )
        reward = reward * moving + np.sum(foot_vel, axis=1) * (~moving)
        reward = reward * self._upright_scale(ctx.gravity) - 0.5
        return np.asarray(reward, dtype=get_global_dtype())

    def _reward_feet_distance_xy_exp(self, ctx: RewardContext) -> np.ndarray:
        foot_pos_body = self._relative_foot_pos_body()
        target = np.asarray(
            [
                [self._reward_cfg.feet_distance_stance_length / 2, -self._reward_cfg.feet_distance_stance_width / 2],
                [self._reward_cfg.feet_distance_stance_length / 2, self._reward_cfg.feet_distance_stance_width / 2],
                [-self._reward_cfg.feet_distance_stance_length / 2, -self._reward_cfg.feet_distance_stance_width / 2],
                [-self._reward_cfg.feet_distance_stance_length / 2, self._reward_cfg.feet_distance_stance_width / 2],
            ],
            dtype=get_global_dtype(),
        )
        error = np.sum(np.square(foot_pos_body[:, :, :2] - target[None, :, :]), axis=(1, 2))
        return np.asarray(np.exp(-error / 0.25) * self._upright_scale(ctx.gravity), dtype=get_global_dtype())

    def _reward_contact_pattern(self, ctx: RewardContext) -> np.ndarray:
        contact = self.feet_force[:, :, 2] > 0.1
        result = np.zeros((self._num_envs,), dtype=np.float32)
        for i in range(len(self._cfg.sensor.feet_force)):
            expected_contact = (self.feet_phase[:, i] < 0.6) | (self.gait_frequency < 1.0e-8)
            result += (contact[:, i] == expected_contact).astype(np.float32)
        return np.asarray(result / len(self._cfg.sensor.feet_force), dtype=get_global_dtype())


def _force_norm_columns(force: np.ndarray, num_envs: int) -> np.ndarray:
    force = np.asarray(force, dtype=get_global_dtype()).reshape(num_envs, -1)
    if force.shape[1] == 0:
        return force
    if force.shape[1] % 3 == 0:
        return np.linalg.norm(force.reshape(num_envs, -1, 3), axis=2)
    return np.abs(force)


__all__ = [
    "C3Commands",
    "C3DomainRandConfig",
    "C3JoystickCfg",
    "C3JoystickDomainRandomizationProvider",
    "C3JoystickEnv",
    "C3JoystickSensor",
    "C3RewardConfig",
]
