from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from unilab.base.np_env import NpEnvState
from unilab.envs.locomotion.common.rewards import RewardContext


def test_c3_flat_orientation_reward_applies_upright_gate() -> None:
    from unilab.envs.locomotion.c3.joystick import C3JoystickEnv

    env = C3JoystickEnv.__new__(C3JoystickEnv)
    env._num_envs = 3

    ctx = RewardContext(
        info={},
        linvel=np.zeros((3, 3), dtype=np.float32),
        gyro=np.zeros((3, 3), dtype=np.float32),
        dof_pos=np.zeros((3, 12), dtype=np.float32),
        num_envs=3,
        gravity=np.asarray(
            [
                [0.1, 0.2, 1.0],
                [0.3, 0.4, 0.35],
                [0.5, 0.0, -0.2],
            ],
            dtype=np.float32,
        ),
    )

    reward = env._reward_flat_orientation_l2(ctx)

    np.testing.assert_allclose(
        reward,
        np.asarray(
            [
                (0.1**2 + 0.2**2) * 1.0,
                (0.3**2 + 0.4**2) * 0.5,
                0.0,
            ],
            dtype=np.float32,
        ),
        rtol=1e-6,
    )


def test_c3_flat_apply_action_uses_per_joint_scales() -> None:
    from unilab.envs.locomotion.c3.joystick import C3JoystickEnv

    env = C3JoystickEnv.__new__(C3JoystickEnv)
    env._num_action = 12
    env._cfg = SimpleNamespace(
        control_config=SimpleNamespace(
            hip_action_scale=0.125,
            non_hip_action_scale=0.25,
            clip_actions=100.0,
            simulate_action_latency=False,
        )
    )
    env._action_scale = np.asarray(
        [0.125, 0.25, 0.25, 0.125, 0.25, 0.25, 0.125, 0.25, 0.25, 0.125, 0.25, 0.25],
        dtype=np.float32,
    )
    env._default_angles_actuator = np.zeros((12,), dtype=np.float32)

    state = NpEnvState(
        obs={"obs": np.zeros((1, 1), dtype=np.float32)},
        reward=np.zeros((1,), dtype=np.float32),
        terminated=np.zeros((1,), dtype=bool),
        truncated=np.zeros((1,), dtype=bool),
        info={},
    )
    actions = np.ones((1, 12), dtype=np.float32)

    ctrl = env.apply_action(actions, state)

    np.testing.assert_allclose(ctrl[0, [0, 3, 6, 9]], 0.125)
    np.testing.assert_allclose(ctrl[0, [1, 2, 4, 5, 7, 8, 10, 11]], 0.25)
