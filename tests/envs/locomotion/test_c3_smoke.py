from __future__ import annotations

import numpy as np


def test_c3_rough_env_reset_and_step_smoke():
    from unilab.envs.locomotion.c3.rough import (
        C3JoystickRoughCfg,
        C3JoystickRoughEnv,
        C3RoughRewardConfig,
    )

    cfg = C3JoystickRoughCfg(
        reward_config=C3RoughRewardConfig(
            scales={},
            tracking_sigma=0.25,
            base_height_target=0.5,
        )
    )
    cfg.scene.terrain.generator.num_rows = 2
    cfg.scene.terrain.generator.num_cols = 2
    cfg.scene.terrain.generator.border_width = 0.0
    cfg.scene.terrain.generator.add_lights = False
    cfg.scene.terrain.generator.seed = 0

    env = C3JoystickRoughEnv(cfg, num_envs=2, backend_type="mujoco")
    try:
        state = env.init_state()
        assert isinstance(state.obs, dict)
        assert state.obs["obs"].shape == (2, 45)
        next_state = env.step(np.zeros((2, 12), dtype=np.float32))
        assert isinstance(next_state.obs, dict)
        assert next_state.obs["obs"].shape == (2, 45)
        assert next_state.obs["critic"].shape[0] == 2
        assert np.all(np.isfinite(next_state.reward))
    finally:
        env.close()
