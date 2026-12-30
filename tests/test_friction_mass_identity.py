"""Regression: unit-scale physics wrapper must not alter rollouts."""

import numpy as np
import gymnasium as gym

from hl_audit.checkpoints import ALL11_ENVS
from hl_audit.perturbations import FrictionMassWrapper


def _rollout_rewards(env: gym.Env, seed: int, *, n_steps: int = 10) -> tuple[np.ndarray, list[float]]:
    obs, _ = env.reset(seed=seed)
    obs0 = np.asarray(obs, dtype=np.float64).copy()
    rewards: list[float] = []
    rng = np.random.default_rng(seed)
    for _ in range(n_steps):
        action = rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float64)
        _, reward, term, trunc, _ = env.step(action)
        rewards.append(float(reward))
        if term or trunc:
            obs, _ = env.reset()
    return obs0, rewards


def test_unit_physics_wrapper_matches_bare_env_bitwise():
    seed = 12345
    for env_id in ALL11_ENVS:
        bare = gym.make(env_id)
        wrapped = FrictionMassWrapper(gym.make(env_id), friction_scale=1.0, mass_scale=1.0)
        try:
            obs_bare, rew_bare = _rollout_rewards(bare, seed)
            obs_wrap, rew_wrap = _rollout_rewards(wrapped, seed)
            assert np.array_equal(obs_bare, obs_wrap)
            assert len(rew_bare) == len(rew_wrap) == 10
            diffs = [abs(a - b) for a, b in zip(rew_bare, rew_wrap, strict=True)]
            assert max(diffs) == 0.0, f"{env_id} reward diff {max(diffs)}"
        finally:
            bare.close()
            wrapped.close()