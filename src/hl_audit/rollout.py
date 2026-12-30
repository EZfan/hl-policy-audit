"""Single-environment Gymnasium rollouts for scalar-reward MuJoCo v5 tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import gymnasium as gym
import numpy as np


class PolicyFn(Protocol):
    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray: ...


@dataclass
class EpisodeResult:
    seed: int
    return_: float
    length: int
    terminated: bool
    truncated: bool


def make_env(env_id: str) -> gym.Env:
    return gym.make(env_id)


def run_episode(
    env: gym.Env,
    policy: PolicyFn,
    *,
    seed: int,
    max_steps: int,
) -> EpisodeResult:
    obs, _ = env.reset(seed=seed)
    if hasattr(policy, "on_reset"):
        policy.on_reset()
    obs = np.asarray(obs, dtype=np.float64)
    total = 0.0
    step_idx = 0
    terminated = truncated = False
    while step_idx < max_steps:
        action = policy(obs, step_idx)
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        obs, reward, terminated, truncated, _ = env.step(action)
        obs = np.asarray(obs, dtype=np.float64)
        total += float(reward)
        step_idx += 1
        if terminated or truncated:
            break
    return EpisodeResult(
        seed=seed,
        return_=total,
        length=step_idx,
        terminated=bool(terminated),
        truncated=bool(truncated),
    )


def run_episodes(
    env_id: str,
    policy: PolicyFn,
    *,
    seeds: list[int],
    max_steps: int,
    env_factory: Callable[[], gym.Env] | None = None,
) -> list[EpisodeResult]:
    factory = env_factory or (lambda: make_env(env_id))
    out: list[EpisodeResult] = []
    for seed in seeds:
        env = factory()
        try:
            out.append(run_episode(env, policy, seed=seed, max_steps=max_steps))
        finally:
            env.close()
    return out