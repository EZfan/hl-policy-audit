"""Gymnasium wrappers for OOD perturbations on MuJoCo v5 physics and observations."""

from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np


class PhysicsSnapshot:
    """Store nominal MuJoCo model arrays for clean reset between episodes."""

    def __init__(self, model: Any) -> None:
        self.geom_friction = model.geom_friction.copy()
        self.body_mass = model.body_mass.copy()
        self.body_inertia = model.body_inertia.copy()


def apply_physics_scales(
    model: Any,
    data: Any,
    snap: PhysicsSnapshot,
    *,
    friction_scale: float,
    mass_scale: float,
) -> None:
    model.geom_friction[:] = snap.geom_friction * friction_scale
    model.body_mass[:] = snap.body_mass
    model.body_inertia[:] = snap.body_inertia
    n_mass = min(model.body_mass.shape[0], snap.body_mass.shape[0])
    if n_mass > 1 and mass_scale != 1.0:
        model.body_mass[1:n_mass] = snap.body_mass[1:n_mass] * mass_scale
        if model.body_inertia.shape == snap.body_inertia.shape:
            model.body_inertia[1:n_mass] = snap.body_inertia[1:n_mass] * mass_scale
    mujoco.mj_setConst(model, data)


class FrictionMassWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, *, friction_scale: float = 1.0, mass_scale: float = 1.0) -> None:
        super().__init__(env)
        self.friction_scale = float(friction_scale)
        self.mass_scale = float(mass_scale)
        model = env.unwrapped.model
        self._snap = PhysicsSnapshot(model)
        # mj_setConst must not run on live env data after reset (it clobbers qpos).
        self._scratch_data = mujoco.MjData(model)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        apply_physics_scales(
            self.env.unwrapped.model,
            self._scratch_data,
            self._snap,
            friction_scale=self.friction_scale,
            mass_scale=self.mass_scale,
        )
        return self.env.reset(seed=seed, options=options)


class ObsNoiseWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, *, noise_std: float, rng_seed: int = 0) -> None:
        super().__init__(env)
        self.noise_std = float(noise_std)
        self._rng = np.random.default_rng(rng_seed)

    def observation(self, observation):
        if self.noise_std <= 0:
            return observation
        obs = np.asarray(observation, dtype=np.float64)
        return obs + self._rng.normal(0.0, self.noise_std, size=obs.shape)


class ActionDelayWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, *, delay: int = 0) -> None:
        super().__init__(env)
        self.delay = int(delay)
        self._queue: deque[np.ndarray] = deque()
        self._zero: np.ndarray | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._queue.clear()
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if self._zero is None:
            self._zero = np.zeros_like(action)
        self._queue.append(action)
        if len(self._queue) <= self.delay:
            applied = self._zero
        else:
            applied = self._queue.popleft()
        return self.env.step(applied)


class CombinedOODWrapper(gym.Wrapper):
    """Fixed moderate combined shift from the experiment spec."""

    FRICTION = 0.6
    MASS = 1.25
    OBS_NOISE = 0.03

    def __init__(self, env: gym.Env, *, rng_seed: int = 0) -> None:
        env = FrictionMassWrapper(env, friction_scale=self.FRICTION, mass_scale=self.MASS)
        env = ObsNoiseWrapper(env, noise_std=self.OBS_NOISE, rng_seed=rng_seed)
        super().__init__(env)


def wrap_env(
    env: gym.Env,
    perturbation: str,
    *,
    value: float | int | None = None,
    rng_seed: int = 0,
) -> gym.Env:
    name = perturbation.lower()
    if name == "nominal" or (name == "friction_scale" and value == 1.0) or (name == "mass_scale" and value == 1.0):
        return FrictionMassWrapper(env, friction_scale=1.0, mass_scale=1.0)
    if name == "friction_scale":
        return FrictionMassWrapper(env, friction_scale=float(value), mass_scale=1.0)
    if name == "mass_scale":
        return FrictionMassWrapper(env, friction_scale=1.0, mass_scale=float(value))
    if name == "obs_noise_std":
        return ObsNoiseWrapper(env, noise_std=float(value), rng_seed=rng_seed)
    if name == "action_delay":
        return ActionDelayWrapper(env, delay=int(value))
    if name == "combined":
        return CombinedOODWrapper(env, rng_seed=rng_seed)
    raise ValueError(f"Unknown perturbation {perturbation}")


def stack_perturbations(env: gym.Env, config: dict[str, float | int], *, rng_seed: int = 0) -> gym.Env:
    """Apply multiple perturbations (used for Exp2 OOD stress sets)."""
    friction = float(config.get("friction_scale", 1.0))
    mass = float(config.get("mass_scale", 1.0))
    env = FrictionMassWrapper(env, friction_scale=friction, mass_scale=mass)
    if "obs_noise_std" in config:
        env = ObsNoiseWrapper(env, noise_std=float(config["obs_noise_std"]), rng_seed=rng_seed)
    if "action_delay" in config:
        env = ActionDelayWrapper(env, delay=int(config["action_delay"]))
    return env


DEFAULT_SWEEPS: dict[str, list[float | int]] = {
    "friction_scale": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
    "mass_scale": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
    "obs_noise_std": [0.0, 0.01, 0.03, 0.05, 0.1, 0.2],
    "action_delay": [0, 1, 2, 3],
}

EXP2_CONDITIONS: dict[str, dict[str, float]] = {
    "nominal": {"friction_scale": 1.0, "mass_scale": 1.0, "obs_noise_std": 0.0},
    "ood_friction": {"friction_scale": 0.5, "mass_scale": 1.0, "obs_noise_std": 0.0},
    "ood_mass": {"friction_scale": 1.0, "mass_scale": 1.5, "obs_noise_std": 0.0},
    "ood_noise": {"friction_scale": 1.0, "mass_scale": 1.0, "obs_noise_std": 0.05},
    "ood_combined": {"friction_scale": 0.5, "mass_scale": 1.5, "obs_noise_std": 0.05},
}


def assert_physics_mutation(env: gym.Env, friction_scale: float, mass_scale: float, snap: PhysicsSnapshot) -> None:
    model = env.unwrapped.model
    assert np.allclose(model.geom_friction, snap.geom_friction * friction_scale)
    assert np.allclose(model.body_mass[0], snap.body_mass[0])
    assert np.allclose(model.body_mass[1:], snap.body_mass[1:] * mass_scale)
    assert np.allclose(model.body_inertia[1:], snap.body_inertia[1:] * mass_scale)


def nominal_snapshot(env: gym.Env) -> PhysicsSnapshot:
    return PhysicsSnapshot(env.unwrapped.model)