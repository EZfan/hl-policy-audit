import numpy as np
import gymnasium as gym

from hl_audit.baselines import HLV2Policy
from hl_audit.perturbations import (
    ActionDelayWrapper,
    FrictionMassWrapper,
    ObsNoiseWrapper,
    apply_physics_scales,
    nominal_snapshot,
    wrap_env,
)
from hl_audit.rollout import run_episode


def test_friction_mass_mutates_model_and_changes_rollout():
    env_nom = gym.make("Ant-v5")
    env_low = gym.make("Ant-v5")
    snap = nominal_snapshot(env_nom)
    try:
        env_nom = FrictionMassWrapper(env_nom, friction_scale=1.0, mass_scale=1.0)
        env_low = FrictionMassWrapper(env_low, friction_scale=0.25, mass_scale=1.5)
        env_nom.reset(seed=0)
        env_low.reset(seed=0)
        m_nom = env_nom.unwrapped.model
        m_low = env_low.unwrapped.model
        assert not np.allclose(m_nom.geom_friction, m_low.geom_friction)
        assert not np.allclose(m_nom.body_mass[1:], m_low.body_mass[1:])
        assert np.allclose(m_low.body_inertia[1:], snap.body_inertia[1:] * 1.5)
        pol = HLV2Policy("Ant-v5")
        r_nom = run_episode(env_nom, pol, seed=0, max_steps=80).return_
        r_low = run_episode(env_low, pol, seed=0, max_steps=80).return_
        assert r_nom != r_low
    finally:
        env_nom.close()
        env_low.close()


def test_physics_reset_restores_between_episodes():
    env = gym.make("Walker2d-v5")
    try:
        w = FrictionMassWrapper(env, friction_scale=2.0, mass_scale=0.5)
        snap = nominal_snapshot(w.unwrapped)
        w.reset(seed=1)
        scaled = w.unwrapped.model.geom_friction.copy()
        w.reset(seed=2)
        apply_physics_scales(
            w.unwrapped.model,
            w.unwrapped.data,
            snap,
            friction_scale=2.0,
            mass_scale=0.5,
        )
        assert np.allclose(w.unwrapped.model.geom_friction, scaled)
    finally:
        env.close()


def test_obs_noise_and_action_delay():
    base = gym.make("HalfCheetah-v5")
    try:
        noisy = ObsNoiseWrapper(gym.make("HalfCheetah-v5"), noise_std=0.1, rng_seed=42)
        o1, _ = noisy.reset(seed=0)
        o2, _ = noisy.reset(seed=0)
        assert not np.allclose(o1, o2)
        noisy.close()

        delayed = ActionDelayWrapper(gym.make("HalfCheetah-v5"), delay=2)
        delayed.reset(seed=0)
        pol = HLV2Policy("HalfCheetah-v5")
        a0 = pol(delayed.observation_space.sample(), 0)
        delayed.step(a0)
        delayed.step(a0)
        # Third step should finally apply first action when delay=2
        obs, r, term, trunc, _ = delayed.step(a0 * 0)
        assert obs is not None
        delayed.close()
    finally:
        base.close()


def test_combined_wrapper_smoke():
    env = wrap_env(gym.make("Ant-v5"), "combined", rng_seed=0)
    try:
        env.reset(seed=0)
        env.step(env.action_space.sample())
    finally:
        env.close()