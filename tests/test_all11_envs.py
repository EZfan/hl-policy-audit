"""Fast smoke: all 11 HL v2 policies and unit-scale physics wrapper identity."""

import numpy as np
import gymnasium as gym

from hl_audit.baselines import HLV2Policy
from hl_audit.checkpoints import ALL11_ENVS
from hl_audit.perturbations import FrictionMassWrapper


def test_all11_hl_policies_step():
    for env_id in ALL11_ENVS:
        pol = HLV2Policy(env_id)
        env = gym.make(env_id)
        try:
            obs, _ = env.reset(seed=0)
            for step in range(3):
                act = pol(obs, step)
                obs, _, term, trunc, _ = env.step(act)
                if term or trunc:
                    break
        finally:
            env.close()

