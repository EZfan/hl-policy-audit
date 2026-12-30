import numpy as np
import gymnasium as gym

from envpool.mujoco.gym import heuristic as hl
from hl_audit.ablation.gate import AblationGate
from hl_audit.ablation.instrumented import INSTRUMENTED


def _max_diff(env_id: str, obs_batch: np.ndarray, steps: list[int]) -> float:
    ref_cls = {"Ant-v5": hl.Ant, "HalfCheetah-v5": hl.HalfCheetah, "Walker2d-v5": hl.Walker2d}[env_id]
    inst_cls = INSTRUMENTED[env_id][0]
    ref = ref_cls()
    inst = inst_cls(AblationGate())
    worst = 0.0
    for t in steps:
        a_ref = ref(obs_batch, t)
        a_inst = inst(obs_batch, t)
        worst = max(worst, float(np.max(np.abs(a_ref - a_inst))))
    return worst


def test_instrumented_matches_envpool_random():
    rng = np.random.default_rng(0)
    for env_id, dim in (("Ant-v5", 27), ("HalfCheetah-v5", 17), ("Walker2d-v5", 17)):
        obs = rng.normal(size=(8, dim))
        assert _max_diff(env_id, obs, list(range(0, 120, 7))) < 1e-6


def test_instrumented_matches_envpool_real_trajectory():
    for env_id in ("Ant-v5", "HalfCheetah-v5", "Walker2d-v5"):
        env = gym.make(env_id)
        try:
            obs, _ = env.reset(seed=123)
            traj = [obs]
            for _ in range(150):
                obs, _, term, trunc, _ = env.step(env.action_space.sample())
                traj.append(obs)
                if term or trunc:
                    break
            batch = np.asarray(traj, dtype=np.float64)
            steps = list(range(len(traj)))
            assert _max_diff(env_id, batch, steps) < 1e-6
        finally:
            env.close()