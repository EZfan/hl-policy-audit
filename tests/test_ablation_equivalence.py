import numpy as np
import gymnasium as gym

from envpool.mujoco.gym import heuristic as hl
from hl_audit.ablation.gate import AblationGate
from hl_audit.ablation.instrumented import INSTRUMENTED
from hl_audit.ablations import measure_complexity


_REF_CLS = {
    "Ant-v5": hl.Ant,
    "HalfCheetah-v5": hl.HalfCheetah,
    "Walker2d-v5": hl.Walker2d,
}


def _max_diff_on_trajectory(env_id: str, obs_batch: np.ndarray, steps: list[int]) -> float:
    ref = _REF_CLS[env_id]()
    inst = INSTRUMENTED[env_id][0](AblationGate())
    worst = 0.0
    for t in steps:
        a_ref = ref(obs_batch, t)
        a_inst = inst(obs_batch, t)
        worst = max(worst, float(np.max(np.abs(a_ref - a_inst))))
    return worst


def _hl_rollout_trajectory(env_id: str, *, seed: int = 0, min_steps: int = 500) -> tuple[np.ndarray, list[int]]:
    ref = _REF_CLS[env_id]()
    env = gym.make(env_id)
    obs_list: list[np.ndarray] = []
    step_ids: list[int] = []
    try:
        obs, _ = env.reset(seed=seed)
        episode_step = 0
        while len(obs_list) < min_steps:
            obs_list.append(np.asarray(obs, dtype=np.float64))
            step_ids.append(episode_step)
            action = ref(np.asarray(obs, dtype=np.float64).reshape(1, -1), episode_step)[0]
            obs, _, terminated, truncated, _ = env.step(action)
            episode_step += 1
            if terminated or truncated:
                obs, _ = env.reset()
                episode_step = 0
    finally:
        env.close()
    return np.stack(obs_list, axis=0), step_ids


def test_instrumented_matches_envpool_hl_rollout_500_steps():
    max_diffs: dict[str, float] = {}
    for env_id in ("Ant-v5", "HalfCheetah-v5", "Walker2d-v5"):
        batch, steps = _hl_rollout_trajectory(env_id, min_steps=500)
        diff = _max_diff_on_trajectory(env_id, batch, steps)
        max_diffs[env_id] = diff
        assert diff < 1e-6, f"{env_id} max |Δa|={diff}"
    # HalfCheetah requires tight numeric match after sign fixes
    assert max_diffs["HalfCheetah-v5"] < 1e-12


def test_measure_complexity_prunes_disabled_branches():
    full = measure_complexity("HalfCheetah-v5", ())
    ko = measure_complexity("HalfCheetah-v5", ("recovery_flipped",))
    assert ko.ast_nodes < full.ast_nodes
    assert ko.source_bytes < full.source_bytes
    assert ko.gzip_bytes < full.gzip_bytes
    full_ant = measure_complexity("Ant-v5", ())
    ko_ant = measure_complexity("Ant-v5", ("orientation",))
    assert ko_ant.ast_nodes < full_ant.ast_nodes
    assert ko_ant.source_bytes < full_ant.source_bytes