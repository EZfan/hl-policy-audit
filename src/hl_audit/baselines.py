"""Aligned HL v2 and Deep RL baselines for Gymnasium MuJoCo v5."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Callable

import numpy as np
from huggingface_hub import hf_hub_download
from stable_baselines3 import SAC
from sb3_contrib import TQC

from envpool.mujoco.gym import heuristic as hl_heuristic
from hl_audit.checkpoints import PINNED_CHECKPOINTS, CheckpointSpec, align_drl_observation

_HL_ENV_MAP: dict[str, type] = {
    cls.task: cls
    for cls in (
        hl_heuristic.Ant,
        hl_heuristic.HalfCheetah,
        hl_heuristic.Hopper,
        hl_heuristic.Humanoid,
        hl_heuristic.HumanoidStandup,
        hl_heuristic.InvertedDoublePendulum,
        hl_heuristic.InvertedPendulum,
        hl_heuristic.Pusher,
        hl_heuristic.Reacher,
        hl_heuristic.Swimmer,
        hl_heuristic.Walker2d,
    )
}


class HLV2Policy:
    """Wrap envpool programmatic policy for single-env `(obs, step) -> action`."""

    def __init__(self, env_id: str) -> None:
        if env_id not in _HL_ENV_MAP:
            raise KeyError(f"No HL v2 policy for {env_id}")
        self.env_id = env_id
        self._inner = _HL_ENV_MAP[env_id]()

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        batch = np.asarray(obs, dtype=np.float64).reshape(1, -1)
        action = self._inner(batch, step)
        return np.asarray(action[0], dtype=np.float64)


def load_sb3_policy(spec: CheckpointSpec):
    path = hf_hub_download(spec.repo_id, spec.zip_filename)
    if spec.algo == "SAC":
        return SAC.load(path)
    if spec.algo == "TQC":
        return TQC.load(path)
    raise ValueError(spec.algo)


class DeepRLPolicy:
    """SB3 policy loaded from pinned Minari HF checkpoint."""

    def __init__(self, env_id: str) -> None:
        spec = PINNED_CHECKPOINTS[env_id]
        self.spec = spec
        self.env_id = env_id
        self._model = load_sb3_policy(spec)

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        del step
        obs = align_drl_observation(self.env_id, obs)
        action, _ = self._model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float64).reshape(-1)


def lbg_ant_dir(lbg_dir: str) -> Path:
    root = Path(lbg_dir).expanduser().resolve()
    ant = root / "mujoco" / "ant"
    if (ant / "heuristic_ant.py").is_file():
        return ant
    if (root / "heuristic_ant.py").is_file():
        return root
    raise FileNotFoundError(f"learning-beyond-gradients ant policies not under {root}/mujoco/ant")


def _import_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class LBGStatefulPolicy:
    """Wrapper calling reset() on episode boundaries for stateful LBG controllers."""

    def __init__(self, factory: Callable[[], object]) -> None:
        self._factory = factory
        self._inner = factory()

    def on_reset(self) -> None:
        self._inner = self._factory()
        if hasattr(self._inner, "reset"):
            self._inner.reset()

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        del step
        return np.asarray(self._inner.act(obs), dtype=np.float64)


def load_lbg_rhythmic_ant(lbg_dir: str) -> LBGStatefulPolicy:
    ant_dir = lbg_ant_dir(lbg_dir)
    mod = _import_module_from_path("lbg_heuristic_ant", ant_dir / "heuristic_ant.py")

    def factory():
        return mod.RhythmicAntAgent(mod.AntPolicyConfig())

    return LBGStatefulPolicy(factory)


def load_lbg_mpc_ant(lbg_dir: str) -> LBGStatefulPolicy:
    ant_dir = lbg_ant_dir(lbg_dir)
    mod = _import_module_from_path("lbg_heuristic_ant_mpc", ant_dir / "heuristic_ant_min_policy.py")

    def factory():
        return mod.AntMPCPolicy()

    return LBGStatefulPolicy(factory)


def build_policy(
    env_id: str,
    kind: str,
    *,
    lbg_dir: str | None = None,
):
    kind = kind.lower()
    if kind in ("hl", "hl_v2", "heuristic"):
        return HLV2Policy(env_id)
    if kind in ("drl", "sac", "tqc", "nn", "deep_rl"):
        return DeepRLPolicy(env_id)
    if kind in ("hl_v1_rhythmic", "lbg_rhythmic"):
        if not lbg_dir:
            raise ValueError("hl_v1 policies require --lbg-dir")
        return load_lbg_rhythmic_ant(lbg_dir)
    if kind in ("hl_v1_mpc", "lbg_mpc"):
        if not lbg_dir:
            raise ValueError("hl_v1 policies require --lbg-dir")
        return load_lbg_mpc_ant(lbg_dir)
    raise ValueError(f"Unknown policy kind: {kind}")