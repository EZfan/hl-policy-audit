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
from hl_audit.checkpoints import PINNED_CHECKPOINTS, CheckpointSpec

_HL_ENV_MAP = {
    "Ant-v5": hl_heuristic.Ant,
    "HalfCheetah-v5": hl_heuristic.HalfCheetah,
    "Walker2d-v5": hl_heuristic.Walker2d,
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

    def __init__(self, env_id: str, *, cache_dir: str | None = None) -> None:
        del cache_dir  # hf_hub_download manages default cache
        spec = PINNED_CHECKPOINTS[env_id]
        self.spec = spec
        self._model = load_sb3_policy(spec)

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        del step
        action, _ = self._model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float64).reshape(-1)


def build_policy(
    env_id: str,
    kind: str,
    *,
    lbg_dir: str | None = None,
) -> Callable[[np.ndarray, int], np.ndarray]:
    kind = kind.lower()
    if kind in ("hl", "hl_v2", "heuristic"):
        return HLV2Policy(env_id)
    if kind in ("drl", "sac", "tqc", "nn", "deep_rl"):
        return DeepRLPolicy(env_id)
    if kind in ("hl_v1_rhythmic", "lbg_rhythmic"):
        if not lbg_dir:
            raise ValueError("hl_v1 policies require --lbg-dir")
        return _load_lbg_rhythmic_ant(lbg_dir)
    if kind in ("hl_v1_mpc", "lbg_mpc"):
        if not lbg_dir:
            raise ValueError("hl_v1 policies require --lbg-dir")
        return _load_lbg_mpc_ant(lbg_dir)
    raise ValueError(f"Unknown policy kind: {kind}")


def _ensure_lbg_on_path(lbg_dir: str) -> Path:
    root = Path(lbg_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(lbg_dir)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _load_lbg_rhythmic_ant(lbg_dir: str) -> Callable[[np.ndarray, int], np.ndarray]:
    _ensure_lbg_on_path(lbg_dir)
    mod = importlib.import_module("heuristic_ant")
    agent = mod.RhythmicAntAgent()
    return lambda obs, step: np.asarray(agent.step(obs, step), dtype=np.float64)


def _load_lbg_mpc_ant(lbg_dir: str) -> Callable[[np.ndarray, int], np.ndarray]:
    root = _ensure_lbg_on_path(lbg_dir)
    spec = importlib.util.spec_from_file_location(
        "lbg_heuristic_ant_min",
        root / "heuristic_ant_min_policy.py",
    )
    if spec is None or spec.loader is None:
        raise ImportError("heuristic_ant_min_policy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    policy = mod.build_policy()
    return lambda obs, step: np.asarray(policy(obs), dtype=np.float64)