"""Pinned Minari / Hugging Face policy checkpoints (mujoco11.csv alignment)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Algo = Literal["SAC", "TQC"]


@dataclass(frozen=True)
class CheckpointSpec:
    env_id: str
    repo_id: str
    zip_filename: str
    algo: Algo
    commit_note: str = ""
    drl_obs_dim: int | None = None  # slice observation prefix when Gymnasium obs expanded


# Verified via HF API tree listing + load/step smoke (Dec 2025).
PINNED_CHECKPOINTS: dict[str, CheckpointSpec] = {
    "Ant-v5": CheckpointSpec(
        "Ant-v5",
        "farama-minari/Ant-v5-SAC-medium",
        "ant-v5-SAC-medium.zip",
        "SAC",
        "de5978d34b0118341df2b0a30232c5d2bfcb148e",
    ),
    "HalfCheetah-v5": CheckpointSpec(
        "HalfCheetah-v5",
        "farama-minari/HalfCheetah-v5-TQC-expert",
        "halfcheetah-v5-TQC-expert.zip",
        "TQC",
        "995505ac89e1a96bec541dfe9ec8bd86b7e46fda",
    ),
    "Hopper-v5": CheckpointSpec(
        "Hopper-v5",
        "farama-minari/Hopper-v5-SAC-expert",
        "hopper-v5-SAC-expert.zip",
        "SAC",
        "bff2655df9e6bfcafa9edb1aa88cf1541f9ee3af",
    ),
    "Humanoid-v5": CheckpointSpec(
        "Humanoid-v5",
        "farama-minari/Humanoid-v5-TQC-expert",
        "humanoid-v5-TQC-expert.zip",
        "TQC",
        "e5a86ffdb70e6f4750f39c0464ac026a8437001a",
    ),
    "HumanoidStandup-v5": CheckpointSpec(
        "HumanoidStandup-v5",
        "farama-minari/HumanoidStandup-v5-SAC-expert",
        "humanoidstandup-v5-SAC-expert.zip",
        "SAC",
        "a8a03edfc28ef8713f73b3d25445eedd4bbb776d",
        drl_obs_dim=45,
    ),
    "InvertedDoublePendulum-v5": CheckpointSpec(
        "InvertedDoublePendulum-v5",
        "farama-minari/InvertedDoublePendulum-v5-SAC-expert",
        "inverteddoublependulum-v5-sac-expert.zip",
        "SAC",
        "8e4db31851f6572d16c79f835687b666fdccb9c8",
    ),
    "InvertedPendulum-v5": CheckpointSpec(
        "InvertedPendulum-v5",
        "farama-minari/InvertedPendulum-v5-SAC-expert",
        "invertedpendulum-v5-sac-expert.zip",
        "SAC",
        "d67981f53073e6d22908e8a3c793931533ca0bcd",
    ),
    "Pusher-v5": CheckpointSpec(
        "Pusher-v5",
        "farama-minari/Pusher-v5-SAC-expert",
        "pusher-v5-SAC-expert.zip",
        "SAC",
        "3e103602f3fba3500ee6f21d762c0ff3e94892ff",
    ),
    "Reacher-v5": CheckpointSpec(
        "Reacher-v5",
        "farama-minari/Reacher-v5-SAC-expert",
        "reacher-v5-SAC-expert.zip",
        "SAC",
        "ad8fadfbe3ab40ce9c1bae5b33641041056b3090",
    ),
    "Swimmer-v5": CheckpointSpec(
        "Swimmer-v5",
        "farama-minari/Swimmer-v5-SAC-expert",
        "swimmer-v5-sac-expert.zip",
        "SAC",
        "29200dad4d84ac9dabeff7e329f5b0f2aed19f86",
    ),
    "Walker2d-v5": CheckpointSpec(
        "Walker2d-v5",
        "farama-minari/Walker2d-v5-SAC-expert",
        "walker2d-v5-SAC-expert.zip",
        "SAC",
        "2b0ab400beed313a86d84bd82a6e120aa89a61e3",
    ),
}

ALL11_ENVS: tuple[str, ...] = tuple(PINNED_CHECKPOINTS.keys())
MVP_ENVS: tuple[str, ...] = ("HalfCheetah-v5", "Ant-v5", "Walker2d-v5")


def resolve_envs(env_args: list[str]) -> list[str]:
    if len(env_args) == 1 and env_args[0] == "mvp3":
        return list(MVP_ENVS)
    if len(env_args) == 1 and env_args[0] == "all11":
        return list(ALL11_ENVS)
    unknown = [e for e in env_args if e not in PINNED_CHECKPOINTS]
    if unknown:
        raise ValueError(f"Unknown envs: {unknown}")
    return env_args


def align_drl_observation(env_id: str, obs: np.ndarray) -> np.ndarray:
    spec = PINNED_CHECKPOINTS[env_id]
    obs = np.asarray(obs, dtype=np.float64)
    if spec.drl_obs_dim is not None:
        return obs[: spec.drl_obs_dim]
    return obs