"""Pinned Minari / Hugging Face policy checkpoints (mujoco11.csv alignment)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Algo = Literal["SAC", "TQC"]


@dataclass(frozen=True)
class CheckpointSpec:
    env_id: str
    repo_id: str
    zip_filename: str
    algo: Algo
    commit_note: str = ""


# Case-sensitive filenames verified via HF API tree listing (Dec 2025).
# Ant/Walker2d repos contain duplicate lower-case zips; we pin the capital-SAC variants.
PINNED_CHECKPOINTS: dict[str, CheckpointSpec] = {
    "Ant-v5": CheckpointSpec(
        env_id="Ant-v5",
        repo_id="farama-minari/Ant-v5-SAC-medium",
        zip_filename="ant-v5-SAC-medium.zip",
        algo="SAC",
        commit_note="de5978d34b0118341df2b0a30232c5d2bfcb148e",
    ),
    "HalfCheetah-v5": CheckpointSpec(
        env_id="HalfCheetah-v5",
        repo_id="farama-minari/HalfCheetah-v5-TQC-expert",
        zip_filename="halfcheetah-v5-TQC-expert.zip",
        algo="TQC",
        commit_note="995505ac89e1a96bec541dfe9ec8bd86b7e46fda",
    ),
    "Walker2d-v5": CheckpointSpec(
        env_id="Walker2d-v5",
        repo_id="farama-minari/Walker2d-v5-SAC-expert",
        zip_filename="walker2d-v5-SAC-expert.zip",
        algo="SAC",
        commit_note="2b0ab400beed313a86d84bd82a6e120aa89a61e3",
    ),
}

MVP_ENVS = tuple(PINNED_CHECKPOINTS.keys())