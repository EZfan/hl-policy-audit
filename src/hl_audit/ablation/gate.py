"""Toggle ablation blocks without changing nominal (all-on) behavior."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AblationGate:
    """When a block is disabled, its dedicated branch is skipped and neutral defaults apply."""

    disabled: frozenset[str] = field(default_factory=frozenset)

    def on(self, block: str) -> bool:
        return block not in self.disabled


ANT_BLOCKS = (
    "orientation",
    "foot_clearance",
    "stride_state",
    "driving_thrust",
    "yaw_turn",
    "roll_balance",
    "fore_brace",
    "aft_brace",
    "landing_cap",
)

HALFCHEETAH_BLOCKS = (
    "gait_phase",
    "pitch_height",
    "compression_load",
    "speed_fast_feedback",
    "tilt_guard",
    "recovery_stuck",
    "recovery_flipped",
)

WALKER2D_BLOCKS = (
    "foot_gap_load",
    "stride_timing",
    "hip_drive",
    "knee_bend",
    "ankle_toe",
    "pitch_coupling",
)