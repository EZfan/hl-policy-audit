"""Fig 6 — OOD repair (EMA Pareto + blind retention bars)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from hl_audit.ood_repair import EMARow

_TRAJ_ALPHAS = [1.0, 0.7, 0.5, 0.3]
_ENDPOINT_LABEL_OFFSETS = [
    (10, 8, -10, -8),
    (-12, 10, 12, -10),
    (10, -10, -10, 10),
    (-12, -8, 10, 8),
]


def plot_fig6_ood_repair(
    ema_rows: list[EMARow],
    blind_summary: list[dict[str, Any]],
    out_dir: Path,
    *,
    include_4b: bool = True,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    fig.subplots_adjust(wspace=0.30, top=0.76, bottom=0.12, left=0.07, right=0.98)
    ax_a, ax_b = axes

    env_colors = {
        "Humanoid-v5": "#1f77b4",
        "Walker2d-v5": "#ff7f0e",
        "Ant-v5": "#2ca02c",
        "HalfCheetah-v5": "#d62728",
    }
    marker_sizes = [52, 40, 32, 24]

    env_ids = sorted({r.env for r in ema_rows})
    for idx, env_id in enumerate(env_ids):
        color = env_colors.get(env_id, "#444444")
        traj: list[tuple[float, float, float]] = []
        for alpha in _TRAJ_ALPHAS:
            noise = next(
                (r for r in ema_rows if r.env == env_id and r.alpha == alpha and r.condition == "obs_noise_0.05"),
                None,
            )
            delay = next(
                (r for r in ema_rows if r.env == env_id and r.alpha == alpha and r.condition == "delay_1"),
                None,
            )
            if noise and delay:
                traj.append((alpha, noise.retention_pct, delay.retention_pct))
        if traj:
            xs = [t[2] for t in traj]
            ys = [t[1] for t in traj]
            ax_a.plot(
                xs,
                ys,
                "-",
                color=color,
                label=env_id.replace("-v5", ""),
                linewidth=1.6,
                zorder=3,
            )
            for j, (dx, ny) in enumerate(zip(xs, ys, strict=True)):
                ax_a.scatter(
                    [dx],
                    [ny],
                    s=marker_sizes[j],
                    color=color,
                    edgecolors="white",
                    linewidths=0.4,
                    zorder=4,
                )
            ox1, oy1, ox2, oy2 = _ENDPOINT_LABEL_OFFSETS[idx % len(_ENDPOINT_LABEL_OFFSETS)]
            ax_a.annotate(
                "α=1.0",
                (xs[0], ys[0]),
                fontsize=6,
                xytext=(ox1, oy1),
                textcoords="offset points",
                color=color,
            )
            ax_a.annotate(
                "α=0.3",
                (xs[-1], ys[-1]),
                fontsize=6,
                xytext=(ox2, oy2),
                textcoords="offset points",
                color=color,
            )

        drl_n = next(
            (r for r in ema_rows if r.env == env_id and r.policy == "deep_rl" and r.condition == "obs_noise_0.05"),
            None,
        )
        drl_d = next(
            (r for r in ema_rows if r.env == env_id and r.policy == "deep_rl" and r.condition == "delay_1"),
            None,
        )
        if drl_n and drl_d:
            ax_a.scatter(
                [drl_d.retention_pct],
                [drl_n.retention_pct],
                marker="*",
                s=200,
                color=color,
                edgecolors="black",
                linewidths=0.5,
                zorder=5,
            )

    ax_a.set_xlabel("Return vs original HL v2 nominal — delay_1 (%)")
    ax_a.set_ylabel("Return vs original HL v2 nominal — obs_noise_0.05 (%)")
    ax_a.set_title("Panel A — EMA noise vs delay (marker size: α 1.0 → 0.3)", pad=8)
    ax_a.grid(True, alpha=0.25)
    xmin, xmax = ax_a.get_xlim()
    ymin, ymax = ax_a.get_ylim()
    dx = max((xmax - xmin) * 0.12, 5.0)
    dy = max((ymax - ymin) * 0.14, 5.0)
    ax_a.set_xlim(xmin - dx * 0.25, xmax + dx)
    ax_a.set_ylim(ymin - dy * 0.2, ymax + dy)

    handles_a, labels_a = ax_a.get_legend_handles_labels()
    handles_a.append(
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker="*",
            color="black",
            markersize=12,
            markerfacecolor="#888888",
            label="Deep RL (delay, noise)",
        )
    )
    labels_a.append("Deep RL (delay, noise)")
    ax_a.legend(handles_a, labels_a, loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    if blind_summary:
        envs = [row["env"] for row in blind_summary]
        x = np.arange(len(envs))
        width = 0.18
        policy_keys = ["original", "repair_4a"]
        labels = ["Original HL v2", "4A Surgical Repair"]
        colors_b = ["#4c72b0", "#dd8452"]
        if include_4b:
            policy_keys.append("repair_4b")
            labels.append("4B OOD-HL Refined")
            colors_b.append("#55a868")
        policy_keys.append("deep_rl")
        labels.append("Deep RL")
        colors_b.append("#c44e52")
        ymax = 0.0
        for i, (key, lab, col) in enumerate(zip(policy_keys, labels, colors_b, strict=False)):
            offsets = x + (i - (len(policy_keys) - 1) / 2) * width
            vals = [
                float(v) if (v := row.get(f"{key}_mean_retention_pct")) is not None else float("nan")
                for row in blind_summary
            ]
            ymax = max(ymax, max((v for v in vals if np.isfinite(v)), default=0.0))
            bars = ax_b.bar(offsets, vals, width=width, color=col, label=lab)
            for bar, val in zip(bars, vals, strict=True):
                if np.isfinite(val):
                    ax_b.text(
                        bar.get_x() + bar.get_width() / 2,
                        val + max(2.0, ymax * 0.02),
                        f"{val:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
        ax_b.set_xticks(x, [e.replace("-v5", "") for e in envs])
        ax_b.set_ylabel("Mean harsh OOD return vs HL v2 nominal (%)")
        ax_b.set_title("Panel B — Blind OOD (seeds 100–109)", pad=8)
        ax_b.set_ylim(0, max(ymax * 1.22, 10.0))
        ax_b.grid(True, axis="y", alpha=0.25)
        ax_b.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.92)
    else:
        ax_b.axis("off")

    fig.suptitle("Fig 6 — OOD repair audit (Exp 4)", fontsize=13, y=0.99)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig6_ood_repair.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)