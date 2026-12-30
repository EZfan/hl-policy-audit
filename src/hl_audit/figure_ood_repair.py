"""Fig 6 — OOD repair (EMA Pareto + blind retention bars)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from hl_audit.ood_repair import EMARow


def plot_fig6_ood_repair(
    ema_rows: list[EMARow],
    blind_summary: list[dict[str, Any]],
    out_dir: Path,
    *,
    include_4b: bool = True,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.subplots_adjust(wspace=0.28, top=0.88, bottom=0.14)
    ax_a, ax_b = axes

    env_colors = {
        "Humanoid-v5": "#1f77b4",
        "Walker2d-v5": "#ff7f0e",
        "Ant-v5": "#2ca02c",
        "HalfCheetah-v5": "#d62728",
    }
    for env_id in sorted({r.env for r in ema_rows}):
        color = env_colors.get(env_id, "#444444")
        traj: list[tuple[float, float, float]] = []
        for alpha in [1.0, 0.7, 0.5, 0.3]:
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
            ax_a.plot(xs, ys, "-o", color=color, label=env_id.replace("-v5", ""), linewidth=1.6, markersize=5)
            for a, ny, dx in traj:
                ax_a.annotate(f"{a:g}", (dx, ny), fontsize=6, xytext=(3, 3), textcoords="offset points")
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
                s=120,
                color=color,
                edgecolors="black",
                linewidths=0.4,
                zorder=5,
            )

    ax_a.set_xlabel("Retention % on delay_1")
    ax_a.set_ylabel("Retention % on obs_noise_0.05")
    ax_a.set_title("Panel A — EMA Noise vs Delay Pareto", pad=10)
    ax_a.grid(True, alpha=0.25)
    ax_a.legend(fontsize=8, frameon=False, loc="best")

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
        for i, (key, lab, col) in enumerate(zip(policy_keys, labels, colors_b, strict=False)):
            offsets = x + (i - (len(policy_keys) - 1) / 2) * width
            vals = [
                float(v) if (v := row.get(f"{key}_mean_retention_pct")) is not None else float("nan")
                for row in blind_summary
            ]
            bars = ax_b.bar(offsets, vals, width=width, color=col, label=lab)
            for bar, val in zip(bars, vals, strict=True):
                if np.isfinite(val):
                    ax_b.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.0f}", ha="center", va="bottom", fontsize=7)
        ax_b.set_xticks(x, [e.replace("-v5", "") for e in envs])
        ax_b.set_ylabel("Mean blind OOD retention %")
        ax_b.set_title("Panel B — Blind harsh OOD (seeds 100–109)", pad=10)
        ax_b.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2)
        ax_b.grid(True, axis="y", alpha=0.25)
    else:
        ax_b.axis("off")

    fig.suptitle("Fig 6 — OOD repair audit (Exp 4)", fontsize=13, y=0.98)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig6_ood_repair.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)