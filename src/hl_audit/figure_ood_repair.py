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
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    fig.subplots_adjust(wspace=0.30, top=0.72, bottom=0.12, left=0.07, right=0.98)
    ax_a, ax_b = axes

    env_colors = {
        "Humanoid-v5": "#1f77b4",
        "Walker2d-v5": "#ff7f0e",
        "Ant-v5": "#2ca02c",
        "HalfCheetah-v5": "#d62728",
    }
    star_offsets = [(8, 8), (-10, 10), (10, -8), (-8, -10)]
    alpha_offsets = [(6, 5), (-7, 6), (5, -6), (-6, -5)]

    for idx, env_id in enumerate(sorted({r.env for r in ema_rows})):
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
            ax_a.plot(
                xs,
                ys,
                "-o",
                color=color,
                label=env_id.replace("-v5", ""),
                linewidth=1.6,
                markersize=5,
            )
            for j, (a, ny, dx) in enumerate(traj):
                ox, oy = alpha_offsets[j % len(alpha_offsets)]
                ax_a.annotate(
                    f"{a:g}",
                    (dx, ny),
                    fontsize=6,
                    xytext=(ox, oy),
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
            sox, soy = star_offsets[idx % len(star_offsets)]
            ax_a.scatter(
                [drl_d.retention_pct],
                [drl_n.retention_pct],
                marker="*",
                s=140,
                color=color,
                edgecolors="black",
                linewidths=0.5,
                zorder=5,
            )
            ax_a.annotate(
                "★",
                (drl_d.retention_pct, drl_n.retention_pct),
                fontsize=9,
                xytext=(sox, soy),
                textcoords="offset points",
                ha="center",
            )

    ax_a.set_xlabel("Return vs original HL v2 nominal — delay_1 (%)")
    ax_a.set_ylabel("Return vs original HL v2 nominal — obs_noise_0.05 (%)")
    ax_a.set_title("Panel A — EMA noise vs delay (α: 1.0 → 0.3)", pad=8)
    ax_a.grid(True, alpha=0.25)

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
                        f"{val:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
        ax_b.set_xticks(x, [e.replace("-v5", "") for e in envs])
        ax_b.set_ylabel("Mean harsh OOD return vs HL v2 nominal (%)")
        ax_b.set_title("Panel B — Blind OOD (seeds 100–109)", pad=8)
        ax_b.set_ylim(0, max(ymax * 1.22, 10.0))
        ax_b.grid(True, axis="y", alpha=0.25)
    else:
        ax_b.axis("off")

    handles_a, labels_a = ax_a.get_legend_handles_labels()
    if handles_a:
        fig.legend(
            handles_a,
            labels_a,
            loc="upper center",
            bbox_to_anchor=(0.28, 0.98),
            ncol=4,
            frameon=False,
            fontsize=8,
            title="EMA trajectories (α 1.0→0.3)",
            title_fontsize=8,
        )
    if blind_summary:
        handles_b, labels_b = ax_b.get_legend_handles_labels()
        fig.legend(
            handles_b,
            labels_b,
            loc="upper center",
            bbox_to_anchor=(0.76, 0.98),
            ncol=2,
            frameon=False,
            fontsize=8,
            title="Panel B policies",
            title_fontsize=8,
        )
    fig.text(
        0.28,
        0.92,
        "★ = Deep RL at (delay_1 %, noise %), both vs original HL v2 blind nominal",
        ha="center",
        fontsize=7,
        color="#444444",
    )

    fig.suptitle("Fig 6 — OOD repair audit (Exp 4)", fontsize=13, y=0.99)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig6_ood_repair.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)