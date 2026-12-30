#!/usr/bin/env python3
"""Publication-grade figures for Exp1 OOD curves and Exp2 ablation heatmaps."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hl_audit.checkpoints import ALL11_ENVS, MVP_ENVS
from hl_audit.compression_mi import MORPHOLOGY_ORDER, PairMetrics
from hl_audit.figure_mi import plot_fig4_compression_mi

OOD_CONDITIONS = ("ood_friction", "ood_mass", "ood_noise", "ood_combined")

NEGATIVE_RETENTION_ENVS = frozenset({"Pusher-v5", "Reacher-v5"})


FIG3_POINTS: list[tuple[str, float | None, str]] = [
    ("friction_scale", 0.25, "Friction 0.25×"),
    ("friction_scale", 2.0, "Friction 2.0×"),
    ("mass_scale", 0.5, "Mass 0.5×"),
    ("mass_scale", 1.5, "Mass 1.5×"),
    ("obs_noise_std", 0.05, "Obs noise 0.05"),
    ("action_delay", 1.0, "Delay 1"),
    ("combined", None, "Combined"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp1-dir", type=Path, required=True, help="Directory with exp1_summary.csv")
    p.add_argument("--exp2-dir", type=Path, required=True, help="Directory with exp2_ablation.csv")
    p.add_argument("--exp3a-dir", type=Path, default=None, help="Directory with exp3a outputs (fig4)")
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ci95(values: list[float]) -> tuple[float, float]:
    if len(values) < 2:
        m = float(np.mean(values))
        return m, m
    m = float(np.mean(values))
    s = float(np.std(values, ddof=1))
    half = 1.96 * s / np.sqrt(len(values))
    return m - half, m + half


def nominal_value(perturb: str) -> float:
    if perturb in ("obs_noise_std", "action_delay"):
        return 0.0
    return 1.0


def _values_equal(a: float, b: float) -> bool:
    return float(a) == float(b)


def retention_ratio_pct(nom: float, ood: float, env: str) -> float | None:
    """Policy retention (%); handles negative-reward envs without inverted ratios."""
    if nom == 0:
        return None
    ratio = 100.0 * float(ood) / float(nom)
    if env in NEGATIVE_RETENTION_ENVS or nom < 0:
        if nom < 0 and ood < 0 and abs(ood) > abs(nom):
            ratio = 100.0 * float(nom) / float(ood)
        return float(np.clip(ratio, 0.0, 200.0))
    return ratio


def _nominal_baseline_file(pol_dir: Path, perturb: str) -> Path | None:
    if perturb == "combined":
        return _find_nominal_episode_file(pol_dir, "friction_scale")
    return _find_nominal_episode_file(pol_dir, perturb)


def _find_nominal_episode_file(pol_dir: Path, perturb: str) -> Path | None:
    """Match ``action_delay=0.jsonl`` as well as ``action_delay=0.0.jsonl``."""
    target = nominal_value(perturb)
    for fp in pol_dir.glob(f"{perturb}=*.jsonl"):
        val_str = fp.stem.split("=", 1)[1]
        if _values_equal(float(val_str), target):
            return fp
    return None


def load_retention_curves(
    episodes_dir: Path, env: str, pol: str, perturb: str
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Per-perturbation value: mean retention % and 95% CI bounds across seeds."""
    pol_dir = episodes_dir / env / pol
    if not pol_dir.is_dir():
        return [], [], [], []
    nom_fp = _nominal_baseline_file(pol_dir, perturb)
    nom_by_seed: dict[int, float] = {}
    if nom_fp is not None:
        with nom_fp.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                nom_by_seed[int(row["seed"])] = float(row["return"])
    xs, ym, ylo, yhi = [], [], [], []
    for fp in sorted(pol_dir.glob(f"{perturb}=*.jsonl")):
        val_str = fp.stem.split("=", 1)[1]
        val = float(val_str)
        if _values_equal(val, nominal_value(perturb)):
            continue
        norms: list[float] = []
        with fp.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                seed = int(row["seed"])
                if seed not in nom_by_seed:
                    continue
                r = retention_ratio_pct(nom_by_seed[seed], float(row["return"]), env)
                if r is not None:
                    norms.append(r)
        if not norms:
            continue
        m = float(np.mean(norms))
        lo, hi = ci95(norms)
        xs.append(val)
        ym.append(m)
        ylo.append(lo)
        yhi.append(hi)
    order = np.argsort(xs)
    xs = [xs[i] for i in order]
    ym = [ym[i] for i in order]
    ylo = [ylo[i] for i in order]
    yhi = [yhi[i] for i in order]
    return xs, ym, ylo, yhi


def _episode_file(pol_dir: Path, perturb: str, value: float | None) -> Path | None:
    if perturb == "combined":
        p = pol_dir / "combined.jsonl"
        return p if p.exists() else None
    for fp in pol_dir.glob(f"{perturb}=*.jsonl"):
        if _values_equal(float(fp.stem.split("=", 1)[1]), float(value)):
            return fp
    return None


def mean_retention(episodes_dir: Path, env: str, pol: str, perturb: str, value: float | None) -> float | None:
    pol_dir = episodes_dir / env / pol
    if not pol_dir.is_dir():
        return None
    nom_fp = _nominal_baseline_file(pol_dir, perturb)
    stress_fp = _episode_file(pol_dir, perturb, value)
    if perturb == "combined" and (stress_fp is None or not stress_fp.exists()):
        stress_fp = pol_dir / "combined.jsonl"
    if nom_fp is None or stress_fp is None or not stress_fp.exists():
        return None
    nom: dict[int, float] = {}
    with nom_fp.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            nom[int(row["seed"])] = float(row["return"])
    norms: list[float] = []
    with stress_fp.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            seed = int(row["seed"])
            if seed in nom:
                r = retention_ratio_pct(nom[seed], float(row["return"]), env)
                if r is not None:
                    norms.append(r)
    return float(np.mean(norms)) if norms else None


def plot_fig3_mujoco11_summary(exp1_dir: Path, out: Path) -> None:
    episodes_dir = exp1_dir / "episodes"
    envs = [e for e in ALL11_ENVS if (episodes_dir / e).exists()]
    if not envs:
        return
    n_pts = len(FIG3_POINTS)
    x = np.arange(len(envs))
    width = 0.18
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), squeeze=False)
    axes_flat = axes.ravel()
    for pi, (perturb, val, title) in enumerate(FIG3_POINTS):
        ax = axes_flat[pi]
        for offset, (pol, color) in enumerate((("hl_v2", "#1f77b4"), ("deep_rl", "#d62728"))):
            rets = []
            for env in envs:
                if perturb == "action_delay" and val == 0.0:
                    rets.append(100.0)
                else:
                    r = mean_retention(episodes_dir, env, pol, perturb, val)
                    rets.append(r if r is not None else np.nan)
            ax.bar(x + (offset - 0.5) * width, rets, width=width, color=color, label=pol, alpha=0.9)
        ax.axhline(100, color="gray", ls=":", lw=0.6)
        ax.set_title(title, fontsize=9)
        ax.set_xticks(x, [e.replace("-v5", "") for e in envs], rotation=55, ha="right", fontsize=7)
        finite = [float(r) for r in rets if r is not None and np.isfinite(r)]
        ymax = max(120.0, (max(finite) * 1.08) if finite else 120.0)
        ax.set_ylim(0, ymax)
        ax.grid(True, axis="y", alpha=0.2)
    axes_flat[-1].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.suptitle(
        "Fig 3 — MuJoCo-11 OOD retention (% of nominal; friction=1.0 baseline for Combined)",
        fontsize=12,
        y=0.995,
    )
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.965), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig3_mujoco11_ood_summary.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_exp1(exp1_dir: Path, out: Path) -> None:
    episodes_dir = exp1_dir / "episodes"
    pert_types = ["friction_scale", "mass_scale", "obs_noise_std", "action_delay"]
    envs = [e for e in ALL11_ENVS if (episodes_dir / e).exists()] or list(MVP_ENVS)
    nrows, ncols = len(envs), len(pert_types)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.2 * nrows), squeeze=False)
    for i, env in enumerate(envs):
        for j, perturb in enumerate(pert_types):
            ax = axes[i][j]
            for pol, color, ls in (("hl_v2", "#1f77b4", "-"), ("deep_rl", "#d62728", "--")):
                xs, ym, ylo, yhi = load_retention_curves(episodes_dir, env, pol, perturb)
                if xs:
                    ax.plot(xs, ym, ls, color=color, label=pol, linewidth=1.8)
                    ax.fill_between(xs, ylo, yhi, color=color, alpha=0.18)
            nv = nominal_value(perturb)
            ax.axhline(100, color="gray", linewidth=0.6, linestyle=":")
            ax.scatter([nv], [100], color="gray", s=12, zorder=0)
            if i == 0:
                ax.set_title(perturb.replace("_", " "))
            if j == 0:
                ax.set_ylabel(f"{env}\n% nominal return")
            ax.set_xlabel("value")
            ax.grid(True, alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Fig 1 — OOD retention by environment (policy-specific nominal, 95% CI)", y=1.04)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig1_ood_cliff.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _expand_limits(lo: float, hi: float, *, frac: float = 0.12) -> tuple[float, float]:
    span = hi - lo
    if span <= 0:
        span = max(abs(hi), 1.0) * 0.25
    pad = span * frac
    return lo - pad, hi + pad


def _scatter_label_offsets(xs: list[float], ys: list[float], frac: float = 0.018) -> list[tuple[float, float]]:
    """Small deterministic offsets when numbered markers would overlap."""
    offsets: list[tuple[float, float]] = []
    xspan = max(xs) - min(xs) if xs else 1.0
    yspan = max(ys) - min(ys) if ys else 1.0
    xspan = xspan if xspan > 0 else 1.0
    yspan = yspan if yspan > 0 else 1.0
    for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
        ox, oy = 0.0, 0.0
        for j in range(i):
            if abs(x - xs[j]) < 0.02 * xspan and abs(y - ys[j]) < 0.02 * yspan:
                oy += frac * yspan * (1 if i % 2 else -1)
                ox += frac * xspan * (0.5 if i % 3 else -0.5)
        offsets.append((ox, oy))
    return offsets


def plot_exp2(exp2_dir: Path, out: Path) -> None:
    rows = load_csv(exp2_dir / "exp2_ablation.csv")
    envs = [e for e in MVP_ENVS if any(r["env"] == e for r in rows)] or sorted({r["env"] for r in rows})

    fig, axes = plt.subplots(1, len(envs), figsize=(5.8 * len(envs), 6.4), squeeze=False)
    for ax, env in zip(axes[0], envs, strict=True):
        sub = [r for r in rows if r["env"] == env and r["condition"] == "nominal"]
        full = next((r for r in sub if r["variant"] == "full"), None)
        full_ret = float(full["mean_return"]) if full else 0.0
        legend_entries: list[str] = []
        xs_all, ys_all = [], []
        xf: float | None = None
        if full is not None:
            xf = float(int(full["gzip_bytes"]))
            xs_all.append(xf)
            ys_all.append(0.0)
            ax.scatter(xf, 0.0, c="black", s=140, marker="*", zorder=5)
        knockouts = [r for r in sorted(sub, key=lambda x: int(x["gzip_bytes"])) if r["variant"] != "full"]
        for idx, r in enumerate(knockouts, start=1):
            name = r["variant"].replace("knockout_", "")
            x = float(int(r["gzip_bytes"]))
            y = float(r["mean_return"]) - full_ret
            xs_all.append(x)
            ys_all.append(y)
            legend_entries.append(f"{idx}: {name}")
        ko_xs = [float(int(r["gzip_bytes"])) for r in knockouts]
        ko_ys = [float(r["mean_return"]) - full_ret for r in knockouts]
        offsets = _scatter_label_offsets(ko_xs, ko_ys)
        for idx, (r, (ox, oy)) in enumerate(zip(knockouts, offsets, strict=True), start=1):
            x = int(r["gzip_bytes"])
            y = float(r["mean_return"]) - full_ret
            ax.scatter(x, y, s=65, zorder=3)
            ax.text(
                x + ox,
                y + oy,
                str(idx),
                fontsize=7,
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
            )
        if xs_all:
            xlo, xhi = _expand_limits(min(xs_all), max(xs_all))
            ylo, yhi = _expand_limits(min(ys_all), max(ys_all))
            ax.set_xlim(xlo, xhi)
            ax.set_ylim(ylo, yhi)
        ax.axhline(0, color="k", linewidth=0.5)
        ax.set_title(env, fontsize=10)
        ax.set_xlabel("specialized gzip_bytes")
        ax.set_ylabel("Δ return vs full (nominal)")
        if legend_entries:
            ax.legend(
                legend_entries,
                fontsize=6,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.22),
                ncol=2,
                frameon=False,
            )
    fig.suptitle("Fig 2 — Ablation Pareto (numbered knockouts; ★ = full policy)", y=0.98)
    fig.subplots_adjust(bottom=0.22, wspace=0.38, top=0.9)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig2_ablation_pareto.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Heatmap: rows = env · block, cols = Nominal Δ, OOD mean Δ (per-condition vs full)
    labels: list[str] = []
    nom_d: list[float] = []
    ood_d: list[float] = []
    for env in envs:
        full_by_cond = {
            r["condition"]: float(r["mean_return"])
            for r in rows
            if r["env"] == env and r["variant"] == "full"
        }
        full_nom = full_by_cond.get("nominal", 0.0)
        knockouts = sorted(
            {r["variant"] for r in rows if r["env"] == env and r["variant"].startswith("knockout_")}
        )
        for var in knockouts:
            block = var.replace("knockout_", "")
            nom_r = next(
                float(r["mean_return"])
                for r in rows
                if r["env"] == env and r["variant"] == var and r["condition"] == "nominal"
            )
            ood_delta = []
            for cond in OOD_CONDITIONS:
                if cond not in full_by_cond:
                    continue
                ko_r = next(
                    (
                        float(r["mean_return"])
                        for r in rows
                        if r["env"] == env and r["variant"] == var and r["condition"] == cond
                    ),
                    None,
                )
                if ko_r is not None:
                    ood_delta.append(ko_r - full_by_cond[cond])
            labels.append(f"{env} · {block}")
            nom_d.append(nom_r - full_nom)
            ood_d.append(float(np.mean(ood_delta)) if ood_delta else float("nan"))

    mat = np.column_stack([nom_d, ood_d])
    row_h = 0.42
    fig_h = max(5.0, row_h * len(labels) + 1.8)
    fig2, ax2 = plt.subplots(figsize=(6.0, fig_h))
    fig2.subplots_adjust(left=0.38, right=0.88, top=0.92, bottom=0.08)
    vmax = np.nanmax(np.abs(mat)) if np.any(np.isfinite(mat)) else 1.0
    im = ax2.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=-vmax, vmax=vmax)
    ax2.set_xticks([0, 1], labels=["Nominal Δ", "OOD mean Δ"], fontsize=9)
    ax2.set_yticks(range(len(labels)), labels=labels, fontsize=8)
    ax2.tick_params(axis="y", pad=4)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isfinite(mat[i, j]):
                continue
            ax2.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=7, color="black")
    ax2.set_title("Fig 2b — Block knockout impact (Δ vs full, matched condition)", fontsize=10)
    fig2.colorbar(im, ax=ax2, label="Δ return", shrink=0.75)
    for ext in ("png", "pdf"):
        fig2.savefig(out / f"fig2_ablation_heatmap.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_exp1(args.exp1_dir, args.output_dir)
    plot_fig3_mujoco11_summary(args.exp1_dir, args.output_dir)
    plot_exp2(args.exp2_dir, args.output_dir)
    if args.exp3a_dir:
        plot_fig4_from_exp3a(args.exp3a_dir, args.output_dir)
    print(json.dumps({"figures": str(args.output_dir)}))


def plot_fig4_from_exp3a(exp3a_dir: Path, out: Path) -> None:
    from dataclasses import fields

    from hl_audit.compression_mi import ncd

    path = exp3a_dir / "exp3a_compression_matrix.json"
    if not path.exists():
        return
    raw = json.loads(path.read_text(encoding="utf-8"))
    valid = {f.name for f in fields(PairMetrics)}
    rows: list[dict] = []
    for row in raw:
        d = {k: v for k, v in row.items() if k in valid}
        if "ncd_gzip_alpha" not in d and all(k in d for k in ("c_a_gzip_alpha", "c_b_gzip_alpha", "c_joint_gzip_alpha")):
            d["ncd_gzip_alpha"] = ncd(d["c_a_gzip_alpha"], d["c_b_gzip_alpha"], d["c_joint_gzip_alpha"])
        for name in ("ncd_gzip_alpha", "ncd_lzma", "ncd_lzma_alpha", "mi_lzma"):
            if name not in d:
                d[name] = float("nan")
        rows.append(d)
    pairs = [PairMetrics(**row) for row in rows]
    order = list(MORPHOLOGY_ORDER)
    plot_fig4_compression_mi(order, pairs, out)


if __name__ == "__main__":
    main()