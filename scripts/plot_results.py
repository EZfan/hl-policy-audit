#!/usr/bin/env python3
"""Publication-grade figures for Exp1 OOD curves and Exp2 ablation heatmaps."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp1-dir", type=Path, required=True, help="Directory with exp1_summary.csv")
    p.add_argument("--exp2-dir", type=Path, required=True, help="Directory with exp2_ablation.csv")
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


def plot_exp1(exp1_dir: Path, out: Path) -> None:
    summary = load_csv(exp1_dir / "exp1_summary.csv")
    # Recompute seed-level retention from jsonl if present
    episodes_dir = exp1_dir / "episodes"
    pert_types = ["friction_scale", "mass_scale", "obs_noise_std", "action_delay"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=False)
    axes = axes.ravel()
    for ax, perturb in zip(axes, pert_types, strict=True):
        for pol, color, ls in (("hl_v2", "#1f77b4", "-"), ("deep_rl", "#d62728", "--")):
            by_val: dict[float, list[float]] = defaultdict(list)
            nom_by_seed: dict[int, float] = {}
            for env_dir in episodes_dir.glob("*") if episodes_dir.exists() else []:
                for fp in (env_dir / pol).glob(f"{perturb}=*"):
                    val_str = fp.name.split("=", 1)[1].removesuffix(".jsonl")
                    val = float(val_str)
                    if fp.exists():
                        with fp.open() as f:
                            for line in f:
                                row = json.loads(line)
                                by_val[val].append(row["return"])
                nom_fp = env_dir / pol / f"{perturb}=1.0.jsonl"
                if perturb == "obs_noise_std":
                    nom_fp = env_dir / pol / f"{perturb}=0.0.jsonl"
                if nom_fp.exists():
                    with nom_fp.open() as f:
                        for line in f:
                            row = json.loads(line)
                            nom_by_seed[row["seed"]] = row["return"]
            xs, ym, ylo, yhi = [], [], [], []
            default_nom = float(np.mean(list(nom_by_seed.values()))) if nom_by_seed else 1.0
            for val in sorted(by_val):
                rets = by_val[val]
                nom = default_nom if default_nom else 1.0
                norm = [100.0 * r / nom for r in rets]
                m = float(np.mean(norm))
                lo, hi = ci95(norm)
                xs.append(val)
                ym.append(m)
                ylo.append(lo)
                yhi.append(hi)
            if xs:
                ax.plot(xs, ym, ls, color=color, label=f"{pol} % nominal", linewidth=2)
                ax.fill_between(xs, ylo, yhi, color=color, alpha=0.15)
        ax.set_title(perturb.replace("_", " "))
        ax.set_xlabel("perturbation value")
        ax.set_ylabel("% of nominal return")
        ax.grid(True, alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.suptitle("Fig 1 — OOD Generalization Cliff (retention %, pooled envs)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig1_ood_cliff.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_exp2(exp2_dir: Path, out: Path) -> None:
    rows = load_csv(exp2_dir / "exp2_ablation.csv")
    envs = sorted({r["env"] for r in rows})
    fig, axes = plt.subplots(1, len(envs), figsize=(4 * len(envs), 5), squeeze=False)
    for ax, env in zip(axes[0], envs, strict=True):
        sub = [r for r in rows if r["env"] == env and r["condition"] == "nominal"]
        if not sub:
            continue
        full = next((r for r in sub if r["variant"] == "full"), None)
        full_ret = float(full["mean_return"]) if full else 1.0
        xs, ys, labels = [], [], []
        for r in sorted(sub, key=lambda x: int(x["gzip_bytes"])):
            if r["variant"] == "full":
                continue
            xs.append(int(r["gzip_bytes"]))
            ys.append(float(r["mean_return"]) - full_ret)
            labels.append(r["variant"].replace("knockout_", ""))
        ax.scatter(xs, ys, c=np.linspace(0.2, 0.9, len(xs)), cmap="viridis", s=80)
        for x, y, lb in zip(xs, ys, labels, strict=True):
            ax.annotate(lb, (x, y), fontsize=7, alpha=0.8)
        ax.axhline(0, color="k", linewidth=0.5)
        ax.set_title(env)
        ax.set_xlabel("gzip policy bytes")
        ax.set_ylabel("Δ return vs full (nominal)")
    fig.suptitle("Fig 2 — Ablation Pareto (complexity vs nominal performance)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig2_ablation_pareto.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Heatmap: knockout blocks × OOD conditions
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    conds = ["nominal", "ood_friction", "ood_mass", "ood_noise", "ood_combined"]
    variants = sorted({r["variant"] for r in rows if r["variant"].startswith("knockout_")})
    mat = np.full((len(variants), len(conds)), np.nan)
    for i, var in enumerate(variants):
        for j, cond in enumerate(conds):
            hit = [r for r in rows if r["variant"] == var and r["condition"] == cond]
            if hit:
                mat[i, j] = float(hit[0]["mean_return"])
    im = ax2.imshow(mat, aspect="auto", cmap="RdYlGn")
    ax2.set_xticks(range(len(conds)), labels=conds, rotation=30, ha="right")
    ax2.set_yticks(range(len(variants)), labels=[v.replace("knockout_", "") for v in variants])
    ax2.set_title("Fig 2b — Mean return by block knockout")
    fig2.colorbar(im, ax=ax2, label="mean return")
    fig2.tight_layout()
    for ext in ("png", "pdf"):
        fig2.savefig(out / f"fig2_ablation_heatmap.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_exp1(args.exp1_dir, args.output_dir)
    plot_exp2(args.exp2_dir, args.output_dir)
    print(json.dumps({"figures": str(args.output_dir)}))


if __name__ == "__main__":
    main()