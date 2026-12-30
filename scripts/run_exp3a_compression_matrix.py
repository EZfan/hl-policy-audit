#!/usr/bin/env python3
"""Track 2 Level 3A: 11×11 HL policy compression / algorithmic MI matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hl_audit.compression_mi import MORPHOLOGY_ORDER, compute_matrix
from hl_audit.io import write_csv, write_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--with-lzma",
        action="store_true",
        help="Also compute LZMA joint MI (slower; gzip+zlib always computed)",
    )
    return p.parse_args()


def plot_heatmap(order: list[str], matrix: np.ndarray, out: Path) -> None:
    short = [e.replace("-v5", "") for e in order]
    fig, ax = plt.subplots(figsize=(10, 9))
    fig.subplots_adjust(left=0.22, bottom=0.12, right=0.92, top=0.95)
    im = ax.imshow(matrix, cmap="magma")
    ax.set_xticks(range(len(order)), short, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(order)), short, fontsize=8)
    ax.set_title("Fig 4 — Algorithmic mutual information I(A;B) gzip (alpha-renamed sources)")
    fig.colorbar(im, ax=ax, label="MI (bytes)", shrink=0.8)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig4_compression_mi_matrix.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    order = list(MORPHOLOGY_ORDER)
    pairs = compute_matrix(order)
    rows = [p.__dict__ for p in pairs]
    write_json(args.output_dir / "exp3a_compression_matrix.json", rows)
    write_csv(args.output_dir / "exp3a_compression_matrix.csv", list(rows[0].keys()), rows)

    n = len(order)
    idx = {e: i for i, e in enumerate(order)}
    mat = np.zeros((n, n))
    for p in pairs:
        mat[idx[p.env_a], idx[p.env_b]] = p.mi_gzip_alpha

    plot_heatmap(order, mat, args.output_dir)
    top = sorted(pairs, key=lambda p: p.mi_gzip_alpha, reverse=True)
    top3 = [(p.env_a, p.env_b, p.mi_gzip_alpha) for p in top[:3]]
    low3 = [(p.env_a, p.env_b, p.mi_gzip_alpha) for p in sorted(pairs, key=lambda p: p.mi_gzip_alpha)[:3]]
    print(json.dumps({"pairs": len(pairs), "top3_mi": top3, "low3_mi": low3}))


if __name__ == "__main__":
    main()