"""Fig 4 — compression MI matrix plotting (off-diagonal scaled, diagonal masked)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hl_audit.compression_mi import PairMetrics


def _matrix_from_pairs(order: list[str], pairs: list[PairMetrics], field_mi: str, field_ncd: str) -> tuple[np.ndarray, np.ndarray]:
    n = len(order)
    idx = {e: i for i, e in enumerate(order)}
    mi = np.zeros((n, n))
    ncd = np.zeros((n, n))
    for p in pairs:
        i, j = idx[p.env_a], idx[p.env_b]
        mi[i, j] = getattr(p, field_mi)
        ncd[i, j] = getattr(p, field_ncd)
    return mi, ncd


def _annotate_matrix(ax: plt.Axes, mat: np.ndarray, *, fmt: str, diag_mask: np.ndarray, vmax: float) -> None:
    n = mat.shape[0]
    for i in range(n):
        for j in range(n):
            if diag_mask[i, j]:
                continue
            val = mat[i, j]
            if not np.isfinite(val):
                continue
            txt = fmt.format(int(round(val))) if "d" in fmt else fmt.format(val)
            color = "white" if val > 0.55 * vmax else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color=color)


def plot_fig4_compression_mi(
    order: list[str],
    pairs: list[PairMetrics],
    out: Path,
    *,
    mi_field: str = "mi_gzip_alpha",
    ncd_field: str = "ncd_gzip_alpha",
) -> None:
    short = [e.replace("-v5", "") for e in order]
    mi_mat, ncd_mat = _matrix_from_pairs(order, pairs, mi_field, ncd_field)
    n = len(order)
    diag = np.eye(n, dtype=bool)
    mi_off = mi_mat.copy()
    mi_off[diag] = np.nan
    vmax_mi = float(np.nanmax(mi_off))
    vmin_mi = float(np.nanmin(mi_off))
    ncd_off = ncd_mat.copy()
    ncd_off[diag] = np.nan
    vmax_ncd = float(np.nanmax(ncd_off))
    vmin_ncd = float(np.nanmin(ncd_off))

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8))
    fig.subplots_adjust(left=0.08, right=0.94, top=0.88, bottom=0.14, wspace=0.28)

    mi_plot = np.ma.array(mi_mat, mask=diag)
    im0 = axes[0].imshow(mi_plot, cmap="magma", vmin=vmin_mi, vmax=vmax_mi)
    axes[0].set_title("Off-diagonal MI (bytes)", fontsize=11, pad=12)
    for i in range(n):
        axes[0].add_patch(
            plt.Rectangle((i - 0.5, i - 0.5), 1, 1, facecolor="#bdbdbd", edgecolor="white", linewidth=0.8)
        )
    _annotate_matrix(axes[0], mi_mat, fmt="{:d}", diag_mask=diag, vmax=vmax_mi)
    axes[0].set_xticks(range(n), short, rotation=45, ha="right", fontsize=8)
    axes[0].set_yticks(range(n), short, fontsize=8)
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    cb0.set_label("MI (bytes)", fontsize=9)

    ncd_plot = np.ma.array(ncd_mat, mask=diag)
    im1 = axes[1].imshow(ncd_plot, cmap="viridis_r", vmin=vmin_ncd, vmax=vmax_ncd)
    axes[1].set_title("NCD (lower = more similar)", fontsize=11, pad=12)
    for i in range(n):
        axes[1].add_patch(
            plt.Rectangle((i - 0.5, i - 0.5), 1, 1, facecolor="#bdbdbd", edgecolor="white", linewidth=0.8)
        )
    _annotate_matrix(axes[1], ncd_mat, fmt="{:.3f}", diag_mask=diag, vmax=vmax_ncd)
    axes[1].set_xticks(range(n), short, rotation=45, ha="right", fontsize=8)
    axes[1].set_yticks(range(n), short, fontsize=8)
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cb1.set_label("NCD", fontsize=9)

    fig.suptitle("Fig 4 — Algorithmic MI / NCD (alpha-renamed HL policies)", fontsize=13, y=0.98)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig4_compression_mi_matrix.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)