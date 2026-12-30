#!/usr/bin/env python3
"""Track 2 Level 3A: 11×11 HL policy compression / algorithmic MI matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hl_audit.compression_mi import MORPHOLOGY_ORDER, compute_matrix
from hl_audit.figure_mi import plot_fig4_compression_mi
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


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    order = list(MORPHOLOGY_ORDER)
    pairs = compute_matrix(order, with_lzma=args.with_lzma)
    rows = [p.__dict__ for p in pairs]
    write_json(args.output_dir / "exp3a_compression_matrix.json", rows)
    write_csv(args.output_dir / "exp3a_compression_matrix.csv", list(rows[0].keys()), rows)

    plot_fig4_compression_mi(order, pairs, args.output_dir)
    top = sorted(pairs, key=lambda p: p.mi_gzip_alpha, reverse=True)
    top3 = [(p.env_a, p.env_b, p.mi_gzip_alpha) for p in top[:3]]
    low3 = [(p.env_a, p.env_b, p.mi_gzip_alpha) for p in sorted(pairs, key=lambda p: p.mi_gzip_alpha)[:3]]
    print(json.dumps({"pairs": len(pairs), "top3_mi": top3, "low3_mi": low3}))


if __name__ == "__main__":
    main()