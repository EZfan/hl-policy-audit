#!/usr/bin/env python3
"""Track 2 Level 3B: empirical algorithmic MI via joint LLM solver synthesis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hl_audit.io import write_csv, write_json
from hl_audit.joint_synthesis import (
    OpenAICompatibleClient,
    default_task_pairs,
    pair_result_to_dict,
    plot_fig5_joint_mi,
    synthesize_task_pair,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1214")
    p.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    p.add_argument("--api-base", default=None)
    p.add_argument("--max-iters", type=int, default=12)
    p.add_argument("--min-iters", type=int, default=3)
    p.add_argument("--pair", default=None, help="Run a single pair id (default: all 3)")
    p.add_argument("--restarts", type=int, default=1, help="Independent synthesis restarts per solver (pick shortest dev-passing)")
    p.add_argument(
        "--enable-reasoning",
        action="store_true",
        help="OpenRouter reasoning effort=low with max_tokens=2400 (default: reasoning off, max_tokens=900)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    client = OpenAICompatibleClient(
        model=args.model,
        api_key_env=args.api_key_env,
        api_base=args.api_base,
        enable_reasoning=args.enable_reasoning,
    )
    pairs = default_task_pairs()
    if args.pair:
        pairs = [t for t in pairs if t[0] == args.pair]
        if not pairs:
            raise SystemExit(f"Unknown pair id: {args.pair}")

    results = []
    for pair_id, task_a, task_b, thresholds in pairs:
        print(f"Synthesizing pair {pair_id}...", flush=True)
        res = synthesize_task_pair(
            client,
            pair_id,
            task_a,
            task_b,
            thresholds,
            max_iters=args.max_iters,
            min_iters=args.min_iters,
            restarts=args.restarts,
        )
        results.append(res)
        (args.output_dir / f"{pair_id}_solver_A.py").write_text(res.solver_a.code, encoding="utf-8")
        (args.output_dir / f"{pair_id}_solver_B.py").write_text(res.solver_b.code, encoding="utf-8")
        (args.output_dir / f"{pair_id}_solver_AB.py").write_text(res.solver_joint.code, encoding="utf-8")

    payload = [pair_result_to_dict(r) for r in results]
    write_json(args.output_dir / "exp3b_results.json", payload)
    rows = [
        {
            "pair_id": r.pair_id,
            "task_a": r.task_a,
            "task_b": r.task_b,
            "solver_a_gzip": None
            if r.solver_a.complexity is None
            else r.solver_a.complexity.gzip_bytes,
            "solver_b_gzip": None
            if r.solver_b.complexity is None
            else r.solver_b.complexity.gzip_bytes,
            "solver_joint_gzip": None
            if r.solver_joint.complexity is None
            else r.solver_joint.complexity.gzip_bytes,
            "i_emp_gzip": r.i_emp_gzip,
            "normalized_mi": r.normalized_mi,
            "solver_a_passed": r.solver_a.passed,
            "solver_b_passed": r.solver_b.passed,
            "solver_joint_passed": r.solver_joint.passed,
            "solver_a_dev_passed": r.solver_a.dev_passed,
            "solver_b_dev_passed": r.solver_b.dev_passed,
            "solver_joint_dev_passed": r.solver_joint.dev_passed,
            "solver_a_heldout_mean": r.solver_a.heldout_mean,
            "solver_b_heldout_mean": r.solver_b.heldout_mean,
            "solver_joint_heldout_mean": r.solver_joint.heldout_mean,
            "solver_a_heldout_passed": r.solver_a.heldout_passed,
            "solver_b_heldout_passed": r.solver_b.heldout_passed,
            "solver_joint_heldout_passed": r.solver_joint.heldout_passed,
        }
        for r in results
    ]
    write_csv(
        args.output_dir / "exp3b_summary.csv",
        list(rows[0].keys()) if rows else [],
        rows,
    )
    plot_fig5_joint_mi(results, args.output_dir)
    print(json.dumps({"pairs": len(results), "summary": rows}, indent=2))


if __name__ == "__main__":
    main()