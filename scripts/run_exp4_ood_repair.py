#!/usr/bin/env python3
"""Experiment 4: blind patch verification, EMA Pareto, OOD-aware HL refinement."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from hl_audit.figure_ood_repair import plot_fig6_ood_repair
from hl_audit.io import write_csv, write_json
from hl_audit.joint_synthesis import OpenAICompatibleClient
from hl_audit.ood_repair import (
    BLIND_SEEDS,
    EXP4B_TEST_CONDITIONS,
    MAX_STEPS_4A,
    compile_refined_hl,
    deep_rl,
    ema_rows_from_json,
    hl_original,
    mean_retention_matrix,
    policy_4a_repair,
    refine_hl_policy,
    run_ema_sweep,
    run_patch_pruning,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--run-4a", action="store_true")
    p.add_argument("--run-4b", action="store_true")
    p.add_argument("--envs", nargs="+", default=["Ant-v5", "Walker2d-v5"])
    p.add_argument("--iterations", type=int, default=8)
    p.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1214")
    p.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    p.add_argument("--api-base", default=None)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS_4A)
    p.add_argument(
        "--replot-only",
        action="store_true",
        help="Rebuild fig6 from exp4a_results.json and exp4b_blind_retention.json (no rollouts)",
    )
    return p.parse_args()


def _rows_patch(rows) -> list[dict]:
    return [asdict(r) for r in rows]


def _rows_ema(rows) -> list[dict]:
    return [asdict(r) for r in rows]


def blind_compare(
    envs: list[str],
    ema_rows,
    refine_by_env: dict,
    *,
    max_steps: int,
    include_4b: bool,
) -> list[dict]:
    summary = []
    for env_id in envs:
        orig = hl_original(env_id)
        _name_4a, pol_4a = policy_4a_repair(env_id, ema_rows)
        pol_4b = None
        if include_4b and env_id in refine_by_env:
            rr = refine_by_env[env_id]
            pol_4b = hl_original(env_id) if rr.kept_original else compile_refined_hl(rr.code, env_id)
        drl = deep_rl(env_id)
        row = {"env": env_id}
        row["original_mean_retention_pct"] = mean_retention_matrix(
            env_id, orig, EXP4B_TEST_CONDITIONS, BLIND_SEEDS, max_steps=max_steps
        )
        row["repair_4a_mean_retention_pct"] = mean_retention_matrix(
            env_id, pol_4a, EXP4B_TEST_CONDITIONS, BLIND_SEEDS, max_steps=max_steps
        )
        if pol_4b is not None:
            row["repair_4b_mean_retention_pct"] = mean_retention_matrix(
                env_id, pol_4b, EXP4B_TEST_CONDITIONS, BLIND_SEEDS, max_steps=max_steps
            )
        row["deep_rl_mean_retention_pct"] = mean_retention_matrix(
            env_id, drl, EXP4B_TEST_CONDITIONS, BLIND_SEEDS, max_steps=max_steps
        )
        summary.append(row)
    return summary


def _replot_fig6(args: argparse.Namespace) -> None:
    exp4a_path = args.output_dir / "exp4a_results.json"
    if not exp4a_path.is_file():
        raise SystemExit(f"Missing {exp4a_path} for --replot-only")
    payload = json.loads(exp4a_path.read_text(encoding="utf-8"))
    ema_rows = ema_rows_from_json(payload)
    blind_path = args.output_dir / "exp4b_blind_retention.json"
    blind = json.loads(blind_path.read_text(encoding="utf-8")) if blind_path.is_file() else []
    include_4b = any("repair_4b_mean_retention_pct" in row for row in blind)
    plot_fig6_ood_repair(ema_rows, blind, args.output_dir, include_4b=include_4b)
    print(json.dumps({"replot": str(args.output_dir), "ema_rows": len(ema_rows), "blind_envs": len(blind)}, indent=2))


def main() -> None:
    args = parse_args()
    if args.replot_only:
        _replot_fig6(args)
        return
    if not args.run_4a and not args.run_4b:
        raise SystemExit("Pass --run-4a and/or --run-4b, or --replot-only")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ema_rows = []
    refine_by_env = {}

    if args.run_4a:
        patch = run_patch_pruning(seeds=BLIND_SEEDS, max_steps=args.max_steps)
        write_json(args.output_dir / "exp4a_patch_prune.json", _rows_patch(patch))
        write_csv(
            args.output_dir / "exp4a_patch_prune.csv",
            list(_rows_patch(patch)[0].keys()) if patch else [],
            _rows_patch(patch),
        )
        ema_rows = run_ema_sweep(seeds=BLIND_SEEDS, max_steps=args.max_steps)
        write_json(args.output_dir / "exp4a_results.json", {"patch_prune": _rows_patch(patch), "ema": _rows_ema(ema_rows)})
        write_csv(
            args.output_dir / "exp4a_summary.csv",
            list(_rows_ema(ema_rows)[0].keys()) if ema_rows else [],
            _rows_ema(ema_rows),
        )

    if args.run_4b:
        client = OpenAICompatibleClient(
            model=args.model,
            api_key_env=args.api_key_env,
            api_base=args.api_base,
            enable_reasoning=False,
            max_tokens=3000,
        )
        results_4b = []
        for env_id in args.envs:
            print(f"4B refine {env_id}...", flush=True)
            rr = refine_hl_policy(client, env_id, iterations=args.iterations, max_steps=args.max_steps)
            refine_by_env[env_id] = rr
            (args.output_dir / f"exp4b_{env_id}_refined.py").write_text(rr.code, encoding="utf-8")
            results_4b.append(
                {
                    "env": env_id,
                    "kept_original": rr.kept_original,
                    "train_scores": rr.train_scores,
                    "original_train_scores": rr.original_train_scores,
                    "original_train_mean": rr.original_train_mean,
                    "test_scores": rr.test_scores,
                    "iterations": [
                        {
                            "iteration": it.iteration,
                            "duplicate": it.duplicate,
                            "mean_train": it.mean_train,
                            "valid": it.valid,
                            "per_condition": it.per_condition,
                        }
                        for it in rr.iterations
                    ],
                }
            )
        write_json(args.output_dir / "exp4b_results.json", results_4b)
        flat = []
        for r in results_4b:
            for split, scores in (("train", r["train_scores"]), ("test", r["test_scores"])):
                for cond, val in scores.items():
                    flat.append({"env": r["env"], "split": split, "condition": cond, "mean_return": val})
        write_csv(
            args.output_dir / "exp4b_summary.csv",
            ["env", "split", "condition", "mean_return"],
            flat,
        )

    if args.run_4a or (args.run_4b and ema_rows == [] and (args.output_dir / "exp4a_results.json").exists()):
        if not ema_rows:
            payload = json.loads((args.output_dir / "exp4a_results.json").read_text(encoding="utf-8"))
            from hl_audit.ood_repair import EMARow

            ema_rows = [EMARow(**row) for row in payload.get("ema", [])]

    if ema_rows:
        blind = blind_compare(
            args.envs if args.run_4b else ["Ant-v5", "Walker2d-v5"],
            ema_rows,
            refine_by_env,
            max_steps=args.max_steps,
            include_4b=bool(refine_by_env),
        )
        write_json(args.output_dir / "exp4b_blind_retention.json", blind)
        plot_fig6_ood_repair(ema_rows, blind, args.output_dir, include_4b=bool(refine_by_env))
    elif args.run_4a:
        plot_fig6_ood_repair(ema_rows, [], args.output_dir, include_4b=False)

    print(json.dumps({"output": str(args.output_dir), "4a": args.run_4a, "4b": args.run_4b}, indent=2))


if __name__ == "__main__":
    main()