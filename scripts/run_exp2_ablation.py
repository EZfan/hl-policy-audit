#!/usr/bin/env python3
"""Experiment 2: causal block ablation + complexity on nominal and OOD stress sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hl_audit.ablations import ablation_variants, make_ablated_policy, measure_complexity
from hl_audit.checkpoints import MVP_ENVS
from hl_audit.io import write_csv, write_json
from hl_audit.perturbations import EXP2_CONDITIONS, stack_perturbations
from hl_audit.rollout import make_env, run_episode


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--envs", nargs="+", default=list(MVP_ENVS))
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument(
        "--conditions",
        nargs="+",
        default=list(EXP2_CONDITIONS.keys()),
    )
    return p.parse_args()


class BatchPolicy:
    """Adapt batch HL policy to single-env rollout API."""

    def __init__(self, inner) -> None:
        self._inner = inner

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        batch = np.asarray(obs, dtype=np.float64).reshape(1, -1)
        out = self._inner(batch, step)
        return np.asarray(out[0], dtype=np.float64)


def main() -> None:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for env_id in args.envs:
        if env_id not in MVP_ENVS:
            continue
        for variant_name, disabled in ablation_variants(env_id):
            policy_obj = make_ablated_policy(env_id, disabled)
            policy = BatchPolicy(policy_obj)
            stats = measure_complexity(policy_obj, tuple(sorted(disabled)))
            for cond_name in args.conditions:
                cfg = EXP2_CONDITIONS[cond_name]
                returns = []
                for seed in args.seeds:
                    env = make_env(env_id)
                    try:
                        env = stack_perturbations(env, cfg, rng_seed=seed)
                        ep = run_episode(env, policy, seed=seed, max_steps=args.max_steps)
                        returns.append(ep.return_)
                    finally:
                        env.close()
                mean_ret = float(np.mean(returns))
                rows.append(
                    {
                        "env": env_id,
                        "variant": variant_name,
                        "disabled_blocks": "|".join(sorted(disabled)),
                        "condition": cond_name,
                        "mean_return": mean_ret,
                        "n_seeds": len(returns),
                        "source_bytes": stats.source_bytes,
                        "gzip_bytes": stats.gzip_bytes,
                        "ast_nodes": stats.ast_nodes,
                    }
                )

    write_csv(
        out / "exp2_ablation.csv",
        [
            "env",
            "variant",
            "disabled_blocks",
            "condition",
            "mean_return",
            "n_seeds",
            "source_bytes",
            "gzip_bytes",
            "ast_nodes",
        ],
        rows,
    )
    write_json(out / "exp2_ablation.json", rows)
    print(json.dumps({"output_dir": str(out), "rows": len(rows)}))


if __name__ == "__main__":
    main()