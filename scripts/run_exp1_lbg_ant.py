#!/usr/bin/env python3
"""Ant-v5: HL v2 vs HL v1 (rhythmic / MPC) vs Minari SAC across OOD shifts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hl_audit.baselines import HLV2Policy, DeepRLPolicy, load_lbg_mpc_ant, load_lbg_rhythmic_ant
from hl_audit.io import write_csv, write_json
from hl_audit.perturbations import CombinedOODWrapper, stack_perturbations
from hl_audit.rollout import make_env, run_episode

LBG_CONDITIONS: dict[str, dict[str, float]] = {
    "nominal": {"friction_scale": 1.0, "mass_scale": 1.0, "obs_noise_std": 0.0},
    "friction_0.25": {"friction_scale": 0.25, "mass_scale": 1.0},
    "friction_2.0": {"friction_scale": 2.0, "mass_scale": 1.0},
    "mass_0.5": {"friction_scale": 1.0, "mass_scale": 0.5},
    "mass_1.5": {"friction_scale": 1.0, "mass_scale": 1.5},
    "obs_noise_0.05": {"friction_scale": 1.0, "mass_scale": 1.0, "obs_noise_std": 0.05},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--lbg-dir", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(3)))
    p.add_argument("--mpc-seeds", type=int, nargs="+", default=None)
    p.add_argument("--max-steps", type=int, default=1000)
    return p.parse_args()


def build_env(condition: str, seed: int):
    if condition == "combined":
        return CombinedOODWrapper(make_env("Ant-v5"), rng_seed=seed)
    return stack_perturbations(make_env("Ant-v5"), LBG_CONDITIONS[condition], rng_seed=seed)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lbg_dir = str(args.lbg_dir)
    mpc_seeds = args.mpc_seeds or args.seeds

    policies: dict[str, object] = {
        "hl_v2": HLV2Policy("Ant-v5"),
        "hl_v1_rhythmic": load_lbg_rhythmic_ant(lbg_dir),
        "hl_v1_mpc": load_lbg_mpc_ant(lbg_dir),
        "deep_rl": DeepRLPolicy("Ant-v5"),
    }

    rows: list[dict] = []
    conditions = list(LBG_CONDITIONS.keys()) + ["combined"]
    for cond_name in conditions:
        for pol_name, policy in policies.items():
            seeds = mpc_seeds if pol_name == "hl_v1_mpc" else args.seeds
            for seed in seeds:
                env = build_env(cond_name, seed)
                try:
                    ep = run_episode(env, policy, seed=seed, max_steps=args.max_steps)
                    rows.append(
                        {
                            "condition": cond_name,
                            "policy": pol_name,
                            "seed": seed,
                            "return": ep.return_,
                            "length": ep.length,
                        }
                    )
                finally:
                    env.close()

    write_csv(
        args.output_dir / "exp1_lbg_ant.csv",
        ["condition", "policy", "seed", "return", "length"],
        rows,
    )
    write_json(args.output_dir / "exp1_lbg_ant.json", rows)
    print(json.dumps({"output_dir": str(args.output_dir), "rows": len(rows)}))


if __name__ == "__main__":
    main()