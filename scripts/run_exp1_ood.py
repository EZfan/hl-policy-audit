#!/usr/bin/env python3
"""Experiment 1: OOD generalization cliff across perturbation sweeps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hl_audit.baselines import HLV2Policy, DeepRLPolicy
from hl_audit.checkpoints import MVP_ENVS, resolve_envs
from hl_audit.io import append_jsonl, write_csv, write_json
from hl_audit.perturbations import DEFAULT_SWEEPS, wrap_env
from hl_audit.rollout import make_env, run_episode


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--envs", nargs="+", default=["mvp3"], help="mvp3 | all11 | explicit env ids")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument(
        "--perturbations",
        nargs="+",
        default=["friction_scale", "mass_scale", "obs_noise_std", "action_delay", "combined"],
    )
    p.add_argument("--policies", nargs="+", default=["hl_v2", "deep_rl"])
    return p.parse_args()


def policy_for(kind: str, env_id: str):
    if kind in ("hl_v2", "hl"):
        inner = HLV2Policy(env_id)

        class _Wrap:
            def __call__(self, obs, step):
                return inner(obs, step)

        return _Wrap()
    if kind in ("deep_rl", "drl"):
        inner = DeepRLPolicy(env_id)

        class _Wrap:
            def __call__(self, obs, step):
                return inner(obs, step)

        return _Wrap()
    raise ValueError(kind)


def main() -> None:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []

    env_ids = resolve_envs(args.envs)
    for env_id in env_ids:
        for pol_kind in args.policies:
            policy = policy_for(pol_kind, env_id)
            for perturb in args.perturbations:
                if perturb == "combined":
                    values = [None]
                else:
                    values = DEFAULT_SWEEPS[perturb]
                for val in values:
                    tag = perturb if perturb == "combined" else f"{perturb}={val}"
                    jsonl_path = out / "episodes" / env_id / pol_kind / f"{tag}.jsonl"
                    returns: list[float] = []
                    for seed in args.seeds:
                        env = make_env(env_id)
                        try:
                            if perturb == "combined":
                                env = wrap_env(env, "combined", rng_seed=seed)
                                row_val = "combined"
                            else:
                                env = wrap_env(env, perturb, value=val, rng_seed=seed)
                                row_val = val
                            ep = run_episode(env, policy, seed=seed, max_steps=args.max_steps)
                            returns.append(ep.return_)
                            append_jsonl(
                                jsonl_path,
                                {
                                    "env": env_id,
                                    "policy": pol_kind,
                                    "perturbation": perturb,
                                    "value": row_val,
                                    "seed": seed,
                                    "return": ep.return_,
                                    "length": ep.length,
                                },
                            )
                        finally:
                            env.close()
                    mean_ret = float(sum(returns) / len(returns))
                    summary_rows.append(
                        {
                            "env": env_id,
                            "policy": pol_kind,
                            "perturbation": perturb,
                            "value": row_val,
                            "mean_return": mean_ret,
                            "n_seeds": len(returns),
                        }
                    )

    write_csv(
        out / "exp1_summary.csv",
        ["env", "policy", "perturbation", "value", "mean_return", "n_seeds"],
        summary_rows,
    )
    write_json(out / "exp1_summary.json", summary_rows)
    print(json.dumps({"output_dir": str(out), "rows": len(summary_rows)}))


if __name__ == "__main__":
    main()