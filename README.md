# HL Policy Audit (`hl_audit`)

Reproducible MuJoCo **Gymnasium v5** evaluation suite comparing **Heuristic Learning (HL) v2** programmatic policies from [envpool](https://github.com/sail-sg/envpool) against **aligned Deep RL** checkpoints pinned to [Minari / `mujoco11.csv`](https://github.com/Trinkle23897/beating-neural-nets/blob/main/results/mujoco11.csv).

**MVP environments:** `HalfCheetah-v5`, `Ant-v5`, `Walker2d-v5`

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
# Linux headless: envpool import needs EGL/OpenGL userspace libs
sudo apt-get install -y libegl1 libopengl0
```

Pinned runtime versions are declared in `pyproject.toml` (`gymnasium[mujoco]==1.2.3`, `mujoco==3.6.0`, `envpool==1.4.0`, `stable-baselines3==2.9.2`, `sb3-contrib==2.9.2`, `numpy==2.2.6`).

## Pinned Deep RL checkpoints (HF)

| Environment | Minari repo | Zip filename (exact case) |
|-------------|-------------|---------------------------|
| Ant-v5 | `farama-minari/Ant-v5-SAC-medium` | `ant-v5-SAC-medium.zip` |
| HalfCheetah-v5 | `farama-minari/HalfCheetah-v5-TQC-expert` | `halfcheetah-v5-TQC-expert.zip` |
| Walker2d-v5 | `farama-minari/Walker2d-v5-SAC-expert` | `walker2d-v5-SAC-expert.zip` |

Duplicate lower-case zips exist for Ant/Walker2d; we pin the capital-`SAC` names verified via the HF repo tree API.

## Quickstart

```bash
# Experiment 1 — OOD perturbation sweeps
python scripts/run_exp1_ood.py --output-dir results/exp1 --seeds 0 1 2 --max-steps 1000

# Experiment 2 — HL v2 block ablations (+ complexity stats)
python scripts/run_exp2_ablation.py --output-dir results/exp2 --seeds 0 1 2

# Figures
python scripts/plot_results.py --exp1-dir results/exp1 --exp2-dir results/exp2 --output-dir results/figures

pytest -q
```

Optional HL v1 (`learning-beyond-gradients`) adapters are available via `--lbg-dir /path/to/repo` on `hl_audit.baselines.build_policy` (Ant only).

## Module map

| Module | Role |
|--------|------|
| `hl_audit/baselines.py` | HL v2 wrappers + SB3/Minari loaders + optional HL v1 hooks |
| `hl_audit/perturbations.py` | Gymnasium wrappers: friction, mass, observation noise, action delay, combined OOD |
| `hl_audit/ablation/` | Instrumented HL replicas with per-block knockouts |
| `hl_audit/ablations.py` | Variant registry + gzip/AST complexity metrics |
| `hl_audit/rollout.py` | Single-env episode runner (shared seeds & step cap) |
| `scripts/run_exp1_ood.py` | JSONL episodes + CSV/JSON summary |
| `scripts/run_exp2_ablation.py` | Ablation × nominal/OOD condition grid |
| `scripts/plot_results.py` | Fig 1 OOD cliffs + Fig 2 ablation Pareto/heatmap |

## Verified traps

- **envpool import on Linux** pulls in Google Research Football and needs `libEGL.so.1` / `libOpenGL.so.0` even if you only evaluate on Gymnasium simulators.
- **HF checkpoint case duplicates:** always pass the exact zip name from `hl_audit/checkpoints.py`.
- **MuJoCo physics mutations** must be re-applied on every `reset()`; wrappers snapshot nominal `geom_friction` and `body_mass` first.
- **HL policies are batch APIs** `(batch, obs_dim)`; rollouts reshape single-env observations to batch size 1.
- **Ablation equivalence:** with no blocks disabled, instrumented policies delegate to envpool originals (`max |Δa| < 1e-6` in tests).