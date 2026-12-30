# HL Policy Audit (`hl_audit`)

Reproducible MuJoCo **Gymnasium v5** evaluation suite comparing **Heuristic Learning (HL) v2** programmatic policies from [envpool](https://github.com/sail-sg/envpool) against **aligned Deep RL** checkpoints pinned to [Minari / `mujoco11.csv`](https://github.com/Trinkle23897/beating-neural-nets/blob/main/results/mujoco11.csv).

**MVP (default):** `HalfCheetah-v5`, `Ant-v5`, `Walker2d-v5` — use `--envs mvp3` or `--envs all11` for the full MuJoCo-11 grid.

## Install

```bash
pip install -e ".[dev]"
sudo apt-get install -y libegl1 libopengl0  # envpool import on Linux
```

## Pinned Deep RL checkpoints (all 11, HF verified)

| Environment | Minari repo | Zip filename |
|-------------|-------------|--------------|
| Ant-v5 | `farama-minari/Ant-v5-SAC-medium` | `ant-v5-SAC-medium.zip` |
| HalfCheetah-v5 | `farama-minari/HalfCheetah-v5-TQC-expert` | `halfcheetah-v5-TQC-expert.zip` |
| Hopper-v5 | `farama-minari/Hopper-v5-SAC-expert` | `hopper-v5-SAC-expert.zip` |
| Humanoid-v5 | `farama-minari/Humanoid-v5-TQC-expert` | `humanoid-v5-TQC-expert.zip` |
| HumanoidStandup-v5 | `farama-minari/HumanoidStandup-v5-SAC-expert` | `humanoidstandup-v5-SAC-expert.zip` |
| InvertedDoublePendulum-v5 | `farama-minari/InvertedDoublePendulum-v5-SAC-expert` | `inverteddoublependulum-v5-sac-expert.zip` |
| InvertedPendulum-v5 | `farama-minari/InvertedPendulum-v5-SAC-expert` | `invertedpendulum-v5-sac-expert.zip` |
| Pusher-v5 | `farama-minari/Pusher-v5-SAC-expert` | `pusher-v5-SAC-expert.zip` |
| Reacher-v5 | `farama-minari/Reacher-v5-SAC-expert` | `reacher-v5-SAC-expert.zip` |
| Swimmer-v5 | `farama-minari/Swimmer-v5-SAC-expert` | `swimmer-v5-sac-expert.zip` |
| Walker2d-v5 | `farama-minari/Walker2d-v5-SAC-expert` | `walker2d-v5-SAC-expert.zip` |

Capital-`SAC` zips are pinned where duplicates exist (Ant, Hopper, Pusher, Reacher, Walker2d). `HumanoidStandup-v5` Minari policies use the first 45 observation dims (legacy Minari obs) while HL v2 uses the full Gymnasium v5 vector.

## Quickstart

```bash
python scripts/run_exp1_ood.py --envs all11 --output-dir results/exp1 --seeds 0 1 2
python scripts/run_exp2_ablation.py --output-dir results/exp2
python scripts/run_exp3a_compression_matrix.py --output-dir results/exp3a
python scripts/run_exp1_lbg_ant.py --lbg-dir /path/to/learning-beyond-gradients --output-dir results/lbg_ant
python scripts/plot_results.py --exp1-dir results/exp1 --exp2-dir results/exp2 --exp3a-dir results/exp3a --output-dir results/figures
pytest -q
```

LBG Ant policies live under `<lbg_dir>/mujoco/ant/` (`RhythmicAntAgent`, `AntMPCPolicy`).

## Figures

| Figure | Script |
|--------|--------|
| `fig1_ood_cliff` | per-env OOD retention curves |
| `fig2_ablation_pareto` / `fig2_ablation_heatmap` | MVP ablation (3 envs) |
| `fig3_mujoco11_ood_summary` | 11-env HL v2 vs DRL snapshot |
| `fig4_compression_mi_matrix` | Exp 3A gzip MI (alpha-renamed sources) |