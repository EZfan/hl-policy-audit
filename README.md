# HL Policy Audit (`hl_audit`)

We audit **Heuristic Learning (HL)**—LLM-synthesized programmatic control from Jiayi Weng’s [`beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets) / envpool and [`learning-beyond-gradients`](https://github.com/jiayi-weng/learning-beyond-gradients)—against **Deep RL** (SAC/TQC) on **11 MuJoCo v5** environments (**5,280** rollout episodes), with causal block ablation, unsupervised compression, joint-solver MI, and OOD repair.

## Core Finding 1 — Paradigm-Dependent OOD Complementarity

Not “code > neural” or “neural > code”: each paradigm wins different OOD axes.

![MuJoCo-11 OOD summary](assets/figures/fig3_mujoco11_ood_summary.png)

![OOD cliff](assets/figures/fig1_ood_cliff.png)

| Axis | HL v2 (reactive code) | Deep RL (SAC/TQC) |
|------|------------------------|-------------------|
| **1-step action delay** | **HL v2 beats Deep RL on 6/11 environments** by absolute mean return under 1-step action delay — e.g. `InvertedPendulum` **100.0%** vs **1.2%**, `Humanoid` **28.7%** vs **7.5%**, `Hopper` **20.2%** vs **9.6%**, `Walker2d` **18.5%** vs **0.0%** | Strong on smooth dynamics / noise |
| **Obs noise 0.05** | `InvertedPendulum` **100%** vs **59%**; `Ant` **48.6%** vs **36.1%**; `Pusher` **-39.6** vs **-80.8** | `Humanoid` TQC **73.9%** vs HL **5.7%** (~**13×**); `Walker2d` SAC **79.5%** vs HL **39.0%** |
| **HL v1 vs v2 on Ant** (300 steps, seeds 0–2) | HL v2 **56.1%** / **91.2%** (noise / combined); HL v1 collapses (**3.3%** / **17.7%**) | SAC **61.7%** / **91.7%** — HL v2 matches SAC where v1 fails |

## Core Finding 2 — Causal Code-Block Ablation & Blind-Seed Audit

![Ablation heatmap](assets/figures/fig2_ablation_heatmap.png)

| Archetype | Example | Evidence |
|-----------|---------|----------|
| **Tight-coupled core** | `Walker2d` (**976 B** gzip) | Every knockout collapses nominal and OOD |
| **Hidden OOD insurance** | `HalfCheetah` `recovery_flipped` | Nominal Δ = **0**; OOD mean Δ = **-1,608** |
| **Nominal-overfitting patch** | `Ant` `landing_cap` | Blind seeds **100–109**: nominal **+103.7**; 7-OOD mean **+179.1** vs SAC **3772.3** vs HL-knockout **4033.7**; **+389.3** on **9/10** Exp 2 shift seeds |

## Core Finding 3 — Why Naive Post-Hoc Fixes Fail (Exp 4)

![OOD repair (Exp 4)](assets/figures/fig6_ood_repair.png)

- Uniform observation EMA (**α = 0.7**) cuts return **23%–91%** vs **original HL v2 blind nominal** across four envs (phase lag on velocity/contact thresholds). Only **Ant** **α = 0.7** beats SAC on noise (**4,060** vs **2,680**) and combined (**6,551** vs **5,808**).
- Cheap **8-iteration** Flash OOD-HL refinement does not beat frontier HL v2 on blind harsh OOD mean returns: **Ant** **3865.6** vs **3854.6**; **Walker2d** **2371.7** vs **2686.3**. OOD robustness must be co-designed during frontier synthesis.

## Core Finding 4 — Compression & Joint-Solver MI (Exp 3)

![Compression / MI matrix](assets/figures/fig4_compression_mi_matrix.png)

- **11×11** alpha-renamed gzip / LZMA: lowest NCD **`InvertedPendulum ↔ InvertedDoublePendulum`** (**0.502** gzip / **0.434** LZMA); highest MI **`Humanoid ↔ HumanoidStandup`** (**217 B** / **340 B** LZMA) and **`Humanoid ↔ Ant`** (**173 B** / **276 B**); legged locomotion vs `InvertedPendulum` NCD **0.935–0.937**.
- Empirical joint-solver MI **`|A|+|B|-|AB|`** on cheap models: ~**35–40 B** gzip header bias, single-run variance (**normalized_mi 1.23–1.68 > 1**), weak-model failure on `InvertedDoublePendulum`.

## Quick reproduction

```bash
pip install -e ".[dev]"
sudo apt-get install -y libegl1 libopengl0   # envpool on Linux
python scripts/run_exp1_ood.py --envs all11 --output-dir results/exp1 --seeds 0 1 2
python scripts/run_exp2_ablation.py --output-dir results/exp2
python scripts/run_exp3a_compression_matrix.py --output-dir results/exp3a --with-lzma
python scripts/run_exp4_ood_repair.py --output-dir results/exp4 --run-4a --run-4b
python scripts/plot_results.py --exp1-dir results/exp1 --exp2-dir results/exp2 --exp3a-dir results/exp3a --output-dir results/figures
pytest -q
```

Replot Fig 6 without rollouts: `python scripts/run_exp4_ood_repair.py --output-dir results/exp4 --replot-only`