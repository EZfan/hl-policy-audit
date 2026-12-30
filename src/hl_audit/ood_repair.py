"""Experiment 4: OOD patch verification, EMA Pareto sweep, and HL refinement."""

from __future__ import annotations

import ast
import math
import textwrap
from dataclasses import dataclass, field
from typing import Any, Protocol

import gymnasium as gym
import numpy as np

from hl_audit.ablations import make_ablated_policy
from hl_audit.baselines import DeepRLPolicy, HLV2Policy
from hl_audit.compression_mi import policy_call_source
from hl_audit.joint_synthesis import (
    ChatClient,
    duplicate_feedback,
    extract_python_code,
    policy_canonical_hash,
    sampling_temperature,
)
from hl_audit.perturbations import CombinedOODWrapper, stack_perturbations
from hl_audit.rollout import make_env, run_episode

BLIND_SEEDS = list(range(100, 110))
TRAIN_SEEDS_4B = [0, 1, 2]
MAX_STEPS_4A = 1000
NOMINAL_FLOOR_RATIO = 0.9

CONDITION_CONFIGS: dict[str, dict[str, float | int]] = {
    "nominal": {"friction_scale": 1.0, "mass_scale": 1.0, "obs_noise_std": 0.0},
    "mass_0.5x": {"friction_scale": 1.0, "mass_scale": 0.5, "obs_noise_std": 0.0},
    "mass_1.5x": {"friction_scale": 1.0, "mass_scale": 1.5, "obs_noise_std": 0.0},
    "friction_0.25x": {"friction_scale": 0.25, "mass_scale": 1.0, "obs_noise_std": 0.0},
    "friction_2.0x": {"friction_scale": 2.0, "mass_scale": 1.0, "obs_noise_std": 0.0},
    "obs_noise_0.05": {"friction_scale": 1.0, "mass_scale": 1.0, "obs_noise_std": 0.05},
    "delay_1": {"friction_scale": 1.0, "mass_scale": 1.0, "obs_noise_std": 0.0, "action_delay": 1},
}

EXP4A_BLIND_CONDITIONS = list(CONDITION_CONFIGS.keys()) + ["combined"]
EXP4A_EMA_CONDITIONS = ["nominal", "obs_noise_0.05", "delay_1", "combined"]
EMA_ALPHAS = [1.0, 0.7, 0.5, 0.3]
EMA_ENVS = ["Humanoid-v5", "Walker2d-v5", "Ant-v5", "HalfCheetah-v5"]

EXP4B_TRAIN_CONDITIONS: dict[str, dict[str, float | int]] = {
    "nominal": {"friction_scale": 1.0, "mass_scale": 1.0, "obs_noise_std": 0.0},
    "mass_0.75x": {"friction_scale": 1.0, "mass_scale": 0.75, "obs_noise_std": 0.0},
    "mass_1.25x": {"friction_scale": 1.0, "mass_scale": 1.25, "obs_noise_std": 0.0},
    "friction_0.6x": {"friction_scale": 0.6, "mass_scale": 1.0, "obs_noise_std": 0.0},
    "obs_noise_0.03": {"friction_scale": 1.0, "mass_scale": 1.0, "obs_noise_std": 0.03},
}

EXP4B_TEST_CONDITIONS = EXP4A_BLIND_CONDITIONS

SURGICAL_KNOCKOUT: dict[str, str] = {
    "Ant-v5": "landing_cap",
    "HalfCheetah-v5": "tilt_guard",
}


class PolicyFn(Protocol):
    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray: ...


class BatchPolicy:
    """Adapt batch HL policy to single-env rollout API."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        batch = np.asarray(obs, dtype=np.float64).reshape(1, -1)
        out = self._inner(batch, step)
        return np.asarray(out[0], dtype=np.float64)


class EMAFilteredPolicy:
    """Causal EMA on observations; state resets each episode via on_reset()."""

    def __init__(self, inner: PolicyFn, alpha: float) -> None:
        self._inner = inner
        self.alpha = float(alpha)
        self._filt: np.ndarray | None = None

    def on_reset(self) -> None:
        self._filt = None

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64)
        if self._filt is None:
            self._filt = obs.copy()
        else:
            self._filt = self.alpha * obs + (1.0 - self.alpha) * self._filt
        return self._inner(self._filt, step)


def apply_condition(env: gym.Env, condition: str, *, seed: int) -> gym.Env:
    if condition == "combined":
        return CombinedOODWrapper(env, rng_seed=seed)
    cfg = CONDITION_CONFIGS[condition]
    return stack_perturbations(env, cfg, rng_seed=seed)


def apply_train_condition(env: gym.Env, condition: str, *, seed: int) -> gym.Env:
    cfg = EXP4B_TRAIN_CONDITIONS[condition]
    return stack_perturbations(env, cfg, rng_seed=seed)


def mean_return(
    env_id: str,
    policy: PolicyFn,
    condition: str,
    seeds: list[int],
    *,
    max_steps: int,
    train: bool = False,
) -> float:
    returns: list[float] = []
    for seed in seeds:
        env = make_env(env_id)
        try:
            if train:
                env = apply_train_condition(env, condition, seed=seed)
            else:
                env = apply_condition(env, condition, seed=seed)
            ep = run_episode(env, policy, seed=seed, max_steps=max_steps)
            returns.append(ep.return_)
        finally:
            env.close()
    return float(np.mean(returns)) if returns else float("nan")


def hl_v2_blind_nominal(env_id: str, seeds: list[int], *, max_steps: int) -> float:
    return mean_return(env_id, hl_original(env_id), "nominal", seeds, max_steps=max_steps)


def retention_vs_hl_nominal(hl_nominal: float, ood_return: float) -> float:
    return retention_pct(hl_nominal, ood_return)


def retention_pct(nominal: float, ood: float) -> float:
    if nominal == 0:
        return float("nan")
    return 100.0 * float(ood) / float(nominal)


def evaluate_matrix(
    env_id: str,
    policy: PolicyFn,
    conditions: list[str],
    seeds: list[int],
    *,
    max_steps: int,
    train: bool = False,
) -> dict[str, float]:
    return {
        c: mean_return(env_id, policy, c, seeds, max_steps=max_steps, train=train)
        for c in conditions
    }


def hl_original(env_id: str) -> PolicyFn:
    return HLV2Policy(env_id)


def hl_knockout(env_id: str, block: str) -> PolicyFn:
    return BatchPolicy(make_ablated_policy(env_id, frozenset({block})))


def deep_rl(env_id: str) -> PolicyFn:
    return DeepRLPolicy(env_id)


@dataclass
class PatchPruneRow:
    env: str
    policy: str
    condition: str
    mean_return: float
    n_seeds: int


def run_patch_pruning(*, seeds: list[int], max_steps: int) -> list[PatchPruneRow]:
    specs = [
        ("Ant-v5", [
            ("hl_v2_original", hl_original("Ant-v5")),
            ("hl_v2_landing_cap_ko", hl_knockout("Ant-v5", "landing_cap")),
            ("deep_rl_sac", deep_rl("Ant-v5")),
        ]),
        ("HalfCheetah-v5", [
            ("hl_v2_original", hl_original("HalfCheetah-v5")),
            ("hl_v2_tilt_guard_ko", hl_knockout("HalfCheetah-v5", "tilt_guard")),
            ("deep_rl_tqc", deep_rl("HalfCheetah-v5")),
        ]),
    ]
    rows: list[PatchPruneRow] = []
    for env_id, policies in specs:
        for pol_name, policy in policies:
            for cond in EXP4A_BLIND_CONDITIONS:
                mr = mean_return(env_id, policy, cond, seeds, max_steps=max_steps)
                rows.append(
                    PatchPruneRow(env_id, pol_name, cond, mr, len(seeds))
                )
    return rows


@dataclass
class EMARow:
    env: str
    alpha: float
    condition: str
    mean_return: float
    retention_pct: float
    policy: str


def run_ema_sweep(*, seeds: list[int], max_steps: int) -> list[EMARow]:
    rows: list[EMARow] = []
    for env_id in EMA_ENVS:
        base = hl_original(env_id)
        drl = deep_rl(env_id)
        hl_nom_ref = hl_v2_blind_nominal(env_id, seeds, max_steps=max_steps)
        for alpha in EMA_ALPHAS:
            pol: PolicyFn = base if alpha >= 1.0 else EMAFilteredPolicy(base, alpha)
            for cond in EXP4A_EMA_CONDITIONS:
                mr = mean_return(env_id, pol, cond, seeds, max_steps=max_steps)
                rows.append(
                    EMARow(
                        env_id,
                        alpha,
                        cond,
                        mr,
                        retention_vs_hl_nominal(hl_nom_ref, mr),
                        f"hl_v2_ema_{alpha}",
                    )
                )
        for cond in EXP4A_EMA_CONDITIONS:
            mr = mean_return(env_id, drl, cond, seeds, max_steps=max_steps)
            rows.append(
                EMARow(
                    env_id,
                    float("nan"),
                    cond,
                    mr,
                    retention_vs_hl_nominal(hl_nom_ref, mr),
                    "deep_rl",
                )
            )
    return rows


def best_ema_alpha_for_env(ema_rows: list[EMARow], env_id: str) -> float:
    """Pick alpha maximizing mean retention on EMA sweep conditions (excl. nominal)."""
    sub = [r for r in ema_rows if r.env == env_id and r.policy.startswith("hl_v2_ema") and r.condition != "nominal"]
    if not sub:
        return 1.0
    by_alpha: dict[float, list[float]] = {}
    for r in sub:
        if np.isfinite(r.retention_pct):
            by_alpha.setdefault(r.alpha, []).append(r.retention_pct)
    if not by_alpha:
        return 1.0
    return max(by_alpha.keys(), key=lambda a: float(np.mean(by_alpha[a])))


def policy_4a_repair(env_id: str, ema_rows: list[EMARow]) -> tuple[str, PolicyFn]:
    if env_id in SURGICAL_KNOCKOUT:
        block = SURGICAL_KNOCKOUT[env_id]
        return f"knockout_{block}", hl_knockout(env_id, block)
    alpha = best_ema_alpha_for_env(ema_rows, env_id)
    base = hl_original(env_id)
    if alpha >= 1.0:
        return "hl_v2_original", base
    return f"ema_alpha_{alpha}", EMAFilteredPolicy(base, alpha)


_FORBIDDEN = frozenset({"__import__", "open", "exec", "eval", "compile"})
_ALLOWED_IMPORT_ROOTS = frozenset({"numpy", "math"})


def _validate_refined_imports(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORT_ROOTS:
                    raise ValueError(f"import not allowed: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module is None or node.module.split(".")[0] not in _ALLOWED_IMPORT_ROOTS:
                raise ValueError(f"import-from not allowed: {node.module}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN:
                raise ValueError(f"forbidden call: {node.func.id}")
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN:
            raise ValueError(f"forbidden name: {node.id}")


def compile_refined_hl(code: str, env_id: str) -> PolicyFn:
    del env_id
    tree = ast.parse(code)
    _validate_refined_imports(tree)
    ns: dict[str, Any] = {"np": np, "numpy": np, "math": math}
    exec(compile(tree, "<refined_hl>", "exec"), ns, ns)
    for name in ("RefinedHLPolicy", "HLPolicy", "Policy"):
        if name in ns and callable(ns[name]):
            inst = ns[name]()
            return BatchPolicy(inst)
    if "policy" in ns and callable(ns["policy"]):
        return BatchPolicy(ns["policy"])
    raise ValueError("refined code must define RefinedHLPolicy/HLPolicy with batch __call__")


@dataclass
class RefineIteration:
    iteration: int
    code: str
    duplicate: bool
    mean_train: float | None
    valid: bool
    per_condition: dict[str, float] = field(default_factory=dict)


@dataclass
class RefineResult:
    env: str
    code: str
    kept_original: bool
    iterations: list[RefineIteration]
    train_scores: dict[str, float]
    test_scores: dict[str, float]
    original_train_scores: dict[str, float] = field(default_factory=dict)
    original_train_mean: float = 0.0


def _refine_prompt(env_id: str, base_source: str, feedback: str) -> str:
    return textwrap.dedent(
        f"""
        You refine the Gymnasium MuJoCo HL v2 policy for `{env_id}`.
        The policy must be a batch class with `def __call__(self, obs: np.ndarray, step: int) -> np.ndarray`
        where obs has shape (batch, obs_dim) and returns (batch, action_dim).
        You may use `import numpy as np` or `import math` at module or method scope; `np` is pre-injected.
        Preserve nominal behavior while improving mild OOD robustness (smoothing, less brittle gates).
        Return ONLY ```python``` with a class named `RefinedHLPolicy`.

        Current policy `__call__` source:
        ```python
        {base_source}
        ```

        {feedback}
        """
    ).strip()


def refine_hl_policy(
    client: ChatClient,
    env_id: str,
    *,
    iterations: int = 8,
    max_steps: int = 1000,
) -> RefineResult:
    base_source = policy_call_source(env_id)
    original = hl_original(env_id)
    original_scores = {
        c: mean_return(env_id, original, c, TRAIN_SEEDS_4B, max_steps=max_steps, train=True)
        for c in EXP4B_TRAIN_CONDITIONS
    }
    baseline_nom = original_scores["nominal"]
    original_mean = float(np.mean(list(original_scores.values())))
    floor = NOMINAL_FLOOR_RATIO * baseline_nom
    best_code = base_source
    best_mean = original_mean
    best_scores = dict(original_scores)
    kept_original = True
    records: list[RefineIteration] = []
    seen: dict[str, float] = {}
    stagnant = 0
    dup_streak = 0
    messages: list[dict[str, str]] = [
        {"role": "system", "content": "You edit robotic HL policies; be compact and generalizable."},
        {"role": "user", "content": _refine_prompt(env_id, base_source, "First proposal: mild-train OOD robustness edits.")},
    ]

    for it in range(iterations):
        temp = sampling_temperature(duplicate_streak=dup_streak, stagnant_rounds=stagnant, base=0.4)
        text, _usage = client.complete(messages, temperature=temp)
        code = extract_python_code(text)
        h = policy_canonical_hash(code)
        if h in seen:
            dup_streak += 1
            records.append(RefineIteration(it, code, True, None, False, {}))
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": duplicate_feedback(seen[h])})
            continue
        dup_streak = 0
        try:
            policy = compile_refined_hl(code, env_id)
            per_cond = {
                c: mean_return(env_id, policy, c, TRAIN_SEEDS_4B, max_steps=max_steps, train=True)
                for c in EXP4B_TRAIN_CONDITIONS
            }
            nom = per_cond["nominal"]
            valid = nom >= floor
            mean_train = float(np.mean(list(per_cond.values())))
            seen[h] = mean_train
            if mean_train > best_mean + 1e-6:
                stagnant = 0
                if valid:
                    best_mean = mean_train
                    best_code = code
                    best_scores = per_cond
                    kept_original = False
            else:
                stagnant += 1
        except Exception as exc:
            valid = False
            mean_train = None
            per_cond = {}
            err_msg = f"COMPILE/RUNTIME ERROR: {exc}"
            records.append(RefineIteration(it, code, False, mean_train, valid, per_cond))
            messages.append({"role": "assistant", "content": text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Dev train only (seeds 0-2). {err_msg}\n"
                        f"Fix the error. Nominal floor={floor:.1f}, baseline mild-train mean={original_mean:.3f}."
                    ),
                }
            )
            stagnant += 1
            continue
        records.append(RefineIteration(it, code, False, mean_train, valid, per_cond))
        fb = (
            f"mean_mild_train={mean_train}, per_condition={per_cond}, valid={valid}, floor={floor:.1f}, "
            f"baseline_original_mean={original_mean:.3f}, current_best_mean={best_mean:.3f}"
        )
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": f"Dev train only (seeds 0-2). {fb}\nImprove mild OOD without breaking nominal."})

    if kept_original:
        policy = original
        best_code = base_source
        best_scores = dict(original_scores)
    else:
        policy = compile_refined_hl(best_code, env_id)
    test_scores = {
        c: mean_return(env_id, policy, c, BLIND_SEEDS, max_steps=max_steps, train=False)
        for c in EXP4B_TEST_CONDITIONS
    }
    return RefineResult(
        env_id,
        best_code,
        kept_original,
        records,
        best_scores,
        test_scores,
        original_scores,
        original_mean,
    )


def ema_rows_from_json(payload: dict) -> list[EMARow]:
    return [EMARow(**row) for row in payload.get("ema", [])]


def mean_retention_matrix(
    env_id: str,
    policy: PolicyFn,
    conditions: list[str],
    seeds: list[int],
    *,
    max_steps: int,
) -> float:
    hl_nom = hl_v2_blind_nominal(env_id, seeds, max_steps=max_steps)
    rets = []
    for c in conditions:
        if c == "nominal":
            continue
        mr = mean_return(env_id, policy, c, seeds, max_steps=max_steps)
        rets.append(retention_vs_hl_nominal(hl_nom, mr))
    return float(np.mean(rets)) if rets else float("nan")


def mild_train_condition_names() -> set[str]:
    return set(EXP4B_TRAIN_CONDITIONS.keys())


def harsh_test_condition_names() -> set[str]:
    return set(EXP4B_TEST_CONDITIONS)