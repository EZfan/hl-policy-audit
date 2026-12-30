"""Level 3B: LLM joint-solver synthesis and empirical algorithmic MI."""

from __future__ import annotations

import ast
import json
import math
import os
import re
import signal
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import gymnasium as gym
import numpy as np

from hl_audit.compression_mi import empirical_solver_mi, solver_complexity
from hl_audit.perturbations import stack_perturbations

DEV_SEEDS = [0, 1, 2, 3, 4]
TEST_SEEDS = [100, 101, 102, 103, 104]

_THINKING_RE = re.compile(r".*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

_FORBIDDEN_NAMES = frozenset({
    "__import__",
    "open",
    "exec",
    "eval",
    "compile",
    "breakpoint",
    "input",
    "getattr",
    "setattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "help",
    "memoryview",
    "bytes",
    "bytearray",
})


class EpisodeTimeout(Exception):
    pass


def _alarm_handler(signum: int, frame: Any) -> None:
    raise EpisodeTimeout("episode timed out")


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    label: str
    env_id: str
    threshold: float
    max_steps: int
    env_factory: Callable[[], gym.Env] | None = None

    def make_env(self) -> gym.Env:
        if self.env_factory is not None:
            return self.env_factory()
        return gym.make(self.env_id)


@dataclass
class RolloutStats:
    mean_return: float
    min_return: float
    max_return: float
    mean_length: float
    outcomes: dict[str, int]
    sample_traces: list[dict[str, Any]]


@dataclass
class IterationRecord:
    phase: str
    iteration: int
    code: str
    passed_dev: bool
    passed_test: bool
    passed: bool
    stats_dev: RolloutStats | None
    stats_test: RolloutStats | None
    prompt_tokens: int
    completion_tokens: int
    error: str | None = None


@dataclass
class SolverResult:
    name: str
    code: str
    passed: bool
    complexity: Any
    iterations: list[IterationRecord] = field(default_factory=list)
    token_usage: dict[str, int] = field(default_factory=dict)


@dataclass
class PairSynthesisResult:
    pair_id: str
    task_a: str
    task_b: str
    solver_a: SolverResult
    solver_b: SolverResult
    solver_joint: SolverResult
    i_emp_gzip: float
    normalized_mi: float


class ChatClient(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> tuple[str, dict[str, int]]: ...


class OpenAICompatibleClient:
    """Minimal OpenAI-compatible chat client (OpenRouter-ready)."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        api_key_env: str = "OPENROUTER_API_KEY",
        api_base: str | None = None,
        api_base_env: str = "OPENROUTER_BASE_URL",
        timeout_s: float = 120.0,
    ) -> None:
        import urllib.error
        import urllib.request

        self._urllib_request = urllib.request
        self._urllib_error = urllib.error
        self.model = model
        self.api_key = api_key or os.environ.get(api_key_env, "")
        self.api_base = (api_base or os.environ.get(api_base_env) or "https://openrouter.ai/api/v1").rstrip("/")
        self.timeout_s = timeout_s
        self.is_openrouter = "openrouter.ai" in self.api_base

    def complete(self, messages: list[dict[str, str]]) -> tuple[str, dict[str, int]]:
        if not self.api_key:
            raise RuntimeError("Missing API key for LLM client")
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0.2}
        if self.is_openrouter:
            body["extra_body"] = {"reasoning": {"enabled": False}}
        data = json.dumps(body).encode("utf-8")
        req = self._urllib_request.Request(
            f"{self.api_base}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with self._urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except self._urllib_error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM HTTP {exc.code}: {detail}") from exc
        text = payload["choices"][0]["message"]["content"]
        usage = payload.get("usage", {})
        tokens = {
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
        }
        return sanitize_llm_text(text), tokens


class MockChatClient:
    """Deterministic mock for offline tests (no network)."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._idx = 0
        self.calls = 0

    def complete(self, messages: list[dict[str, str]]) -> tuple[str, dict[str, int]]:
        del messages
        self.calls += 1
        if self._idx >= len(self._responses):
            text = self._responses[-1]
        else:
            text = self._responses[self._idx]
            self._idx += 1
        return text, {"prompt_tokens": 10, "completion_tokens": 20}


def sanitize_llm_text(text: str) -> str:
    text = _THINKING_RE.sub("", text)
    return text.strip()


def extract_python_code(text: str) -> str:
    text = sanitize_llm_text(text)
    fences = _CODE_FENCE_RE.findall(text)
    if fences:
        return textwrap.dedent(fences[-1]).strip()
    return textwrap.dedent(text).strip()


def _validate_policy_ast(source: str) -> None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            raise ValueError("imports are not allowed in synthesized policies")
        if isinstance(node, ast.ImportFrom):
            raise ValueError("imports are not allowed in synthesized policies")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_NAMES:
                raise ValueError(f"forbidden call: {node.func.id}")
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise ValueError(f"forbidden name: {node.id}")


def compile_policy(source: str, *, joint: bool = False) -> Callable[..., np.ndarray]:
    _validate_policy_ast(source)
    namespace: dict[str, Any] = {"math": math, "np": np, "numpy": np}
    exec(compile(source, "<policy>", "exec"), namespace, namespace)
    if "act" not in namespace or not callable(namespace["act"]):
        raise ValueError("policy must define act(...)")
    act_fn = namespace["act"]
    arity = 2 if not joint else 3

    def _wrapped(*args: Any) -> np.ndarray:
        if len(args) != arity:
            raise ValueError(f"act expected {arity} arguments, got {len(args)}")
        out = act_fn(*args)
        arr = np.asarray(out, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(arr)):
            raise ValueError("non-finite action")
        return arr

    return _wrapped


def _outcome_label(terminated: bool, truncated: bool) -> str:
    if terminated:
        return "terminated"
    if truncated:
        return "truncated"
    return "running"


def evaluate_policy_code(
    source: str,
    tasks: list[TaskSpec],
    *,
    seeds: list[int],
    joint: bool = False,
    episode_timeout_s: float = 30.0,
) -> RolloutStats:
    act_fn = compile_policy(source, joint=joint)
    returns: list[float] = []
    lengths: list[int] = []
    outcomes: dict[str, int] = {}
    traces: list[dict[str, Any]] = []

    for seed in seeds:
        task = tasks[0] if len(tasks) == 1 else tasks[seed % len(tasks)]
        env = task.make_env()
        try:
            signal.signal(signal.SIGALRM, _alarm_handler)
            signal.setitimer(signal.ITIMER_REAL, episode_timeout_s)
            try:
                obs, _ = env.reset(seed=seed)
                obs = np.asarray(obs, dtype=np.float64)
                total = 0.0
                step_idx = 0
                obs_trace: list[list[float]] = []
                terminated = truncated = False
                while step_idx < task.max_steps:
                    if step_idx in (0, task.max_steps // 2):
                        obs_trace.append(obs[: min(8, len(obs))].tolist())
                    if joint:
                        action = act_fn(obs, step_idx, task.task_id)
                    else:
                        action = act_fn(obs, step_idx)
                    action = np.clip(action, env.action_space.low, env.action_space.high)
                    obs, reward, terminated, truncated, _ = env.step(action)
                    obs = np.asarray(obs, dtype=np.float64)
                    total += float(reward)
                    step_idx += 1
                    if terminated or truncated:
                        break
                if step_idx not in (0, task.max_steps // 2):
                    obs_trace.append(obs[: min(8, len(obs))].tolist())
                label = _outcome_label(terminated, truncated)
                outcomes[label] = outcomes.get(label, 0) + 1
                returns.append(total)
                lengths.append(step_idx)
                traces.append({"seed": seed, "task": task.task_id, "return": total, "length": step_idx, "obs_trace": obs_trace})
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        except EpisodeTimeout:
            outcomes["timeout"] = outcomes.get("timeout", 0) + 1
            returns.append(-1e9)
            lengths.append(0)
        finally:
            env.close()

    if not returns:
        return RolloutStats(0.0, 0.0, 0.0, 0.0, {}, [])
    return RolloutStats(
        mean_return=float(np.mean(returns)),
        min_return=float(np.min(returns)),
        max_return=float(np.max(returns)),
        mean_length=float(np.mean(lengths)),
        outcomes=outcomes,
        sample_traces=traces[:3],
    )


def _meets_threshold(stats: RolloutStats, threshold: float) -> bool:
    if stats.outcomes.get("timeout", 0) > 0:
        return False
    return stats.min_return >= threshold


def evaluate_solver_gates(
    source: str,
    tasks: list[TaskSpec],
    *,
    joint: bool,
    thresholds: dict[str, float],
) -> tuple[bool, bool, RolloutStats, RolloutStats]:
    if joint:
        passed_dev = True
        passed_test = True
        dev_parts: list[RolloutStats] = []
        test_parts: list[RolloutStats] = []
        for t in tasks:
            st_dev = evaluate_policy_code(source, [t], seeds=DEV_SEEDS, joint=True)
            st_test = evaluate_policy_code(source, [t], seeds=TEST_SEEDS, joint=True)
            dev_parts.append(st_dev)
            test_parts.append(st_test)
            if not _meets_threshold(st_dev, thresholds[t.task_id]):
                passed_dev = False
            if not _meets_threshold(st_test, thresholds[t.task_id]):
                passed_test = False
        dev_stats = _aggregate_stats(dev_parts)
        test_stats = _aggregate_stats(test_parts)
        return passed_dev, passed_test, dev_stats, test_stats

    assert len(tasks) == 1
    thr = thresholds[tasks[0].task_id]
    dev_stats = evaluate_policy_code(source, tasks, seeds=DEV_SEEDS, joint=False)
    test_stats = evaluate_policy_code(source, tasks, seeds=TEST_SEEDS, joint=False)
    passed_dev = _meets_threshold(dev_stats, thr)
    passed_test = _meets_threshold(test_stats, thr)
    return passed_dev, passed_test, dev_stats, test_stats


def _aggregate_stats(parts: list[RolloutStats]) -> RolloutStats:
    if not parts:
        return RolloutStats(0.0, 0.0, 0.0, 0.0, {}, [])
    outcomes: dict[str, int] = {}
    traces: list[dict[str, Any]] = []
    for p in parts:
        for k, v in p.outcomes.items():
            outcomes[k] = outcomes.get(k, 0) + v
        traces.extend(p.sample_traces)
    return RolloutStats(
        mean_return=float(np.mean([p.mean_return for p in parts])),
        min_return=float(np.min([p.min_return for p in parts])),
        max_return=float(np.max([p.max_return for p in parts])),
        mean_length=float(np.mean([p.mean_length for p in parts])),
        outcomes=outcomes,
        sample_traces=traces[:3],
    )


def _format_feedback(stats: RolloutStats | None, label: str) -> str:
    if stats is None:
        return f"[{label}] (no rollout stats — compile/exec error)"
    return textwrap.dedent(
        f"""
        [{label}] mean_return={stats.mean_return:.3f} min={stats.min_return:.3f} max={stats.max_return:.3f}
        mean_length={stats.mean_length:.1f} outcomes={stats.outcomes}
        sample_traces={json.dumps(stats.sample_traces)[:1200]}
        """
    ).strip()


def _discovery_prompt(task_lines: str, joint: bool) -> str:
    sig = "act(obs: np.ndarray, step: int, task_id: str)" if joint else "act(obs: np.ndarray, step: int)"
    return textwrap.dedent(
        f"""
        Write a pure Python MuJoCo policy with signature `{sig}`.
        Allowed: math, numpy as np (already in scope). No imports, no I/O, no classes.
        Return ONLY Python inside a ```python fence defining {sig.split('(')[0]}.
        Tasks:
        {task_lines}
        """
    ).strip()


def synthesize_policy(
    client: ChatClient,
    name: str,
    tasks: list[TaskSpec],
    thresholds: dict[str, float],
    *,
    joint: bool = False,
    max_iters: int = 12,
    min_iters: int = 3,
) -> SolverResult:
    task_lines = "\n".join(
        f"- {t.task_id}: env={t.env_id} threshold>={thresholds[t.task_id]} max_steps={t.max_steps}"
        for t in tasks
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": "You are a roboticist writing minimal MuJoCo policies."},
        {"role": "user", "content": _discovery_prompt(task_lines, joint)},
    ]
    records: list[IterationRecord] = []
    tokens_total = {"prompt_tokens": 0, "completion_tokens": 0}
    best_code: str | None = None
    best_len: int | None = None

    for it in range(max_iters):
        text, usage = client.complete(messages)
        for k, v in usage.items():
            tokens_total[k] = tokens_total.get(k, 0) + v
        code = extract_python_code(text)
        err = None
        try:
            pd, pt, dev_s, test_s = evaluate_solver_gates(code, tasks, joint=joint, thresholds=thresholds)
            passed = pd and pt
        except Exception as exc:
            pd = pt = passed = False
            dev_s = test_s = None
            err = str(exc)
        records.append(
            IterationRecord(
                phase="discovery",
                iteration=it,
                code=code,
                passed_dev=pd,
                passed_test=pt,
                passed=passed,
                stats_dev=dev_s,
                stats_test=test_s,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                error=err,
            )
        )
        if passed:
            best_code = code
            best_len = len(code)
            break
        feedback = err or (_format_feedback(dev_s, "dev") + "\n" + _format_feedback(test_s, "test"))
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": f"Policy failed gates. Details:\n{feedback}\nRewrite shorter/better code."})

    if best_code is None:
        return SolverResult(name, records[-1].code if records else "", False, solver_complexity(""), records, tokens_total)

    # Phase 2: minimization
    messages.append(
        {
            "role": "user",
            "content": "Minimize code length while preserving passing behavior on the SAME dev and held-out seeds. Return shorter ```python``` only.",
        }
    )
    for mit in range(min_iters):
        text, usage = client.complete(messages)
        for k, v in usage.items():
            tokens_total[k] = tokens_total.get(k, 0) + v
        code = extract_python_code(text)
        err = None
        try:
            pd, pt, dev_s, test_s = evaluate_solver_gates(code, tasks, joint=joint, thresholds=thresholds)
            passed = pd and pt and len(code) < len(best_code)
        except Exception as exc:
            pd = pt = passed = False
            dev_s = test_s = None
            err = str(exc)
        records.append(
            IterationRecord(
                phase="minimize",
                iteration=mit,
                code=code,
                passed_dev=pd,
                passed_test=pt,
                passed=passed,
                stats_dev=dev_s,
                stats_test=test_s,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                error=err,
            )
        )
        if passed:
            best_code = code
        messages.append({"role": "assistant", "content": text})
        if passed:
            messages.append({"role": "user", "content": "Good, even shorter if possible while still passing."})
        else:
            messages.append({"role": "user", "content": f"Rejected ({err or 'did not pass or not shorter'}). Try again, shorter but passing."})

    pd, pt, _, _ = evaluate_solver_gates(best_code, tasks, joint=joint, thresholds=thresholds)
    passed_final = pd and pt
    complexity = solver_complexity(best_code)
    return SolverResult(name, best_code, passed_final, complexity, records, tokens_total)


def synthesize_task_pair(
    client: ChatClient,
    pair_id: str,
    task_a: TaskSpec,
    task_b: TaskSpec,
    thresholds: dict[str, float],
    *,
    max_iters: int = 12,
    min_iters: int = 3,
) -> PairSynthesisResult:
    th_a = {task_a.task_id: thresholds[task_a.task_id]}
    th_b = {task_b.task_id: thresholds[task_b.task_id]}
    th_joint = {task_a.task_id: thresholds[task_a.task_id], task_b.task_id: thresholds[task_b.task_id]}
    solver_a = synthesize_policy(
        client, f"{pair_id}_solver_A", [task_a], th_a, joint=False, max_iters=max_iters, min_iters=min_iters
    )
    solver_b = synthesize_policy(
        client, f"{pair_id}_solver_B", [task_b], th_b, joint=False, max_iters=max_iters, min_iters=min_iters
    )
    solver_joint = synthesize_policy(
        client,
        f"{pair_id}_solver_AB",
        [task_a, task_b],
        th_joint,
        joint=True,
        max_iters=max_iters,
        min_iters=min_iters,
    )
    sa = solver_a.complexity.gzip_bytes
    sb = solver_b.complexity.gzip_bytes
    sab = solver_joint.complexity.gzip_bytes
    i_emp = empirical_solver_mi(sa, sb, sab)
    denom = min(sa, sb)
    normalized = float(i_emp / denom) if denom > 0 else float("nan")
    return PairSynthesisResult(
        pair_id=pair_id,
        task_a=task_a.task_id,
        task_b=task_b.task_id,
        solver_a=solver_a,
        solver_b=solver_b,
        solver_joint=solver_joint,
        i_emp_gzip=i_emp,
        normalized_mi=normalized,
    )


def iteration_to_dict(rec: IterationRecord) -> dict[str, Any]:
    def _stats(s: RolloutStats | None) -> dict[str, Any] | None:
        if s is None:
            return None
        return {
            "mean_return": s.mean_return,
            "min_return": s.min_return,
            "max_return": s.max_return,
            "mean_length": s.mean_length,
            "outcomes": s.outcomes,
            "sample_traces": s.sample_traces,
        }

    return {
        "phase": rec.phase,
        "iteration": rec.iteration,
        "code": rec.code,
        "passed_dev": rec.passed_dev,
        "passed_test": rec.passed_test,
        "passed": rec.passed,
        "stats_dev": _stats(rec.stats_dev),
        "stats_test": _stats(rec.stats_test),
        "prompt_tokens": rec.prompt_tokens,
        "completion_tokens": rec.completion_tokens,
        "error": rec.error,
    }


def pair_result_to_dict(result: PairSynthesisResult) -> dict[str, Any]:
    def _solver(sr: SolverResult) -> dict[str, Any]:
        return {
            "name": sr.name,
            "code": sr.code,
            "passed": sr.passed,
            "gzip_bytes": sr.complexity.gzip_bytes,
            "source_bytes": sr.complexity.source_bytes,
            "ast_nodes": sr.complexity.ast_nodes,
            "token_usage": sr.token_usage,
            "iterations": [iteration_to_dict(r) for r in sr.iterations],
        }

    return {
        "pair_id": result.pair_id,
        "task_a": result.task_a,
        "task_b": result.task_b,
        "solver_a": _solver(result.solver_a),
        "solver_b": _solver(result.solver_b),
        "solver_joint": _solver(result.solver_joint),
        "i_emp_gzip": result.i_emp_gzip,
        "normalized_mi": result.normalized_mi,
    }


def plot_fig5_joint_mi(results: list[PairSynthesisResult], output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    labels = [r.pair_id for r in results]
    x = np.arange(len(labels))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))
    sa = [r.solver_a.complexity.gzip_bytes for r in results]
    sb = [r.solver_b.complexity.gzip_bytes for r in results]
    sab = [r.solver_joint.complexity.gzip_bytes for r in results]
    iemp = [r.i_emp_gzip for r in results]
    ax.bar(x - 1.5 * width, sa, width, label="|solver(A)|")
    ax.bar(x - 0.5 * width, sb, width, label="|solver(B)|")
    ax.bar(x + 0.5 * width, sab, width, label="|solver(A,B)|")
    ax.bar(x + 1.5 * width, iemp, width, label="I_emp(A;B)", color="#2ca02c")
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylabel("gzip bytes (canonical)")
    ax.set_title("Fig 5 — Empirical joint-solver MI (3B)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"fig5_joint_mi.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def default_task_pairs() -> list[tuple[str, TaskSpec, TaskSpec, dict[str, float]]]:
    ip_nom = TaskSpec("A", "InvertedPendulum nominal", "InvertedPendulum-v5", 950.0, 1000)
    idp = TaskSpec("B", "InvertedDoublePendulum", "InvertedDoublePendulum-v5", 8000.0, 1000)

    def ip_ood_factory() -> gym.Env:
        return stack_perturbations(
            gym.make("InvertedPendulum-v5"),
            {"friction_scale": 0.25, "mass_scale": 2.5, "obs_noise_std": 0.05},
            rng_seed=0,
        )

    ip_ood = TaskSpec(
        "B",
        "InvertedPendulum OOD",
        "InvertedPendulum-v5",
        950.0,
        1000,
        env_factory=ip_ood_factory,
    )
    reacher = TaskSpec("B", "Reacher", "Reacher-v5", -10.0, 50)
    return [
        ("pendulum_family", ip_nom, idp, {"A": 950.0, "B": 8000.0}),
        ("pendulum_ood_regime", ip_nom, ip_ood, {"A": 950.0, "B": 950.0}),
        ("unrelated_control", ip_nom, reacher, {"A": 950.0, "B": -10.0}),
    ]