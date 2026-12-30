"""Level 3B: LLM joint-solver synthesis and empirical algorithmic MI."""

from __future__ import annotations

import ast
import json
import math
import os
import re
import signal
import textwrap
import time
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
    i_emp_gzip: float | None
    normalized_mi: float | None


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
        last_error: str | None = None
        for attempt in range(3):
            body = build_chat_request_body(
                model=self.model,
                messages=messages,
                is_openrouter=self.is_openrouter,
            )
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
            usage = payload.get("usage", {})
            tokens = {
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
            }
            text = payload["choices"][0]["message"].get("content")
            if text is not None:
                return sanitize_llm_text(str(text)), tokens
            last_error = "LLM returned null message content"
            if attempt < 2:
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(last_error or "empty LLM response")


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


def build_chat_request_body(
    *,
    model: str,
    messages: list[dict[str, str]],
    is_openrouter: bool,
    temperature: float = 0.2,
) -> dict[str, Any]:
    body: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
    if is_openrouter:
        body["reasoning"] = {"enabled": False}
    return body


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
    return stats.mean_return >= threshold


def evaluate_on_seeds(
    source: str,
    tasks: list[TaskSpec],
    *,
    joint: bool,
    thresholds: dict[str, float],
    seeds: list[int],
) -> tuple[bool, RolloutStats]:
    if joint:
        passed = True
        parts: list[RolloutStats] = []
        for t in tasks:
            st = evaluate_policy_code(source, [t], seeds=seeds, joint=True)
            parts.append(st)
            if not _meets_threshold(st, thresholds[t.task_id]):
                passed = False
        return passed, _aggregate_stats(parts)
    assert len(tasks) == 1
    thr = thresholds[tasks[0].task_id]
    stats = evaluate_policy_code(source, tasks, seeds=seeds, joint=False)
    return _meets_threshold(stats, thr), stats


def evaluate_solver_gates(
    source: str,
    tasks: list[TaskSpec],
    *,
    joint: bool,
    thresholds: dict[str, float],
) -> tuple[bool, bool, RolloutStats, RolloutStats]:
    passed_dev, dev_stats = evaluate_on_seeds(
        source, tasks, joint=joint, thresholds=thresholds, seeds=DEV_SEEDS
    )
    passed_test, test_stats = evaluate_on_seeds(
        source, tasks, joint=joint, thresholds=thresholds, seeds=TEST_SEEDS
    )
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


_ENV_LAYOUT_DOCS: dict[str, str] = {
    "InvertedPendulum-v5": (
        "obs shape (4,) = [cart_x, pole_angle, cart_vx, pole_angular_vel]; "
        "action shape (1,) in [-3.0, 3.0] (cart force)"
    ),
    "InvertedDoublePendulum-v5": (
        "obs shape (9,) = [cart_x, sin(theta1), sin(theta2), cos(theta1), cos(theta2), "
        "cart_vx, theta1_dot, theta2_dot, constraint_force_0]; "
        "action shape (1,) in [-1.0, 1.0]"
    ),
    "Reacher-v5": (
        "obs shape (10,) = [cos(theta1), cos(theta2), sin(theta1), sin(theta2), target_x, target_y, "
        "theta1_dot, theta2_dot, fingertip_minus_target_x, fingertip_minus_target_y]; "
        "action shape (2,) in [-1.0, 1.0] per dim; episode 50 steps"
    ),
}


def verify_env_layout_docs(env_id: str) -> str:
    """Confirm Gymnasium v5 obs shape matches our prompt spec (runtime probe)."""
    env = gym.make(env_id)
    try:
        shape = tuple(int(x) for x in env.observation_space.shape)
        low = np.asarray(env.action_space.low, dtype=np.float64)
        high = np.asarray(env.action_space.high, dtype=np.float64)
        doc = _ENV_LAYOUT_DOCS.get(env_id, f"obs shape {shape}, action shape {low.shape}")
        if env_id == "InvertedDoublePendulum-v5" and shape != (9,):
            raise RuntimeError(f"unexpected {env_id} obs shape {shape}, expected (9,)")
        return f"{doc} (verified obs {shape}, action {low.shape}, low={low.tolist()}, high={high.tolist()})"
    finally:
        env.close()


def _task_prompt_line(task: TaskSpec, threshold: float, *, joint: bool) -> str:
    base_env = task.env_id
    layout = verify_env_layout_docs(base_env)
    gate = f"mean return across dev seeds >= {threshold}"
    if task.env_factory is not None and base_env == "InvertedPendulum-v5":
        layout += (
            "; OOD regime: same InvertedPendulum-v5 morphology under shifted dynamics "
            "(heavier effective mass, lower friction, noisy observations) — build a robust controller"
        )
    return (
        f"- {task.task_id}: {task.label} | env={base_env} | max_steps={task.max_steps} | "
        f"pass when {gate} | {layout}"
    )


def _discovery_prompt(tasks: list[TaskSpec], thresholds: dict[str, float], joint: bool) -> str:
    sig = "act(obs: np.ndarray, step: int, task_id: str)" if joint else "act(obs: np.ndarray, step: int)"
    task_lines = "\n".join(_task_prompt_line(t, thresholds[t.task_id], joint=joint) for t in tasks)
    return textwrap.dedent(
        f"""
        Write a pure Python MuJoCo policy with signature `{sig}`.
        Allowed: math, numpy as np (already in scope). No imports, no I/O, no classes.
        Use the EXACT observation indices documented below (do not guess sin/cos layout).
        Return ONLY Python inside a ```python fence defining {sig.split('(')[0]}.
        Tasks:
        {task_lines}
        """
    ).strip()


def _feedback_prompts_contain_test_leak(messages: list[dict[str, str]]) -> bool:
    leak_markers = ("held-out", "test seeds", "[test]", "seeds 100")
    for msg in messages:
        if msg.get("role") != "user":
            continue
        body = msg.get("content", "").lower()
        if any(m in body for m in leak_markers):
            return True
        if "100..104" in body or "100-104" in body:
            return True
    return False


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
    messages: list[dict[str, str]] = [
        {"role": "system", "content": "You are a roboticist writing minimal MuJoCo policies."},
        {"role": "user", "content": _discovery_prompt(tasks, thresholds, joint)},
    ]
    records: list[IterationRecord] = []
    tokens_total = {"prompt_tokens": 0, "completion_tokens": 0}
    best_code: str | None = None
    passing_assistant_text: str | None = None
    passing_dev_stats: RolloutStats | None = None

    for it in range(max_iters):
        text, usage = client.complete(messages)
        for k, v in usage.items():
            tokens_total[k] = tokens_total.get(k, 0) + v
        code = extract_python_code(text)
        err = None
        try:
            pd, dev_s = evaluate_on_seeds(
                code, tasks, joint=joint, thresholds=thresholds, seeds=DEV_SEEDS
            )
            passed = pd
        except Exception as exc:
            pd = passed = False
            dev_s = None
            err = str(exc)
        records.append(
            IterationRecord(
                phase="discovery",
                iteration=it,
                code=code,
                passed_dev=pd,
                passed_test=False,
                passed=passed,
                stats_dev=dev_s,
                stats_test=None,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                error=err,
            )
        )
        if passed:
            best_code = code
            passing_assistant_text = text
            passing_dev_stats = dev_s
            break
        feedback = err or _format_feedback(dev_s, "dev")
        messages.append({"role": "assistant", "content": text})
        messages.append(
            {
                "role": "user",
                "content": f"Policy failed dev gates (seeds 0-4 only). Details:\n{feedback}\nRewrite shorter/better code.",
            }
        )

    if best_code is None:
        last_code = records[-1].code if records else ""
        return SolverResult(name, last_code, False, None, records, tokens_total)

    messages.append({"role": "assistant", "content": passing_assistant_text or f"```python\n{best_code}\n```"})
    messages.append(
        {
            "role": "user",
            "content": (
                "The policy above passes dev seeds 0-4:\n"
                f"{_format_feedback(passing_dev_stats, 'dev')}\n"
                "Minimize code length while preserving the SAME dev-seed behavior. "
                "Return shorter ```python``` only."
            ),
        }
    )
    for mit in range(min_iters):
        text, usage = client.complete(messages)
        for k, v in usage.items():
            tokens_total[k] = tokens_total.get(k, 0) + v
        code = extract_python_code(text)
        err = None
        try:
            pd, dev_s = evaluate_on_seeds(
                code, tasks, joint=joint, thresholds=thresholds, seeds=DEV_SEEDS
            )
            passed = pd and len(code) < len(best_code)
        except Exception as exc:
            pd = passed = False
            dev_s = None
            err = str(exc)
        records.append(
            IterationRecord(
                phase="minimize",
                iteration=mit,
                code=code,
                passed_dev=pd,
                passed_test=False,
                passed=passed,
                stats_dev=dev_s,
                stats_test=None,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                error=err,
            )
        )
        if passed:
            best_code = code
        messages.append({"role": "assistant", "content": text})
        if passed:
            messages.append({"role": "user", "content": "Good, even shorter if possible while still passing on dev seeds 0-4."})
        else:
            feedback = err or _format_feedback(dev_s, "dev")
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Rejected on dev seeds ({err or 'did not pass or not shorter'}). "
                        f"{feedback}\nTry again, shorter but passing on dev only."
                    ),
                }
            )

    assert not _feedback_prompts_contain_test_leak(messages)

    pd, _dev_final = evaluate_on_seeds(best_code, tasks, joint=joint, thresholds=thresholds, seeds=DEV_SEEDS)
    pt, _test_final = evaluate_on_seeds(best_code, tasks, joint=joint, thresholds=thresholds, seeds=TEST_SEEDS)
    passed_final = pd and pt
    complexity = solver_complexity(best_code) if passed_final else None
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
    if (
        solver_a.passed
        and solver_b.passed
        and solver_joint.passed
        and solver_a.complexity is not None
        and solver_b.complexity is not None
        and solver_joint.complexity is not None
    ):
        sa = solver_a.complexity.gzip_bytes
        sb = solver_b.complexity.gzip_bytes
        sab = solver_joint.complexity.gzip_bytes
        i_emp = empirical_solver_mi(sa, sb, sab)
        denom = min(sa, sb)
        normalized = float(i_emp / denom) if denom > 0 else None
    else:
        i_emp = None
        normalized = None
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
        comp = sr.complexity
        return {
            "name": sr.name,
            "code": sr.code,
            "passed": sr.passed,
            "gzip_bytes": None if comp is None else comp.gzip_bytes,
            "source_bytes": None if comp is None else comp.source_bytes,
            "ast_nodes": None if comp is None else comp.ast_nodes,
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

    colors = {
        "a": "#1f77b4",
        "b": "#ff7f0e",
        "ab": "#9467bd",
        "mi": "#d62728",
    }
    labels = [r.pair_id for r in results]
    x = np.arange(len(labels))
    width = 0.18
    fig, ax = plt.subplots(figsize=(11, 5.5))

    def _bytes(sr: SolverResult) -> float | None:
        if sr.passed and sr.complexity is not None:
            return float(sr.complexity.gzip_bytes)
        return None

    for i, r in enumerate(results):
        group_x = x[i]
        vals = [
            ("|solver(A)|", _bytes(r.solver_a), colors["a"], group_x - 1.5 * width),
            ("|solver(B)|", _bytes(r.solver_b), colors["b"], group_x - 0.5 * width),
            ("|solver(A,B)|", _bytes(r.solver_joint), colors["ab"], group_x + 0.5 * width),
            ("I_emp(A;B)", r.i_emp_gzip, colors["mi"], group_x + 1.5 * width),
        ]
        pair_ok = r.i_emp_gzip is not None
        if not pair_ok:
            ax.text(group_x, 0.5, "N/A", ha="center", va="bottom", fontsize=9, color="#555555")
        for _label, val, color, bx in vals:
            if val is None:
                continue
            ax.bar(bx, val, width=width, color=color, label=_label if i == 0 else None)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors["a"]),
        plt.Rectangle((0, 0), 1, 1, color=colors["b"]),
        plt.Rectangle((0, 0), 1, 1, color=colors["ab"]),
        plt.Rectangle((0, 0), 1, 1, color=colors["mi"]),
    ]
    ax.legend(
        handles,
        ["|solver(A)|", "|solver(B)|", "|solver(A,B)|", "I_emp(A;B)"],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
    )
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylabel("gzip bytes (canonical)")
    ax.set_title("Fig 5 — Empirical joint-solver MI (3B)", pad=28)
    ax.grid(True, axis="y", alpha=0.25)
    fig.subplots_adjust(top=0.82)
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
    reacher = TaskSpec("B", "Reacher", "Reacher-v5", -6.5, 50)
    return [
        ("pendulum_family", ip_nom, idp, {"A": 950.0, "B": 8000.0}),
        ("pendulum_ood_regime", ip_nom, ip_ood, {"A": 950.0, "B": 950.0}),
        ("unrelated_control", ip_nom, reacher, {"A": 950.0, "B": -6.5}),
    ]