from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from hl_audit.compression_mi import empirical_solver_mi, solver_complexity
from hl_audit.io import write_csv, write_json
from hl_audit.joint_synthesis import (
    MockChatClient,
    PairSynthesisResult,
    RolloutStats,
    TaskSpec,
    compile_policy,
    evaluate_policy_code,
    evaluate_solver_gates,
    extract_python_code,
    iteration_to_dict,
    pair_result_to_dict,
    plot_fig5_joint_mi,
    sanitize_llm_text,
    synthesize_policy,
)

REACH_CODE = """```python
def act(obs, step):
    return np.zeros(2)
```"""

REACH_SHORT = """```python
def act(obs,s):
 return np.zeros(2)
```"""

JOINT_CODE = """```python
def act(obs, step, task_id):
    if task_id == "B":
        return np.zeros(2)
    return np.zeros(1)
```"""

JOINT_SHORT = """```python
def act(o,s,t):
 return np.zeros(2 if t=='B' else 1)
```"""


def test_sanitize_and_extract_code():
    raw = "secret</think>\n```python\ndef act(obs, step):\n    return np.zeros(1)\n```"
    assert "secret" not in sanitize_llm_text(raw)
    code = extract_python_code(raw)
    assert "def act" in code
    assert "```" not in code


def test_compile_policy_rejects_imports():
    with pytest.raises(ValueError, match="imports"):
        compile_policy("import os\n\ndef act(obs, step):\n    return np.zeros(1)")


def test_reacher_zero_policy_passes_gates():
    task = TaskSpec("B", "reacher", "Reacher-v5", -25.0, 50)
    code = "def act(obs, step):\n    return np.zeros(2)"
    compile_policy(code)
    pd, pt, dev_s, test_s = evaluate_solver_gates(code, [task], joint=False, thresholds={"B": -25.0})
    assert pd and pt
    assert dev_s.min_return >= -25.0
    assert test_s.min_return >= -25.0


def test_joint_policy_gates_per_task():
    ta = TaskSpec("A", "ip", "InvertedPendulum-v5", 950.0, 1000)
    tb = TaskSpec("B", "reacher", "Reacher-v5", -25.0, 50)
    code = (
        "def act(obs, step, task_id):\n"
        "    if task_id == 'B':\n"
        "        return np.zeros(2)\n"
        "    return np.zeros(1)\n"
    )
    pd, pt, _, _ = evaluate_solver_gates(
        code, [ta, tb], joint=True, thresholds={"A": -1e9, "B": -25.0}
    )
    assert pd and pt


def test_solver_complexity_and_mi():
    long_src = "def act(obs, step):\n    variable_name_xyz = 1\n    return np.zeros(1)\n"
    short_src = "def act(obs, step):\n    return np.zeros(1)\n"
    c_long = solver_complexity(long_src)
    c_short = solver_complexity(short_src)
    assert c_short.gzip_bytes <= c_long.gzip_bytes
    mi = empirical_solver_mi(100, 80, 150)
    assert mi == 30.0


def test_minimization_keeps_strictly_shorter_passing_code(monkeypatch):
    task = TaskSpec("B", "reacher", "Reacher-v5", -25.0, 50)
    thresholds = {"B": -25.0}
    good_stats = RolloutStats(0.0, 0.0, 0.0, 50.0, {}, [])
    short_code = "def act(obs,s):\n return np.zeros(2)"
    long_code = "def act(obs, step):\n    return np.zeros(2)"

    call = {"n": 0}

    def fake_gates(source, tasks, *, joint, thresholds):
        del tasks, joint, thresholds
        if source.strip() == short_code.strip():
            return True, True, good_stats, good_stats
        if "np.zeros" in source:
            return True, True, good_stats, good_stats
        return False, False, good_stats, good_stats

    monkeypatch.setattr("hl_audit.joint_synthesis.evaluate_solver_gates", fake_gates)
    client = MockChatClient(
        [
            REACH_CODE,
            REACH_SHORT,
            "```python\n" + short_code + "\n```",
        ]
    )
    result = synthesize_policy(client, "reach", [task], thresholds, max_iters=1, min_iters=2)
    assert result.passed
    assert len(result.code) <= len(long_code)


def test_mock_discovery_iteration_records():
    task = TaskSpec("B", "reacher", "Reacher-v5", -25.0, 50)
    client = MockChatClient(["bad", REACH_CODE])
    with patch("hl_audit.joint_synthesis.evaluate_solver_gates") as gates:
        gates.side_effect = [
            (False, False, None, None),
            (True, True, RolloutStats(0, 0, 0, 1, {}, []), RolloutStats(0, 0, 0, 1, {}, [])),
            (True, True, RolloutStats(0, 0, 0, 1, {}, []), RolloutStats(0, 0, 0, 1, {}, [])),
        ]
        res = synthesize_policy(client, "t", [task], {"B": -25.0}, max_iters=2, min_iters=0)
    assert len(res.iterations) >= 2
    assert iteration_to_dict(res.iterations[0])["phase"] == "discovery"


def test_json_csv_and_fig5(tmp_path: Path):
    from hl_audit.joint_synthesis import SolverResult

    comp = solver_complexity("def act(obs, step):\n    return np.zeros(1)\n")
    sr = SolverResult("s", "def act(obs, step):\n    return np.zeros(1)\n", True, comp, [], {})
    pr = PairSynthesisResult("test_pair", "A", "B", sr, sr, sr, 10.0, 0.5)
    payload = [pair_result_to_dict(pr)]
    write_json(tmp_path / "exp3b_results.json", payload)
    write_csv(
        tmp_path / "exp3b_summary.csv",
        ["pair_id", "i_emp_gzip", "normalized_mi"],
        [{"pair_id": "test_pair", "i_emp_gzip": 10.0, "normalized_mi": 0.5}],
    )
    plot_fig5_joint_mi([pr], tmp_path)
    assert (tmp_path / "exp3b_results.json").exists()
    assert (tmp_path / "exp3b_summary.csv").exists()
    assert (tmp_path / "fig5_joint_mi.png").exists()
    assert (tmp_path / "fig5_joint_mi.pdf").exists()


def test_evaluate_policy_finite_action():
    task = TaskSpec("B", "reacher", "Reacher-v5", -25.0, 5)
    code = "def act(obs, step):\n    return np.array([float('nan'), 0.0])"
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_policy_code(code, [task], seeds=[0])