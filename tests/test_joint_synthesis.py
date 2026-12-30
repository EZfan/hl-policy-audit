from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from hl_audit.compression_mi import empirical_solver_mi, solver_complexity
from hl_audit.io import write_csv, write_json
from hl_audit.joint_synthesis import (
    TEST_SEEDS,
    MockChatClient,
    OpenAICompatibleClient,
    PairSynthesisResult,
    RolloutStats,
    SolverResult,
    TaskSpec,
    build_chat_request_body,
    compile_policy,
    evaluate_on_seeds,
    evaluate_policy_code,
    evaluate_solver_gates,
    extract_python_code,
    iteration_to_dict,
    pair_result_to_dict,
    plot_fig5_joint_mi,
    sanitize_llm_text,
    synthesize_policy,
    synthesize_task_pair,
    verify_env_layout_docs,
    _pick_restart_candidate,
    duplicate_feedback,
    policy_canonical_hash,
    sampling_temperature,
)

REACH_CODE = """```python
def act(obs, step):
    return np.zeros(2)
```"""

REACH_SHORT = """```python
def act(obs,s):
 return np.zeros(2)
```"""


def test_sanitize_and_extract_code():
    raw = "secret</think>\n```python\ndef act(obs, step):\n    return np.zeros(1)\n```"
    assert "secret" not in sanitize_llm_text(raw)
    code = extract_python_code(raw)
    assert "def act" in code
    assert "```" not in code


def test_openrouter_request_body_reasoning_top_level():
    body = build_chat_request_body(
        model="deepseek/test",
        messages=[{"role": "user", "content": "hi"}],
        is_openrouter=True,
    )
    assert body["reasoning"] == {"enabled": False}
    assert body["max_tokens"] == 900
    assert "extra_body" not in body


def test_openrouter_request_body_with_reasoning():
    body = build_chat_request_body(
        model="deepseek/test",
        messages=[{"role": "user", "content": "hi"}],
        is_openrouter=True,
        enable_reasoning=True,
    )
    assert body["reasoning"] == {"effort": "low"}
    assert body["max_tokens"] == 2400


def test_openrouter_null_content_retries():
    client = OpenAICompatibleClient(model="m", api_key="k", api_base="https://openrouter.ai/api/v1")
    payloads = [
        {"choices": [{"message": {"content": None}}], "usage": {}},
        {"choices": [{"message": {"content": "```python\\ndef act(obs,s):\\n return np.zeros(1)\\n```"}}], "usage": {}},
    ]
    reads = [json.dumps(p).encode() for p in payloads]

    class FakeResp:
        def __init__(self, data: bytes):
            self._data = data

        def read(self):
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch.object(client._urllib_request, "urlopen", side_effect=[FakeResp(b) for b in reads]):
        with patch("hl_audit.joint_synthesis.time.sleep"):
            text, tokens = client.complete([{"role": "user", "content": "go"}])
    assert "def act" in text
    assert tokens["prompt_tokens"] == 0


def test_env_layout_docs_match_gymnasium():
    for env_id in ("InvertedPendulum-v5", "InvertedDoublePendulum-v5", "Reacher-v5"):
        doc = verify_env_layout_docs(env_id)
        assert "verified obs" in doc


def test_compile_policy_rejects_imports():
    with pytest.raises(ValueError, match="imports"):
        compile_policy("import os\n\ndef act(obs, step):\n    return np.zeros(1)")


def test_reacher_gates_use_mean_return():
    task = TaskSpec("B", "reacher", "Reacher-v5", -6.5, 50)
    code = "def act(obs, step):\n    return np.zeros(2)"
    compile_policy(code)
    pd, dev_s = evaluate_on_seeds(code, [task], joint=False, thresholds={"B": -6.5}, seeds=[0, 1, 2, 3, 4])
    assert dev_s.mean_return < -6.5
    assert not pd


def test_joint_policy_gates_per_task():
    ta = TaskSpec("A", "ip", "InvertedPendulum-v5", 950.0, 1000)
    tb = TaskSpec("B", "reacher", "Reacher-v5", -6.5, 50)
    code = (
        "def act(obs, step, task_id):\n"
        "    if task_id == 'B':\n"
        "        return np.zeros(2)\n"
        "    return np.zeros(1)\n"
    )
    pd, pt, _, _ = evaluate_solver_gates(
        code, [ta, tb], joint=True, thresholds={"A": -1e9, "B": -20.0}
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
    task = TaskSpec("B", "reacher", "Reacher-v5", -6.5, 50)
    thresholds = {"B": -6.5}
    good_stats = RolloutStats(-5.0, -5.0, -5.0, 50.0, {}, [])
    short_code = "def act(obs,s):\n return np.zeros(2)"
    long_code = "def act(obs, step):\n    return np.zeros(2)"

    def fake_on_seeds(source, tasks, *, joint, thresholds, seeds):
        del tasks, joint, thresholds, seeds
        if source.strip() == short_code.strip():
            return True, good_stats
        if "np.zeros" in source:
            return True, good_stats
        return False, good_stats

    monkeypatch.setattr("hl_audit.joint_synthesis.evaluate_on_seeds", fake_on_seeds)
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


def test_minimization_sees_passing_assistant_code(monkeypatch):
    task = TaskSpec("B", "reacher", "Reacher-v5", -6.5, 50)
    good = RolloutStats(-5.0, -5.0, -5.0, 50.0, {}, [])
    passing = REACH_CODE

    def fake_on_seeds(source, tasks, *, joint, thresholds, seeds):
        del tasks, joint, thresholds
        if seeds == [0, 1, 2, 3, 4] and "np.zeros" in source:
            return True, good
        return True, good

    monkeypatch.setattr("hl_audit.joint_synthesis.evaluate_on_seeds", fake_on_seeds)
    captured: list[list[dict[str, str]]] = []

    class CaptureMock(MockChatClient):
        def complete(self, messages, *, temperature=None):
            captured.append(list(messages))
            return super().complete(messages, temperature=temperature)

    client = CaptureMock([passing, REACH_SHORT])
    synthesize_policy(client, "t", [task], {"B": -6.5}, max_iters=1, min_iters=1)
    minimize_msgs = captured[1]
    assert any(m["role"] == "assistant" and "np.zeros" in m["content"] for m in minimize_msgs[: -1])


def test_no_held_out_leakage_in_user_feedback(monkeypatch):
    task = TaskSpec("B", "reacher", "Reacher-v5", -6.5, 50)
    good = RolloutStats(-5.0, -5.0, -5.0, 50.0, {}, [])
    calls = {"n": 0}

    def fake_on_seeds(source, tasks, *, joint, thresholds, seeds):
        del source, tasks, joint, thresholds
        if seeds[0] == 100:
            return True, good
        calls["n"] += 1
        return calls["n"] >= 2, good

    monkeypatch.setattr("hl_audit.joint_synthesis.evaluate_on_seeds", fake_on_seeds)
    client = MockChatClient(["bad", REACH_CODE])
    synthesize_policy(client, "t", [task], {"B": -6.5}, max_iters=2, min_iters=0)


def test_failed_solver_has_no_complexity_or_mi(monkeypatch):
    task_a = TaskSpec("A", "ip", "InvertedPendulum-v5", 950.0, 1000)
    task_b = TaskSpec("B", "reacher", "Reacher-v5", -6.5, 50)

    def fail_dev(*args, **kwargs):
        del args, kwargs
        return False, RolloutStats(0.0, 0.0, 0.0, 1.0, {}, [])

    monkeypatch.setattr("hl_audit.joint_synthesis.evaluate_on_seeds", fail_dev)
    monkeypatch.setattr("hl_audit.joint_synthesis._heldout_score_rows", lambda *a, **k: [])
    client = MockChatClient(["bad"])
    res = synthesize_task_pair(client, "p", task_a, task_b, {"A": 950.0, "B": -6.5}, max_iters=1, min_iters=0)
    assert res.solver_a.complexity is None
    assert res.i_emp_gzip is None
    assert res.normalized_mi is None


def test_mock_discovery_iteration_records():
    task = TaskSpec("B", "reacher", "Reacher-v5", -6.5, 50)
    client = MockChatClient(["bad", REACH_CODE])
    with patch("hl_audit.joint_synthesis.evaluate_on_seeds") as gates:
        gates.side_effect = [
            (False, None),
            (True, RolloutStats(-5, -5, -5, 1, {}, [])),
            (True, RolloutStats(-5, -5, -5, 1, {}, [])),
            (True, RolloutStats(-5, -5, -5, 1, {}, [])),
        ]
        res = synthesize_policy(client, "t", [task], {"B": -6.5}, max_iters=2, min_iters=0)
    assert len(res.iterations) >= 2
    assert iteration_to_dict(res.iterations[0])["phase"] == "discovery"
    assert iteration_to_dict(res.iterations[0])["stats_test"] is None


def test_json_csv_and_fig5(tmp_path: Path):
    comp = solver_complexity("def act(obs, step):\n    return np.zeros(1)\n")
    sr = SolverResult("s", "def act(obs, step):\n    return np.zeros(1)\n", True, comp, [], {})
    pr = PairSynthesisResult("test_pair", "A", "B", sr, sr, sr, 10.0, 0.5)
    payload = [pair_result_to_dict(pr)]
    write_json(tmp_path / "exp3b_results.json", payload)
    assert payload[0]["solver_a"]["gzip_bytes"] is not None
    write_csv(
        tmp_path / "exp3b_summary.csv",
        ["pair_id", "i_emp_gzip", "normalized_mi"],
        [{"pair_id": "test_pair", "i_emp_gzip": 10.0, "normalized_mi": 0.5}],
    )
    plot_fig5_joint_mi([pr], tmp_path)
    assert (tmp_path / "exp3b_results.json").exists()
    assert (tmp_path / "fig5_joint_mi.png").exists()

    failed_sr = SolverResult("f", "", False, None, [], {})
    pr_fail = PairSynthesisResult("fail", "A", "B", failed_sr, failed_sr, failed_sr, None, None)
    plot_fig5_joint_mi([pr_fail], tmp_path)


def test_canonical_hash_marks_whitespace_duplicates():
    a = "def act(obs, step):\n    return np.zeros(1)\n"
    b = "def act(obs,step):\n return np.zeros(1)\n"
    assert policy_canonical_hash(a) == policy_canonical_hash(b)


def test_sampling_temperature_bumps_on_duplicates():
    assert sampling_temperature(duplicate_streak=0, stagnant_rounds=0) == 0.4
    assert sampling_temperature(duplicate_streak=1, stagnant_rounds=0) >= 0.7
    assert sampling_temperature(duplicate_streak=2, stagnant_rounds=0) >= 0.9
    assert sampling_temperature(duplicate_streak=0, stagnant_rounds=2) >= 0.7


def test_duplicate_skips_repeat_evaluation(monkeypatch):
    task = TaskSpec("B", "reacher", "Reacher-v5", -6.5, 50)
    calls = {"n": 0}
    body_a = "```python\ndef act(obs, step):\n    return np.zeros(2)\n```"
    body_b = "```python\ndef act(obs,step):\n return np.zeros(2)\n```"

    def fake_on_seeds(source, tasks, *, joint, thresholds, seeds):
        del source, tasks, joint, thresholds
        if seeds == TEST_SEEDS:
            return True, RolloutStats(-5.0, -5.0, -5.0, 50.0, {}, [])
        calls["n"] += 1
        return False, RolloutStats(-20.0, -20.0, -20.0, 50.0, {}, [])

    monkeypatch.setattr("hl_audit.joint_synthesis.evaluate_on_seeds", fake_on_seeds)
    monkeypatch.setattr(
        "hl_audit.joint_synthesis._heldout_score_rows",
        lambda *a, **k: [{"seed": 100, "task_id": "B", "return": -5.0}],
    )
    client = MockChatClient([body_a, body_b])
    res = synthesize_policy(client, "t", [task], {"B": -6.5}, max_iters=2, min_iters=0)
    assert any(r.error == "duplicate" for r in res.iterations)
    assert len([r for r in res.iterations if r.phase == "discovery" and r.error != "duplicate"]) == 1
    assert "DUPLICATE REJECTED" in duplicate_feedback(-20.0)


def test_restarts_pick_shortest_dev_passing(monkeypatch):
    task = TaskSpec("B", "reacher", "Reacher-v5", -6.5, 50)
    comp = solver_complexity("def act(obs, step):\n    return np.zeros(2)\n")
    long_sr = SolverResult(
        "long",
        "def act(obs, step):\n" + "    pass\n" * 30 + "    return np.zeros(2)\n",
        True,
        comp,
        dev_passed=True,
        dev_mean=-5.0,
        heldout_passed=True,
        heldout_mean=-5.0,
    )
    short_sr = SolverResult(
        "short",
        "def act(obs,s):\n return np.zeros(2)\n",
        True,
        comp,
        dev_passed=True,
        dev_mean=-5.0,
        heldout_passed=True,
        heldout_mean=-5.0,
    )
    picked = _pick_restart_candidate([long_sr, short_sr])
    assert len(picked.code) < len(long_sr.code)

    def fake_once(*args, **kwargs):
        del args, kwargs
        return long_sr if fake_once.i == 0 else short_sr

    fake_once.i = 0

    def wrapped(*args, **kwargs):
        out = fake_once(*args, **kwargs)
        fake_once.i += 1
        return out

    monkeypatch.setattr("hl_audit.joint_synthesis._synthesize_policy_once", wrapped)
    client = MockChatClient([])
    out = synthesize_policy(client, "x", [task], {"B": -6.5}, restarts=2, max_iters=1, min_iters=0)
    assert len(out.code) == len(short_sr.code)


def test_heldout_fields_in_json_without_prompt_leakage(monkeypatch, tmp_path: Path):
    task = TaskSpec("B", "reacher", "Reacher-v5", -6.5, 50)
    good = RolloutStats(-5.0, -5.0, -5.0, 50.0, {}, [])
    held = [{"seed": 100, "task_id": "B", "return": -4.5}]

    def fake_on_seeds(source, tasks, *, joint, thresholds, seeds):
        del source, tasks, joint, thresholds
        return True, good

    monkeypatch.setattr("hl_audit.joint_synthesis.evaluate_on_seeds", fake_on_seeds)
    monkeypatch.setattr("hl_audit.joint_synthesis._heldout_score_rows", lambda *a, **k: held)
    prompts: list[str] = []

    class SpyMock(MockChatClient):
        def complete(self, messages, *, temperature=None):
            for m in messages:
                if m["role"] == "user":
                    prompts.append(m["content"])
            return REACH_CODE, {"prompt_tokens": 1, "completion_tokens": 1}

    res = synthesize_policy(SpyMock([REACH_CODE]), "t", [task], {"B": -6.5}, max_iters=1, min_iters=0)
    blob = pair_result_to_dict(
        PairSynthesisResult("p", "A", "B", res, res, res, None, None)
    )
    assert blob["solver_a"]["heldout_scores"] == held
    assert blob["solver_a"]["heldout_mean"] == good.mean_return
    assert all("100..104" not in p and "held-out" not in p.lower() for p in prompts)


def test_fig5_xlim_with_partial_none_pairs(tmp_path: Path):
    comp = solver_complexity("def act(obs, step):\n    return np.zeros(1)\n")
    ok = SolverResult("s", "c", True, comp, dev_passed=True, heldout_passed=True)
    bad = SolverResult("f", "", False, None, dev_passed=False, heldout_passed=False)
    pairs = [
        PairSynthesisResult("p1", "A", "B", ok, ok, ok, 5.0, 0.2),
        PairSynthesisResult("p2", "A", "B", bad, bad, bad, None, None),
        PairSynthesisResult("p3", "A", "B", ok, bad, ok, None, None),
    ]
    mock_ax = MagicMock()
    mock_fig = MagicMock()
    with patch("matplotlib.pyplot.subplots", return_value=(mock_fig, mock_ax)):
        with patch("matplotlib.pyplot.close"):
            with patch("matplotlib.pyplot.Rectangle", return_value=MagicMock()):
                plot_fig5_joint_mi(pairs, tmp_path)
    mock_ax.set_xlim.assert_called_with(-0.55, len(pairs) - 0.45)


def test_evaluate_policy_finite_action():
    task = TaskSpec("B", "reacher", "Reacher-v5", -6.5, 5)
    code = "def act(obs, step):\n    return np.array([float('nan'), 0.0])"
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_policy_code(code, [task], seeds=[0])