from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from hl_audit.figure_ood_repair import plot_fig6_ood_repair
from hl_audit.joint_synthesis import build_chat_request_body
from hl_audit.ood_repair import (
    BLIND_SEEDS,
    EMAFilteredPolicy,
    EMARow,
    EXP4B_TEST_CONDITIONS,
    EXP4B_TRAIN_CONDITIONS,
    compile_refined_hl,
    refine_hl_policy,
    harsh_test_condition_names,
    mild_train_condition_names,
)


def test_ema_filter_step_and_reset():
    calls: list[np.ndarray] = []

    def inner(obs, step):
        calls.append(np.asarray(obs, dtype=np.float64).copy())
        return np.zeros(1)

    pol = EMAFilteredPolicy(inner, alpha=0.5)
    pol.on_reset()
    pol(np.array([1.0, 0.0]), 0)
    pol(np.array([3.0, 0.0]), 1)
    assert np.allclose(calls[0], [1.0, 0.0])
    assert np.allclose(calls[1], [2.0, 0.0])
    pol.on_reset()
    pol(np.array([5.0, 1.0]), 0)
    assert np.allclose(calls[2], [5.0, 1.0])


def test_train_test_ood_disjoint():
    overlap = mild_train_condition_names() & harsh_test_condition_names()
    assert overlap == {"nominal"}
    assert "mass_0.75x" in mild_train_condition_names()
    assert "mass_0.5x" in harsh_test_condition_names()
    assert BLIND_SEEDS[0] >= 100


def test_compile_refined_hl_batch_policy():
    code = """
import numpy as np
import math
class RefinedHLPolicy:
    def __call__(self, obs, step):
        return np.zeros((obs.shape[0], 1)) * math.sqrt(1.0)
"""
    pol = compile_refined_hl(code, "Ant-v5")
    out = pol(np.zeros(4), 0)
    assert out.shape == (1,)


def test_compile_refined_hl_rejects_os():
    import pytest

    bad = "import os\nclass RefinedHLPolicy:\n    def __call__(self, obs, step):\n        return np.zeros((obs.shape[0], 1))\n"
    with pytest.raises(ValueError, match="import not allowed"):
        compile_refined_hl(bad, "Ant-v5")


def test_refine_compile_error_feeds_llm(monkeypatch):
    bad = """```python
import os
class RefinedHLPolicy:
    def __call__(self, obs, step):
        return np.zeros((obs.shape[0], 1))
```"""
    monkeypatch.setattr(
        "hl_audit.ood_repair.mean_return",
        lambda *a, **k: 100.0,
    )
    monkeypatch.setattr("hl_audit.ood_repair.policy_call_source", lambda e: "pass")
    user_prompts: list[str] = []

    class Spy:
        def __init__(self) -> None:
            self.rounds = 0

        def complete(self, messages, *, temperature=None):
            del temperature
            for m in messages:
                if m["role"] == "user":
                    user_prompts.append(m["content"])
            self.rounds += 1
            return bad, {}

    rr = refine_hl_policy(Spy(), "Ant-v5", iterations=2, max_steps=10)
    assert rr.kept_original
    assert rr.original_train_mean == 100.0
    assert any("COMPILE/RUNTIME ERROR" in p and "import not allowed" in p for p in user_prompts)


def test_refine_best_mean_initialized_to_original(monkeypatch):
    """Worse candidate must not replace original."""
    worse = """```python
class RefinedHLPolicy:
    def __call__(self, obs, step):
        return np.zeros((obs.shape[0], 1))
```"""
    train_calls = {"n": 0}

    def fake_mean(env_id, policy, condition, seeds, *, max_steps, train=False):
        del env_id, policy, condition, seeds, max_steps
        if train:
            train_calls["n"] += 1
            if train_calls["n"] <= len(EXP4B_TRAIN_CONDITIONS):
                return 96.0
            return 50.0
        return 10.0

    monkeypatch.setattr("hl_audit.ood_repair.mean_return", fake_mean)
    monkeypatch.setattr("hl_audit.ood_repair.policy_call_source", lambda e: "pass")

    class OneShot:
        def complete(self, messages, *, temperature=None):
            del messages, temperature
            return worse, {}

    rr = refine_hl_policy(OneShot(), "Ant-v5", iterations=1, max_steps=10)
    assert rr.kept_original
    assert rr.original_train_mean == 96.0
    assert rr.train_scores["nominal"] == 96.0


def test_ema_rows_from_json():
    from hl_audit.ood_repair import ema_rows_from_json

    payload = {
        "ema": [
            {
                "env": "Ant-v5",
                "alpha": 1.0,
                "condition": "nominal",
                "mean_return": 1.0,
                "retention_pct": 100.0,
                "policy": "hl_v2_ema_1.0",
            }
        ]
    }
    rows = ema_rows_from_json(payload)
    assert len(rows) == 1 and rows[0].env == "Ant-v5"


def test_refine_loop_nominal_floor_and_no_test_leakage(monkeypatch):
    good_code = """
```python
class RefinedHLPolicy:
    def __call__(self, obs, step):
        return np.zeros((obs.shape[0], 8 if obs.shape[1] > 20 else 1))
```
"""
    train_nom = 100.0
    calls = {"train": 0, "test": 0}

    def fake_mean(env_id, policy, condition, seeds, *, max_steps, train=False):
        del env_id, policy, max_steps
        if train:
            calls["train"] += 1
            assert seeds == [0, 1, 2]
            assert condition in EXP4B_TRAIN_CONDITIONS
            return train_nom if condition == "nominal" else 90.0
        calls["test"] += 1
        assert seeds == BLIND_SEEDS
        assert condition in EXP4B_TEST_CONDITIONS
        return 50.0

    monkeypatch.setattr("hl_audit.ood_repair.mean_return", fake_mean)
    monkeypatch.setattr("hl_audit.ood_repair.policy_call_source", lambda e: "def __call__(self, obs, step): pass")
    prompts: list[str] = []

    class SpyClient:
        def complete(self, messages, *, temperature=None):
            del temperature
            for m in messages:
                if m["role"] == "user":
                    prompts.append(m["content"])
            return good_code, {"prompt_tokens": 1, "completion_tokens": 1}

    rr = refine_hl_policy(SpyClient(), "Ant-v5", iterations=1, max_steps=50)
    assert calls["test"] > 0
    assert all("mass_0.5x" not in p for p in prompts)
    assert all("seeds 100" not in p.lower() for p in prompts)
    assert "test_scores" in rr.__dict__ or rr.test_scores


def test_exp4_openrouter_max_tokens_override():
    body = build_chat_request_body(
        model="m",
        messages=[],
        is_openrouter=True,
        max_tokens=3000,
    )
    assert body["max_tokens"] == 3000


def test_fig6_plot_partial(tmp_path: Path):
    ema = [
        EMARow("Ant-v5", 1.0, "obs_noise_0.05", 100, 80, "hl_v2_ema_1.0"),
        EMARow("Ant-v5", 1.0, "delay_1", 90, 70, "hl_v2_ema_1.0"),
        EMARow("Ant-v5", 0.3, "obs_noise_0.05", 95, 95, "hl_v2_ema_0.3"),
        EMARow("Ant-v5", 0.3, "delay_1", 80, 60, "hl_v2_ema_0.3"),
        EMARow("Ant-v5", float("nan"), "obs_noise_0.05", 100, 85, "deep_rl"),
        EMARow("Ant-v5", float("nan"), "delay_1", 90, 75, "deep_rl"),
    ]
    blind = [
        {
            "env": "Ant-v5",
            "original_mean_retention_pct": 70,
            "repair_4a_mean_retention_pct": 80,
            "deep_rl_mean_retention_pct": 90,
        },
        {
            "env": "Walker2d-v5",
            "original_mean_retention_pct": None,
            "repair_4a_mean_retention_pct": 65,
            "deep_rl_mean_retention_pct": 88,
        },
    ]
    with patch("matplotlib.pyplot.savefig"):
        with patch("matplotlib.pyplot.close"):
            plot_fig6_ood_repair(ema, blind, tmp_path, include_4b=False)