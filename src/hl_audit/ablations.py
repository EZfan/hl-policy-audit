"""Ablation registry, complexity metrics, and policy factories."""

from __future__ import annotations

import ast
import gzip
import inspect
import textwrap
from dataclasses import dataclass

from hl_audit.ablation.gate import AblationGate
from hl_audit.ablation.instrumented import CORE_BLOCKS, INSTRUMENTED


@dataclass(frozen=True)
class ComplexityStats:
    source_bytes: int
    gzip_bytes: int
    ast_nodes: int
    disabled_blocks: tuple[str, ...]


def policy_source(obj: object) -> str:
    return textwrap.dedent(inspect.getsource(obj.__class__.__call__))


def measure_complexity(callable_obj: object, disabled: tuple[str, ...]) -> ComplexityStats:
    tree = ast.parse(inspect.getsource(callable_obj.__class__))
    without_comments = ast.unparse(tree).encode("utf-8")
    gz = gzip.compress(without_comments)
    nodes = sum(1 for _ in ast.walk(tree))
    return ComplexityStats(
        source_bytes=len(without_comments),
        gzip_bytes=len(gz),
        ast_nodes=nodes,
        disabled_blocks=disabled,
    )


def make_ablated_policy(env_id: str, disabled: frozenset[str]):
    cls, _blocks = INSTRUMENTED[env_id]
    gate = AblationGate(disabled=disabled)
    return cls(gate)


def ablation_variants(env_id: str) -> list[tuple[str, frozenset[str]]]:
    _, blocks = INSTRUMENTED[env_id]
    variants: list[tuple[str, frozenset[str]]] = [("full", frozenset())]
    for b in blocks:
        variants.append((f"knockout_{b}", frozenset({b})))
    core_disable = CORE_BLOCKS[env_id]
    variants.append(("core_only", core_disable))
    return variants