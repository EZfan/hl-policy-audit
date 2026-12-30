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


def _parse_g_on(test: ast.AST) -> str | None:
    if not isinstance(test, ast.Call):
        return None
    func = test.func
    if not isinstance(func, ast.Attribute) or func.attr != "on":
        return None
    if not isinstance(func.value, ast.Name) or func.value.id != "g":
        return None
    if len(test.args) != 1 or not isinstance(test.args[0], ast.Constant):
        return None
    if not isinstance(test.args[0].value, str):
        return None
    return test.args[0].value


class _GateFolder(ast.NodeTransformer):
    """Specialize ``if g.on(block):`` branches for disabled ablation blocks."""

    def __init__(self, disabled: frozenset[str]) -> None:
        self.disabled = disabled

    def visit_If(self, node: ast.If) -> list[ast.stmt] | ast.AST:
        self.generic_visit(node)
        block = _parse_g_on(node.test)
        if block is None:
            return node
        if block in self.disabled:
            return list(node.orelse)
        return list(node.body)

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        self.generic_visit(node)
        block = _parse_g_on(node.test)
        if block is None:
            return node
        if block in self.disabled:
            return node.orelse
        return node.body


def specialized_call_source(env_id: str, disabled: frozenset[str]) -> bytes:
    cls = INSTRUMENTED[env_id][0]
    raw = textwrap.dedent(inspect.getsource(cls.__call__))
    tree = ast.parse(raw)
    folded = _GateFolder(disabled).visit(tree)
    if isinstance(folded, list):
        tree = ast.Module(body=folded, type_ignores=[])
    ast.fix_missing_locations(tree)
    return ast.unparse(tree).encode("utf-8")


def measure_complexity(env_id: str, disabled: tuple[str, ...]) -> ComplexityStats:
    dis = frozenset(disabled)
    src = specialized_call_source(env_id, dis)
    gz = gzip.compress(src, mtime=0)
    tree = ast.parse(src.decode("utf-8"))
    nodes = sum(1 for _ in ast.walk(tree))
    return ComplexityStats(
        source_bytes=len(src),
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