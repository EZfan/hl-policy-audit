"""Algorithmic mutual information / NCD matrix for HL v2 policy sources."""

from __future__ import annotations

import ast
import gzip
import inspect
import lzma
import textwrap
import zlib
from dataclasses import dataclass

from envpool.mujoco.gym import heuristic as hl_heuristic

from hl_audit.checkpoints import ALL11_ENVS

POLICY_CLASSES: dict[str, type] = {
    env: {
        "Ant-v5": hl_heuristic.Ant,
        "HalfCheetah-v5": hl_heuristic.HalfCheetah,
        "Hopper-v5": hl_heuristic.Hopper,
        "Humanoid-v5": hl_heuristic.Humanoid,
        "HumanoidStandup-v5": hl_heuristic.HumanoidStandup,
        "InvertedDoublePendulum-v5": hl_heuristic.InvertedDoublePendulum,
        "InvertedPendulum-v5": hl_heuristic.InvertedPendulum,
        "Pusher-v5": hl_heuristic.Pusher,
        "Reacher-v5": hl_heuristic.Reacher,
        "Swimmer-v5": hl_heuristic.Swimmer,
        "Walker2d-v5": hl_heuristic.Walker2d,
    }[env]
    for env in ALL11_ENVS
}

MORPHOLOGY_ORDER: list[str] = [
    "Humanoid-v5",
    "HumanoidStandup-v5",
    "Walker2d-v5",
    "Hopper-v5",
    "Ant-v5",
    "HalfCheetah-v5",
    "InvertedPendulum-v5",
    "InvertedDoublePendulum-v5",
    "Reacher-v5",
    "Pusher-v5",
    "Swimmer-v5",
]


class _StripDocstrings(ast.NodeTransformer):
    def visit(self, node: ast.AST) -> ast.AST:
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Module,
            ),
        ):
            node.body = [
                n
                for n in node.body
                if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
            ]
        return self.generic_visit(node)


class _AlphaRenamer(ast.NodeTransformer):
    def __init__(self) -> None:
        self._counter = 0
        self._map: dict[str, str] = {}
        self._builtin = set(dir(__builtins__)) | {"self", "np", "math"}

    def _rename(self, name: str) -> str:
        if name in self._builtin or name.startswith("_"):
            return name
        if name not in self._map:
            self._map[name] = f"v{self._counter}"
            self._counter += 1
        return self._map[name]

    def visit_Name(self, node: ast.Name) -> ast.Name:
        node.id = self._rename(node.id)
        return node


def policy_call_source(env_id: str) -> str:
    cls = POLICY_CLASSES[env_id]
    return textwrap.dedent(inspect.getsource(cls.__call__))


@dataclass(frozen=True)
class SolverComplexity:
    """Canonical |solver| metrics (alpha-renamed AST, gzip level 9, mtime=0)."""

    source_bytes: int
    gzip_bytes: int
    ast_nodes: int


def solver_complexity(source: str) -> SolverComplexity:
    canon = canonicalize_source(source, alpha_rename=True)
    tree = ast.parse(canon.decode("utf-8"))
    return SolverComplexity(
        source_bytes=len(canon),
        gzip_bytes=_gzip_len(canon),
        ast_nodes=sum(1 for _ in ast.walk(tree)),
    )


def empirical_solver_mi(size_a: int, size_b: int, size_joint: int) -> float:
    return float(size_a + size_b - size_joint)


def canonicalize_source(src: str, *, alpha_rename: bool = False) -> bytes:
    tree = ast.parse(src)
    tree = _StripDocstrings().visit(tree)
    ast.fix_missing_locations(tree)
    if alpha_rename:
        tree = _AlphaRenamer().visit(tree)
        ast.fix_missing_locations(tree)
    return ast.unparse(tree).encode("utf-8")


def _gzip_len(data: bytes) -> int:
    return len(gzip.compress(data, compresslevel=9, mtime=0))


def _zlib_len(data: bytes) -> int:
    return len(zlib.compress(data, level=9))


def _lzma_len(data: bytes) -> int:
    return len(lzma.compress(data, preset=9))


@dataclass(frozen=True)
class CompressorLengths:
    gzip: int
    zlib: int
    lzma: int


def compressed_lengths(data: bytes) -> CompressorLengths:
    return CompressorLengths(_gzip_len(data), _zlib_len(data), _lzma_len(data))


def joint_bytes(a: bytes, b: bytes) -> bytes:
    return a + b"\n\n# ---\n\n" + b


def sym_joint_len(a: bytes, b: bytes, compressor: str = "gzip") -> int:
    j1 = joint_bytes(a, b)
    j2 = joint_bytes(b, a)
    fn = {"gzip": _gzip_len, "zlib": _zlib_len, "lzma": _lzma_len}[compressor]
    return int(0.5 * (fn(j1) + fn(j2)))


def mutual_information(c_a: int, c_b: int, c_ab: int) -> float:
    return float(c_a + c_b - c_ab)


def ncd(c_a: int, c_b: int, c_ab: int) -> float:
    denom = max(c_a, c_b)
    if denom == 0:
        return 0.0
    return float(c_ab - min(c_a, c_b)) / float(denom)


@dataclass
class PairMetrics:
    env_a: str
    env_b: str
    c_a_gzip: int
    c_b_gzip: int
    c_joint_gzip: int
    mi_gzip: float
    ncd_gzip: float
    c_a_gzip_alpha: int
    c_b_gzip_alpha: int
    c_joint_gzip_alpha: int
    mi_gzip_alpha: float
    ncd_gzip_alpha: float
    ncd_zlib: float
    mi_zlib: float
    mi_lzma: float
    ncd_lzma: float
    ncd_lzma_alpha: float


def _corpus_for_env(env_id: str) -> tuple[bytes, bytes]:
    src = policy_call_source(env_id)
    return (
        canonicalize_source(src, alpha_rename=False),
        canonicalize_source(src, alpha_rename=True),
    )


def build_corpus(envs: list[str]) -> dict[str, tuple[bytes, bytes]]:
    return {e: _corpus_for_env(e) for e in envs}


def compute_pair_from_corpus(
    env_a: str,
    env_b: str,
    corpus: dict[str, tuple[bytes, bytes]],
) -> PairMetrics:
    raw_a, alpha_a = corpus[env_a]
    raw_b, alpha_b = corpus[env_b]
    c_a = _gzip_len(raw_a)
    c_b = _gzip_len(raw_b)
    c_ab = sym_joint_len(raw_a, raw_b, "gzip")
    c_a_a = _gzip_len(alpha_a)
    c_b_a = _gzip_len(alpha_b)
    c_ab_a = sym_joint_len(alpha_a, alpha_b, "gzip")
    c_ab_z = sym_joint_len(raw_a, raw_b, "zlib")
    c_a_z, c_b_z = _zlib_len(raw_a), _zlib_len(raw_b)
    c_ab_l = sym_joint_len(raw_a, raw_b, "lzma")
    c_a_l, c_b_l = _lzma_len(raw_a), _lzma_len(raw_b)
    c_a_la, c_b_la = _lzma_len(alpha_a), _lzma_len(alpha_b)
    c_ab_la = sym_joint_len(alpha_a, alpha_b, "lzma")
    return PairMetrics(
        env_a=env_a,
        env_b=env_b,
        c_a_gzip=c_a,
        c_b_gzip=c_b,
        c_joint_gzip=c_ab,
        mi_gzip=mutual_information(c_a, c_b, c_ab),
        ncd_gzip=ncd(c_a, c_b, c_ab),
        c_a_gzip_alpha=c_a_a,
        c_b_gzip_alpha=c_b_a,
        c_joint_gzip_alpha=c_ab_a,
        mi_gzip_alpha=mutual_information(c_a_a, c_b_a, c_ab_a),
        ncd_gzip_alpha=ncd(c_a_a, c_b_a, c_ab_a),
        ncd_zlib=ncd(c_a_z, c_b_z, c_ab_z),
        mi_zlib=mutual_information(c_a_z, c_b_z, c_ab_z),
        mi_lzma=mutual_information(c_a_l, c_b_l, c_ab_l),
        ncd_lzma=ncd(c_a_l, c_b_l, c_ab_l),
        ncd_lzma_alpha=ncd(c_a_la, c_b_la, c_ab_la),
    )


def compute_pair(env_a: str, env_b: str) -> PairMetrics:
    corpus = build_corpus([env_a, env_b])
    return compute_pair_from_corpus(env_a, env_b, corpus)


def _jkey(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def compute_matrix(envs: list[str] | None = None, *, with_lzma: bool = False) -> list[PairMetrics]:
    order = envs or list(MORPHOLOGY_ORDER)
    corpus = build_corpus(order)
    gzip_len = {e: (_gzip_len(corpus[e][0]), _gzip_len(corpus[e][1])) for e in order}
    zlib_len = {e: (_zlib_len(corpus[e][0]), _zlib_len(corpus[e][1])) for e in order}
    lzma_len: dict[str, tuple[int, int]] | None = None
    if with_lzma:
        lzma_len = {e: (_lzma_len(corpus[e][0]), _lzma_len(corpus[e][1])) for e in order}
    keys = {_jkey(a, b) for a in order for b in order}
    joint_kinds = ("gzip", "gzip_a", "zlib", "lzma", "lzma_a") if with_lzma else ("gzip", "gzip_a", "zlib")
    joint: dict[str, dict[tuple[str, str], int]] = {kind: {} for kind in joint_kinds}
    for a, b in keys:
        ra, aa = corpus[a][0], corpus[a][1]
        rb, ab = corpus[b][0], corpus[b][1]
        joint["gzip"][(a, b)] = sym_joint_len(ra, rb, "gzip")
        joint["gzip_a"][(a, b)] = sym_joint_len(aa, ab, "gzip")
        joint["zlib"][(a, b)] = sym_joint_len(ra, rb, "zlib")
        if with_lzma:
            joint["lzma"][(a, b)] = sym_joint_len(ra, rb, "lzma")
            joint["lzma_a"][(a, b)] = sym_joint_len(aa, ab, "lzma")

    nan = float("nan")
    out: list[PairMetrics] = []
    for env_a in order:
        for env_b in order:
            k = _jkey(env_a, env_b)
            c_a, c_a_a = gzip_len[env_a]
            c_b, c_b_a = gzip_len[env_b]
            c_ab = joint["gzip"][k]
            c_ab_a = joint["gzip_a"][k]
            c_a_z, _ = zlib_len[env_a]
            c_b_z, _ = zlib_len[env_b]
            c_ab_z = joint["zlib"][k]
            if with_lzma and lzma_len is not None:
                c_a_l, c_a_la = lzma_len[env_a]
                c_b_l, c_b_la = lzma_len[env_b]
                c_ab_l = joint["lzma"][k]
                c_ab_la = joint["lzma_a"][k]
                mi_lz = mutual_information(c_a_l, c_b_l, c_ab_l)
                ncd_lz = ncd(c_a_l, c_b_l, c_ab_l)
                ncd_lz_a = ncd(c_a_la, c_b_la, c_ab_la)
            else:
                mi_lz = ncd_lz = ncd_lz_a = nan
            out.append(
                PairMetrics(
                    env_a=env_a,
                    env_b=env_b,
                    c_a_gzip=c_a,
                    c_b_gzip=c_b,
                    c_joint_gzip=c_ab,
                    mi_gzip=mutual_information(c_a, c_b, c_ab),
                    ncd_gzip=ncd(c_a, c_b, c_ab),
                    c_a_gzip_alpha=c_a_a,
                    c_b_gzip_alpha=c_b_a,
                    c_joint_gzip_alpha=c_ab_a,
                    mi_gzip_alpha=mutual_information(c_a_a, c_b_a, c_ab_a),
                    ncd_gzip_alpha=ncd(c_a_a, c_b_a, c_ab_a),
                    ncd_zlib=ncd(c_a_z, c_b_z, c_ab_z),
                    mi_zlib=mutual_information(c_a_z, c_b_z, c_ab_z),
                    mi_lzma=mi_lz,
                    ncd_lzma=ncd_lz,
                    ncd_lzma_alpha=ncd_lz_a,
                )
            )
    return out