"""Readers of the multi-pass spatial objects must rebuild X once from counts.

The per-brain ``aligned_clustered.h5ad`` objects (``paths.ALIGNED_QUEEN`` /
``ALIGNED_WORKER``), the nine-region atlas copies made from them and the legacy
combined object store an ``X`` that went through normalize-total + log1p two or
three times. A script that loads one and reads ``X`` as expression gets
compressed values that still look like plausible numbers.

``test_every_load_of_a_multi_pass_object_is_guarded`` is an AST lint over
``scripts/``. Every ``read_h5ad(...)`` / ``h5py.File(...)`` whose path comes from
one of those objects (directly, through a module constant, or through a constant
imported from another script) must sit in a scope that calls a single-pass
helper (``lognorm_once``, ``require_single_pass``, ``counts_matrix``, ..., or a
function of the same or an imported script that does), or carry a
``# norm: <reason>`` comment on the load or the line above it saying why ``X``
is not read as an amount (``obs-only``, ``coords-only``, ``detection-only``).
The other tests plant a defect and check that it is caught: an unguarded load
in a temporary file, and a matrix normalized two or three times handed to the
guards.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from bimp_st import normalize as nz
from bimp_st.checks import GuardError, assert_single_normalization

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
SEED = 20261130

#: Names (bare or as an attribute) and path fragments that mean a multi-pass object.
LEGACY_NAMES = {"ALIGNED_QUEEN", "ALIGNED_WORKER", "LEGACY_COMBINED"}
LEGACY_LITERAL = re.compile(r"aligned_clustered|_9region\.h5ad")
#: Calls that rebuild X from counts, check it, or read counts instead of X.
GUARD_CALLS = {
    "lognorm_once",
    "require_single_pass",
    "counts_matrix",
    "expression_matrix",
    "read_expression_matrix",
    "combine_single_pass",
}
LOAD_CALLS = {"read_h5ad", "File"}
EXEMPT = re.compile(r"#\s*norm:\s*\S")
FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _walk_scope(node):
    """Nodes of one scope, not descending into nested function definitions."""
    todo = list(ast.iter_child_nodes(node))
    while todo:
        n = todo.pop()
        yield n
        if not isinstance(n, FUNCS):
            todo.extend(ast.iter_child_nodes(n))


def _scopes(tree):
    yield tree
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield n


@dataclass
class _Mod:
    path: Path
    tree: ast.Module
    lines: list[str]
    names_from: dict[str, tuple[str, str]] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)
    legacy: set[str] = field(default_factory=set)
    guards: set[str] = field(default_factory=set)


def _modname(f: Path) -> str:
    if f.is_relative_to(SCRIPTS):
        return ".".join(f.relative_to(SCRIPTS).with_suffix("").parts)
    return f.stem


def _parse(files) -> dict[str, _Mod]:
    mods = {}
    for f in files:
        text = f.read_text()
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        m = _Mod(f, tree, text.splitlines())
        for st in ast.walk(tree):
            if isinstance(st, ast.ImportFrom) and st.module:
                for a in st.names:
                    m.names_from[a.asname or a.name] = (st.module, a.name)
            elif isinstance(st, ast.Import):
                for a in st.names:
                    m.aliases[a.asname or a.name] = a.name
        mods[_modname(f)] = m
    return mods


def _mentions(node, m: _Mod, mods, extra=frozenset()) -> bool:
    """Does *node* name a multi-pass object (by name, constant or path)?"""
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and (
            n.id in LEGACY_NAMES or n.id in m.legacy or n.id in extra
        ):
            return True
        if isinstance(n, ast.Attribute):
            if n.attr in LEGACY_NAMES:
                return True
            if isinstance(n.value, ast.Name) and n.value.id in m.aliases:
                src = mods.get(m.aliases[n.value.id])
                if src is not None and n.attr in src.legacy:
                    return True
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            if LEGACY_LITERAL.search(n.value):
                return True
    return False


def _is_guard_call(call: ast.Call, m: _Mod, mods) -> bool:
    f = call.func
    if isinstance(f, ast.Name):
        return f.id in GUARD_CALLS or f.id in m.guards
    if isinstance(f, ast.Attribute):
        if f.attr in GUARD_CALLS:
            return True
        if isinstance(f.value, ast.Name) and f.value.id in m.aliases:
            src = mods.get(m.aliases[f.value.id])
            return src is not None and f.attr in src.guards
    return False


def _resolve(mods) -> None:
    """Multi-pass constants and guarding functions of every module, to a fixpoint."""
    changed = True
    while changed:
        changed = False
        for m in mods.values():
            for local, (src, name) in m.names_from.items():
                s = mods.get(src)
                if s is None:
                    continue
                if name in s.legacy and local not in m.legacy:
                    m.legacy.add(local)
                    changed = True
                if name in s.guards and local not in m.guards:
                    m.guards.add(local)
                    changed = True
            for st in m.tree.body:
                if isinstance(st, (ast.Assign, ast.AnnAssign)) and st.value:
                    tg = st.targets if isinstance(st, ast.Assign) else [st.target]
                    if _mentions(st.value, m, mods):
                        for t in tg:
                            for n in ast.walk(t):
                                if isinstance(n, ast.Name) and n.id not in m.legacy:
                                    m.legacy.add(n.id)
                                    changed = True
                if isinstance(st, ast.FunctionDef) and st.name not in m.guards:
                    if any(
                        isinstance(c, ast.Call) and _is_guard_call(c, m, mods)
                        for c in _walk_scope(st)
                    ):
                        m.guards.add(st.name)
                        changed = True


def _local_legacy(scope, m: _Mod, mods) -> set[str]:
    """Names bound in a scope (assignment or loop target) from a multi-pass value."""
    out: set[str] = set()
    for n in _walk_scope(scope):
        src, tgt = None, None
        if isinstance(n, ast.Assign):
            src, tgt = n.value, n.targets
        elif isinstance(n, (ast.For, ast.comprehension)):
            src, tgt = n.iter, [n.target]
        if src is not None and _mentions(src, m, mods, out):
            for t in tgt:
                out |= {x.id for x in ast.walk(t) if isinstance(x, ast.Name)}
    return out


def unguarded_loads(files, context=()) -> list[str]:
    """``path:line`` of every multi-pass load in *files* with no guard or exemption.

    *context* adds modules used only to resolve imports (e.g. all of scripts/).
    """
    files = list(files)
    mods = _parse(sorted(set(files) | set(context)))
    _resolve(mods)
    wanted = {_modname(f) for f in files}
    bad = []
    for key, m in mods.items():
        if key not in wanted:
            continue
        for scope in _scopes(m.tree):
            nodes = list(_walk_scope(scope))
            local = _local_legacy(scope, m, mods)
            guarded = any(
                isinstance(c, ast.Call) and _is_guard_call(c, m, mods) for c in nodes
            )
            for n in nodes:
                if not (isinstance(n, ast.Call) and n.args):
                    continue
                f = n.func
                fname = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
                if fname not in LOAD_CALLS:
                    continue
                if not _mentions(n.args[0], m, mods, local):
                    continue
                ctx = m.lines[max(0, n.lineno - 2) : n.end_lineno]
                if guarded or any(EXEMPT.search(x) for x in ctx):
                    continue
                p = m.path
                rel = p.relative_to(REPO) if p.is_relative_to(REPO) else p
                bad.append(f"{rel}:{n.lineno}")
    return sorted(set(bad))


def _script_files():
    return sorted(SCRIPTS.rglob("*.py"))


def test_every_load_of_a_multi_pass_object_is_guarded():
    bad = unguarded_loads(_script_files())
    assert not bad, (
        "these load a multi-pass object (stored X normalized 2-3 times) without "
        "lognorm_once/require_single_pass, or a '# norm: <reason>' comment:\n"
        + "\n".join(bad)
    )


PLANTED = {
    "direct": (
        "import anndata as ad\n"
        "from bimp_st.paths import ALIGNED_QUEEN\n"
        "def main():\n"
        "    a = ad.read_h5ad(ALIGNED_QUEEN)\n"
        "    return a.X.mean(0)\n"
    ),
    "via_a_constant": (
        "import anndata as ad\n"
        "from bimp_st.paths import REPO\n"
        "H5 = REPO / 'pipelines/wholebrain/worker/data/aligned_clustered.h5ad'\n"
        "def main():\n"
        "    return ad.read_h5ad(H5).X\n"
    ),
    "via_an_imported_dict": (
        "import anndata as ad\n"
        "from caste_de.regional_caste_benchmark import ATLAS\n"
        "def main():\n"
        "    for brain, p in ATLAS.items():\n"
        "        a = ad.read_h5ad(p)\n"
    ),
    "via_a_module_alias": (
        "import anndata as ad\n"
        "import caste_de.si_regional_degs as R\n"
        "def main():\n"
        "    for brain, path in R.BRAINS.items():\n"
        "        a = ad.read_h5ad(path)\n"
    ),
}


@pytest.mark.parametrize("label", sorted(PLANTED))
def test_the_lint_catches_a_planted_unguarded_load(label, tmp_path):
    body = PLANTED[label]
    f = tmp_path / "planted.py"
    context = _script_files()

    def lint(text):
        f.write_text(text)
        return unguarded_loads([f], context)

    assert lint(body), f"planted unguarded load ({label}) was not caught"
    guarded = body.replace("def main():\n", "def main():\n    lognorm_once(x)\n")
    assert not lint(guarded), label
    exempt = body.replace("ad.read_h5ad(", "ad.read_h5ad(  # norm: obs-only\n", 1)
    assert not lint(exempt), label


# ── the guards themselves ────────────────────────────────────────────────────


def _counts_adata(n_cells=400, n_genes=101):
    """Xenium-like counts: ~100 genes, tens of transcripts per cell."""
    rng = np.random.default_rng(SEED)
    c = rng.poisson(rng.gamma(0.4, 1.5, size=(n_cells, n_genes))).astype(np.float32)
    c[:, 0] += 1  # no empty cells
    c *= rng.integers(1, 4, size=(n_cells, 1)).astype(np.float32)
    a = ad.AnnData(sp.csr_matrix(c))
    a.var_names = [f"g{i}" for i in range(n_genes)]
    return a


def _passes(a, k):
    """X after *k* normalize-total + log1p passes; counts kept in the layer."""
    a = nz.lognorm_once(a)
    for _ in range(k - 1):
        a.X = nz.lognorm(a.X)
    return a


@pytest.mark.parametrize("k", [2, 3])
def test_require_single_pass_rejects_two_and_three_passes(k):
    a = _passes(_counts_adata(), k)
    with pytest.raises(nz.NormalizationError, match="one normalize-total"):
        nz.require_single_pass(a, where="planted")


@pytest.mark.parametrize("k", [2, 3])
def test_assert_single_normalization_rejects_two_and_three_passes(k):
    a = _passes(_counts_adata(), k)
    with pytest.raises(GuardError):
        assert_single_normalization(a, target_sum=nz.TARGET_SUM)
    with pytest.raises(GuardError):
        assert_single_normalization(a)


def test_one_pass_is_accepted_and_the_raw_rebuild_fixes_a_multi_pass_object():
    a = _passes(_counts_adata(), 1)
    assert nz.require_single_pass(a) < 1e-5
    assert_single_normalization(a, target_sum=nz.TARGET_SUM)
    # the shape of the stored per-brain objects: X twice, counts only in .raw
    b = _counts_adata()
    b.raw = b.copy()
    b.X = nz.lognorm(nz.lognorm(b.X))
    with pytest.raises(nz.NormalizationError):
        nz.require_single_pass(b)
    nz.lognorm_once(b)
    assert nz.require_single_pass(b) < 1e-5


def test_require_single_pass_checks_every_row_when_asked_and_is_seeded():
    one = _passes(_counts_adata(n_cells=3000), 1)
    two = _passes(_counts_adata(n_cells=3000), 2)
    x = one.X.tolil()
    x[17, :] = two.X[17, :]  # a single multi-pass row
    one.X = x.tocsr()
    with pytest.raises(nz.NormalizationError):
        nz.require_single_pass(one, n_rows=None)
    outcomes = {_raises(one, n_rows=500, seed=3) for _ in range(3)}
    assert len(outcomes) == 1


def _raises(a, **kw):
    try:
        nz.require_single_pass(a, **kw)
    except nz.NormalizationError:
        return True
    return False
