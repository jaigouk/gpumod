"""Tests for the suite C haystack generator (gpumod-1p96, E3a)."""

from __future__ import annotations

import ast
import builtins
import hashlib
import keyword
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from gpumod.benchmarks.hard.suite_c import generator as gen
from gpumod.benchmarks.hard.suite_c.generator import (
    DEPTH_BANDS,
    GENERATOR_VERSION,
    MIN_MODULES,
    Chain,
    DecoyKind,
    Haystack,
    apply_transform,
    build_prompt,
    generate_haystack,
    haystack_sha256,
    question_text,
    render_haystack,
)

_REPO_ROOT = Path(__file__).resolve().parents[5]
_PROBE_DIR = _REPO_ROOT / "docs/benchmarks/20261212_swift_gsq_iq3xxs_vs_qwen38pi/smoke"
_PROBE_FILES = (_PROBE_DIR / "needle.py", _PROBE_DIR / "recall.py")
_PROBE_WORDS = (
    "record",
    "code",
    "secret",
    "needle",
    "pump",
    "maintenance",
    "filter",
    "pressure",
    "quarterly",
)


def _module(h: Haystack, name: str) -> str:
    for m in h.modules:
        if m.name == name:
            return m.source
    raise AssertionError(f"module {name} not in haystack")


def _module_level_names(source: str) -> list[str]:
    names: list[str] = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            names.extend(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
    return names


def _relative_imports(source: str) -> set[str]:
    out: set[str] = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module is None:
            out.update(a.name for a in node.names)
    return out


def _probe_literals() -> set[str]:
    found: set[str] = set()
    for path in _PROBE_FILES:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            value = node.value if isinstance(node, ast.Constant) else None
            if isinstance(value, str) and len(value) >= 12:
                found.add(value)
    return found


def _seed_with_decoy_kind(kind: DecoyKind) -> tuple[Haystack, Chain]:
    for seed in range(200):
        h = generate_haystack(seed, 24)
        for chain in h.chains:
            if chain.decoy_kind == kind:
                return h, chain
    raise AssertionError(f"no seed in 0..199 yields decoy kind {kind}")


# --- determinism and size --------------------------------------------------


def test_generate_haystack_is_deterministic_for_same_seed_and_size() -> None:
    assert generate_haystack(3, 30) == generate_haystack(3, 30)
    assert render_haystack(generate_haystack(3, 30)) == render_haystack(generate_haystack(3, 30))


def test_generate_haystack_differs_across_seeds() -> None:
    renders = {render_haystack(generate_haystack(s, 20)) for s in range(5)}
    assert len(renders) == 5


def test_render_is_identical_under_two_pythonhashseeds() -> None:
    script = (
        "import hashlib\n"
        "from gpumod.benchmarks.hard.suite_c.generator import generate_haystack, render_haystack\n"
        "print(hashlib.sha256(render_haystack(generate_haystack(11, 25)).encode()).hexdigest())\n"
    )
    digests = []
    for hash_seed in ("0", "1"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        digests.append(proc.stdout.strip())
    assert digests[0] == digests[1]
    local = hashlib.sha256(render_haystack(generate_haystack(11, 25)).encode()).hexdigest()
    assert digests[0] == local


@pytest.mark.parametrize("n", [16, 17, 40, 41])
def test_rendered_length_strictly_increases_with_n_modules(n: int) -> None:
    for seed in range(8):
        shorter = render_haystack(generate_haystack(seed, n))
        longer = render_haystack(generate_haystack(seed, n + 1))
        assert len(shorter) < len(longer), (seed, n)


def test_filler_module_text_does_not_depend_on_n_modules() -> None:
    small = generate_haystack(5, 20)
    large = generate_haystack(5, 60)
    assert [m.name for m in small.modules] == [m.name for m in large.modules[:20]]


def test_generate_haystack_rejects_fewer_than_min_modules() -> None:
    with pytest.raises(ValueError, match=str(MIN_MODULES)):
        generate_haystack(0, MIN_MODULES - 1)


def test_generate_haystack_scales_past_the_200k_tier() -> None:
    """E3b bisects with a doubling upper bound; ~1150 modules is the 200K tier."""
    h = generate_haystack(0, 3000)
    assert len({m.name for m in h.modules}) == 3000


def test_generator_version_is_pinned() -> None:
    assert GENERATOR_VERSION == "suite-c-gen-v1"
    assert MIN_MODULES == 16


# --- chains, depths, decoys ------------------------------------------------


def test_haystack_has_three_chains_with_both_two_and_three_hop() -> None:
    for seed in range(10):
        h = generate_haystack(seed, 20)
        assert len(h.chains) == 3
        hop_counts = {len(c.hops) for c in h.chains}
        assert hop_counts == {2, 3}, seed
        for chain in h.chains:
            assert (chain.override_key is None) == (len(chain.hops) == 2)


@pytest.mark.parametrize("n", [16, 17, 33, 200])
def test_chain_hops_sit_in_distinct_depth_bands(n: int) -> None:
    for seed in range(6):
        h = generate_haystack(seed, n)
        role_indexes: list[int] = []
        for chain in h.chains:
            bands = []
            for hop in chain.hops:
                assert h.modules[hop.index].name == hop.module
                assert hop.depth == hop.index / n
                band = [b for b, (lo, hi) in DEPTH_BANDS.items() if lo <= hop.depth <= hi]
                assert len(band) == 1, (seed, hop)
                bands.append(band[0])
                role_indexes.append(hop.index)
            assert len(set(bands)) == len(bands)
            roles = [hop.role for hop in chain.hops]
            assert roles[0] == "const"
            assert roles[-1] == "transform"
            decoy_index = [m.name for m in h.modules].index(chain.decoy_module)
            role_indexes.append(decoy_index)
        assert len(role_indexes) == len(set(role_indexes)), "role modules must be distinct"


def test_three_hop_override_differs_from_base_const() -> None:
    seen = 0
    for seed in range(10):
        for chain in generate_haystack(seed, 20).chains:
            if len(chain.hops) == 3:
                seen += 1
                assert chain.override_value is not None
                assert chain.override_value != chain.const_value
                assert chain.expected == apply_transform(
                    chain.transform, chain.params, chain.override_value, chain.arg
                )
                assert (
                    apply_transform(chain.transform, chain.params, chain.const_value, chain.arg)
                    in chain.decoy_answers
                )
    assert seen > 0


@pytest.mark.parametrize("kind", ["unimported", "sibling-use"])
def test_decoy_defines_same_const_name_outside_chain_modules(kind: DecoyKind) -> None:
    h, chain = _seed_with_decoy_kind(kind)
    hop_modules = {hop.module for hop in chain.hops}
    assert chain.decoy_module not in hop_modules
    decoy_src = _module(h, chain.decoy_module)
    assert f"{chain.const_name} = {chain.decoy_value}\n" in decoy_src
    const_mod = next(hop.module for hop in chain.hops if hop.role == "const")
    assert f"{chain.const_name} = {chain.const_value}\n" in _module(h, const_mod)
    definers = [m.name for m in h.modules if chain.const_name in _module_level_names(m.source)]
    assert sorted(definers) == sorted([const_mod, chain.decoy_module])
    assert chain.decoy_value != chain.const_value
    assert (
        apply_transform(chain.transform, chain.params, chain.decoy_value, chain.arg)
        in chain.decoy_answers
    )
    assert chain.expected not in chain.decoy_answers
    transform_src = _module(h, chain.module)
    if kind == "sibling-use":
        assert chain.decoy_module in _relative_imports(transform_src)
        assert f"{chain.decoy_module}.{chain.const_name}" in transform_src


def test_unimported_decoy_module_is_not_imported_by_transform_module() -> None:
    checked = 0
    for seed in range(30):
        h = generate_haystack(seed, 24)
        for chain in h.chains:
            if chain.decoy_kind == "unimported":
                checked += 1
                assert chain.decoy_module not in _relative_imports(_module(h, chain.module))
    assert checked > 0


@pytest.mark.parametrize(
    ("kind", "params", "base", "x", "expected"),
    [
        ("linear", (3, 2, 5), 10, 4, 33),
        ("branch", (10, 4, 3), 20, 12, 68),
        ("branch", (10, 4, 3), 20, 10, 50),
        ("loop", (3, 7), 10, 5, 21),
    ],
)
def test_apply_transform_matches_hand_computed_values(
    kind: gen.TransformKind, params: tuple[int, ...], base: int, x: int, expected: int
) -> None:
    assert apply_transform(kind, params, base, x) == expected


def test_chain_values_stay_in_documented_ranges() -> None:
    for seed in range(20):
        for chain in generate_haystack(seed, 20).chains:
            assert 11 <= chain.const_value <= 97
            assert 2 <= chain.arg <= 40
            assert abs(chain.expected) <= 9999
            assert all(abs(a) <= 9999 for a in chain.decoy_answers)


# --- identifiers and vocabulary --------------------------------------------


def test_identifiers_are_unique_valid_and_not_keywords_builtins_or_stdlib() -> None:
    builtin_names = set(dir(builtins))
    for seed in range(5):
        h = generate_haystack(seed, 60)
        assert h.package.isidentifier()
        assert h.package not in sys.stdlib_module_names
        module_names = [m.name for m in h.modules]
        assert len(module_names) == len(set(module_names)) == h.n_modules
        shared = {c.const_name for c in h.chains}
        seen: dict[str, str] = {}
        for m in h.modules:
            for name in [m.name, *_module_level_names(m.source)]:
                assert name.isidentifier(), name
                assert not keyword.iskeyword(name), name
                assert name not in builtin_names, name
                assert name not in sys.stdlib_module_names, name
            local = _module_level_names(m.source)
            assert len(local) == len(set(local)), m.name
            for name in local:
                if name in shared:
                    continue
                assert name not in seen, (name, seen.get(name), m.name)
                assert name not in module_names, name
                seen[name] = m.name


def test_vocabulary_excludes_probe_words() -> None:
    vocab = gen._VOCABULARY
    assert len(vocab) >= 140
    assert len(vocab) == len(set(vocab))
    for word in vocab:
        for probe in _PROBE_WORDS:
            assert probe not in word, (word, probe)


def test_generated_source_parses_as_python_312() -> None:
    for seed in range(5):
        for m in generate_haystack(seed, 40).modules:
            ast.parse(m.source, feature_version=(3, 12))


# --- no probe reuse --------------------------------------------------------


def test_rendered_prompt_shares_no_string_literal_with_needle_or_recall() -> None:
    literals = _probe_literals()
    assert len(literals) > 10, "probe files must be readable"
    for seed in range(3):
        h = generate_haystack(seed, 40)
        for k in range(3):
            prompt = build_prompt(h, k)
            for lit in literals:
                assert lit not in prompt, lit


def test_rendered_prompt_has_no_record_line_shape() -> None:
    for seed in range(3):
        h = generate_haystack(seed, 40)
        for k in range(3):
            assert re.search(r"Record \d+: code [A-Z0-9]{6}", build_prompt(h, k)) is None


# --- rendering and questions ------------------------------------------------


def test_render_has_preamble_and_file_headers_in_index_order() -> None:
    h = generate_haystack(2, 18)
    text = render_haystack(h)
    assert text.startswith(
        f"The following is the complete source of the Python package `{h.package}` "
        f"({h.n_modules} modules plus an empty `__init__.py`)."
    )
    positions = [text.index(f"# file: {h.package}/{m.name}.py\n") for m in h.modules]
    assert positions == sorted(positions)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_build_prompt_ends_with_question_for_chain(k: int) -> None:
    h = generate_haystack(4, 20)
    chain = h.chains[k]
    q = question_text(h, k)
    assert build_prompt(h, k) == render_haystack(h) + q
    assert q.startswith(f"\n\n---\nQuestion {k + 1} of 3 about the package above:")
    assert f"`{h.package}.{chain.module}.{chain.function}({chain.arg})`" in q
    assert q.endswith("`ANSWER: <integer>`.\n")


@pytest.mark.parametrize("k", [-1, 3])
def test_question_text_rejects_out_of_range_index(k: int) -> None:
    with pytest.raises(IndexError):
        question_text(generate_haystack(0, 16), k)


def test_prompts_share_haystack_prefix() -> None:
    h = generate_haystack(6, 22)
    prompts = [build_prompt(h, k) for k in range(3)]
    prefix = os.path.commonprefix(prompts)
    assert prefix == render_haystack(h) + "\n\n---\nQuestion "


def test_haystack_sha256_is_prefixed_hex_of_render() -> None:
    h = generate_haystack(1, 20)
    digest = hashlib.sha256(render_haystack(h).encode("utf-8")).hexdigest()
    assert haystack_sha256(h) == f"sha256:{digest}"
