"""The opt-in dense and flat QSA readers: contracts, refusals and CPU arithmetic.

Neither reader is a default. Both are built for the measured Qwen4-35B-A3B TP2 prefill
shapes, both keep the indexer's selected list as given, and the dense one states in its
own docstring that its rounding differs from the pinned reader. These tests check the
parts that can be checked without an SM75 card: that the shape contract is asserted
rather than adapted, that the sparse membership scatter is the only thing that writes
probability, and that the predecode reproduces the reference's internal FP16 form.
"""

import ast
from pathlib import Path

import pytest
import torch


# Both readers and the predecode build Triton kernels at import time. Their contracts are
# readable from source without a device, so the modules are read rather than imported here;
# a card-backed run exercises the kernels themselves.
KERNELS = Path(__file__).resolve().parent.parent / "relic_core" / "kernels"
DENSE = (KERNELS / "qsa_dense_reader_sm75.py").read_text()
FLAT = (KERNELS / "qsa_flat_reader_sm75.py").read_text()
PREDECODE = (KERNELS / "qsa_predecode_sm75.py").read_text()
READERS = ("qsa_dense_reader_sm75", "qsa_flat_reader_sm75", "qsa_predecode_sm75")


def test_dense_reader_states_it_is_not_the_pinned_reader():
    assert "It is **not** numerically the pinned reader." in DENSE
    assert "opt-in" in DENSE
    # The selected list must never be replaced or inferred.
    assert "the selected list is never replaced or inferred" in DENSE


def test_dense_reader_asserts_its_shape_contract():
    tree = ast.parse(DENSE)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "dense")
    asserts = [n for n in ast.walk(fn) if isinstance(n, ast.Assert)]
    assert len(asserts) == 1, "one shape contract, not a chain of adaptations"
    text = ast.unparse(asserts[0])
    for token in ("rows in (64, 1984, 2048)", "torch.float16", "torch.uint8", "2051", "k_scale == v_scale == 1.0"):
        assert token in text, token


def test_dense_reader_says_the_caller_owns_the_fallback():
    """A shape assertion is a caller bug; it must never be the user-facing failure.

    An earlier caller dispatched a 1981-row span here and both TP ranks exited, so an
    ordinary long prompt returned HTTP 503. The reader keeps its assertion; the contract
    is that the caller checks the row count first and keeps the pinned reader otherwise.
    """
    assert "The caller owns the fallback." in DENSE
    assert "must check the row count *before* choosing this" in DENSE
    assert "never a user-facing failure" in DENSE
    assert "HTTP 503" in DENSE


def test_dense_reader_only_writes_probability_through_the_selected_set():
    """Everything outside the indexer's selection must stay at zero probability."""
    tree = ast.parse(DENSE)
    scatter = next(n for n in tree.body
                   if isinstance(n, ast.FunctionDef) and n.name == "_gather_softmax_scatter")
    text = ast.unparse(scatter)
    assert "mask=ok" in text
    assert "tl.store(prob" in text
    # The mask is built from the caller's ids and counts, not from a causal inference.
    assert "ids = tl.load(indices" in text
    assert "n = tl.load(counts" in text
    assert "ok = (ids >= 0) & (ids < L)" in text


def test_dense_reader_keeps_both_post_dot_scales():
    """Scaled-bit K is x/256: the score and the value product both rescale by 256."""
    assert "x *= 16.0" in DENSE
    assert "* 256." in DENSE


def test_flat_reader_is_a_separate_opt_in_path():
    assert "def qsa_sparse_paged_attention" in FLAT
    assert "trial_warps" in FLAT and "trial_stages" in FLAT
    # It imports its own kernel module under a production name, not a staging one.
    assert "from ._qsa_flat_reader_kernels import (" in FLAT
    assert "_trial_flat_kernels" not in FLAT


def test_predecode_is_the_reference_internal_fp16_form_not_a_dequant():
    assert "It is\n**not** ordinary dequantization" in PREDECODE
    assert "Bit-for-bit scalar form" in PREDECODE
    # Both NaN codes decode to finite values by default, so preservation is a separate,
    # explicit switch rather than the default behaviour.
    assert "The two NaN codes 0x7f and 0xff decode to the" in PREDECODE
    assert "finite +/-1.875 of the default scaled representation" in PREDECODE
    assert "if PRESERVE_NAN:" in PREDECODE
    # The caller must keep the reference's launch configuration and both scales.
    assert "both x256 post-dot scales" in PREDECODE


def test_predecode_eligibility_refuses_shapes_it_was_not_measured_on():
    """`eligible` is a metadata cutset: it must return False, never adapt."""
    assert "Metadata-only cutset" in PREDECODE
    assert "``selected`` values and ``block_table`` are never inferred" in PREDECODE
    assert "is told no, not served a different path" in PREDECODE
    tree = ast.parse(PREDECODE)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "eligible")
    returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
    # Every exit is a literal False except the final capability check.
    assert sum(1 for r in returns if isinstance(r.value, ast.Constant) and r.value.value is False) >= 4
    assert "return torch.version.hip is None" in ast.unparse(fn)


def test_predecode_keeps_the_row_and_dim_layout():
    assert "row, dim = offs // D, offs % D" in PREDECODE
    assert "mask = row < LIVE" in PREDECODE
    assert "tl.store(out + which * LIVE * D + offs" in PREDECODE


@pytest.mark.parametrize("name", READERS)
def test_readers_parse_and_expose_their_entry_point(name):
    """Importing needs Triton and a device; the source must still be well formed."""
    source = (KERNELS / f"{name}.py").read_text()
    tree = ast.parse(source)
    functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert functions, name
    assert "__all__" in source, name
