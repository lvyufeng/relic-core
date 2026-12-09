"""The opt-in stable-order QSA selection branch, checked without a device.

The branch exists because the native SM75 selection inserts rows through atomics, so
two runs over identical operands may order equal scores differently. With
``reference_dispatch`` on, a stable descending sort fixes both membership and order.
These tests pin that contract on CPU tensors by driving the branch's own arithmetic,
and they refuse the shapes the branch is not allowed to serve.
"""

import ast
from pathlib import Path

import pytest
import torch

from relic_core.kernels import qsa_indexer_prefill as indexer


SOURCE = Path(indexer.__file__).read_text()


def _stable_select(logits, visible, block_topk):
    """The branch's arithmetic, transcribed so a CPU test can exercise it."""
    logits_width = logits.shape[1]
    identity = torch.arange(block_topk, device=logits.device, dtype=torch.int32)
    if logits_width <= block_topk:
        return identity[None, :].expand(logits.shape[0], block_topk)
    group = torch.arange(logits_width, device=logits.device, dtype=torch.int32)
    masked = logits.masked_fill(group[None, :] >= visible[:, None], -float("inf"))
    ranked = torch.argsort(masked, descending=True, stable=True, dim=1)[:, :block_topk]
    return torch.where(visible[:, None] <= block_topk, identity[None, :], ranked)


def test_the_branch_is_present_and_guarded():
    assert "if use_local_native and reference_dispatch:" in SOURCE
    assert "torch.argsort(masked, descending=True, stable=True, dim=1)" in SOURCE
    # The branch is additive: the native path must still exist as the elif arm.
    assert "elif use_local_native:" in SOURCE


def test_a_row_narrower_than_the_block_budget_takes_the_identity():
    """A 1024-token prompt has 256 visible groups and a 512-wide block budget.

    Sorting a 256-column row and slicing to 512 yields 256 columns, and `torch.where`
    cannot broadcast that against the 512-column identity. Both ranks exited with
    "The size of tensor a (512) must match the size of tensor b (256)", so a short
    prompt killed the server. The whole row is visible there, so the selection is the
    identity and nothing needs ranking.
    """
    assert "if logits_width <= block_topk:" in SOURCE
    assert "chosen.copy_(identity[None, :].expand_as(chosen))" in SOURCE
    # The shape mismatch is real without the guard.
    logits = torch.randn(4, 256)
    visible = torch.full((4,), 256, dtype=torch.int32)
    identity = torch.arange(512, dtype=torch.int32)
    ranked = torch.argsort(logits, descending=True, stable=True, dim=1)[:, :512]
    assert ranked.shape[1] == 256
    with pytest.raises(RuntimeError):
        torch.where(visible[:, None] <= 512, identity[None, :], ranked)
    # With the guard the selection is the identity, and it fits the caller's buffer.
    selected = _stable_select(logits, visible, 512)
    assert selected.shape == (4, 512)
    assert torch.equal(selected[0], identity)
    # The wide case is untouched: 4096 tokens give a 1024-column row.
    wide = torch.randn(4, 1024)
    assert _stable_select(wide, torch.full((4,), 1024, dtype=torch.int32), 512).shape == (4, 512)


def test_the_branch_never_runs_without_reference_dispatch():
    """The default path must not gain a stable sort."""
    tree = ast.parse(SOURCE)
    branches = [node for node in ast.walk(tree)
                if isinstance(node, ast.If) and isinstance(node.test, ast.BoolOp)
                and isinstance(node.test.op, ast.And)
                and {n.id for n in node.test.values if isinstance(n, ast.Name)}
                == {"use_local_native", "reference_dispatch"}]
    assert len(branches) == 1, "expected exactly one use_local_native-and-reference_dispatch branch"
    # The native path stays reachable as the elif arm, so the default is unchanged.
    orelse = branches[0].orelse
    assert len(orelse) == 1 and isinstance(orelse[0], ast.If)
    assert isinstance(orelse[0].test, ast.Name) and orelse[0].test.id == "use_local_native"
    # No other branch in the file combines the two names.
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and node is not branches[0]:
            names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
            assert not {"use_local_native", "reference_dispatch"} <= names


def test_equal_scores_break_ties_by_ascending_group():
    logits = torch.tensor([[1.0, 5.0, 5.0, 5.0, 2.0]])
    visible = torch.tensor([5])
    assert _stable_select(logits, visible, 3).tolist() == [[1, 2, 3]]


def test_ties_are_stable_under_input_permutation():
    """Reordering equal scores must not change which groups win or their order."""
    logits = torch.tensor([[5.0, 1.0, 5.0, 5.0, 2.0]])
    visible = torch.tensor([5])
    assert _stable_select(logits, visible, 3).tolist() == [[0, 2, 3]]


def test_hidden_positions_rank_below_every_visible_one():
    """Masked positions carry -inf, so they sort after all visible scores.

    The caller pads the chosen list itself; the branch only has to guarantee that no
    hidden group outranks a visible one.
    """
    logits = torch.tensor([[9.0, 9.0, 1.0, 1.0]])
    visible = torch.tensor([2])
    selected = _stable_select(logits, visible, 3)
    assert selected[0, :2].tolist() == [0, 1]
    assert selected[0, 2].item() >= 2


def test_a_fully_visible_short_row_keeps_chronological_identity():
    """When everything fits, selection is the identity and not a ranking."""
    logits = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
    visible = torch.tensor([4])
    assert _stable_select(logits, visible, 4).tolist() == [[0, 1, 2, 3]]


def test_branch_agrees_with_the_native_order_when_scores_are_distinct():
    logits = torch.tensor([[0.5, 3.0, 1.0, 2.0, 4.0]])
    visible = torch.tensor([5])
    ranked = _stable_select(logits, visible, 3)
    assert ranked.tolist() == [[4, 1, 3]]
    assert torch.equal(ranked, torch.argsort(logits, descending=True, dim=1)[:, :3])


@pytest.mark.parametrize("rows,topk", [(2, 3), (1, 4)])
def test_shape_is_preserved(rows, topk):
    logits = torch.arange(rows * 6, dtype=torch.float32).reshape(rows, 6)
    visible = torch.full((rows,), 6, dtype=torch.int32)
    selected = _stable_select(logits, visible, topk)
    assert selected.shape == (rows, topk)
    # The kernel copies into its own int32 buffer; torch.where promotes to int64 here.
    assert selected.dtype in (torch.int32, torch.int64)
    assert int(selected.max()) < 6
