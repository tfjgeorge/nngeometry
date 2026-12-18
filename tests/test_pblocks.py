import pytest
import torch
from torch import nn

from nngeometry.layercollection import GroupNormLayer
from nngeometry.object.map import PFMapBlockFactored
from nngeometry.object.pspace.pblocks import PBlockDense, PBlockEKFAC, PBlockKFAC


@pytest.mark.parametrize(
    ("representation", "operation"),
    [
        ("dense", "mapTMmap"),
        ("kfac", "mmap"),
        ("ekfac", "mmap"),
        ("ekfac", "solvePFMap"),
        ("ekfac", "mapTMmap"),
    ],
)
def test_pblock_operations_fall_back_for_unsupported_factored_maps(
    monkeypatch, representation, operation
):
    layer = GroupNormLayer(num_groups=2, num_channels=4)
    module = nn.GroupNorm(num_groups=2, num_channels=4)
    inputs = torch.randn(3, 4, 2, 2, dtype=torch.float64)
    gradients = torch.randn(2, 3, 4, 2, 2, dtype=torch.float64)
    factored = PFMapBlockFactored((inputs, gradients), layer, mod=module, raw=True)
    assert not factored._supports_factored_operations
    dense = factored._dense_block()

    if representation == "dense":
        block = PBlockDense(torch.eye(layer.numel(), dtype=torch.float64), layer)
    elif representation == "kfac":
        block = PBlockKFAC(
            (torch.eye(2, dtype=torch.float64), torch.eye(4, dtype=torch.float64)),
            layer,
        )
    else:
        block = PBlockEKFAC(
            (
                (torch.eye(2, dtype=torch.float64), torch.eye(4, dtype=torch.float64)),
                torch.ones(layer.numel(), dtype=torch.float64),
            ),
            layer,
        )

    expected = getattr(block, operation)(dense)
    if operation == "mmap" or operation == "solvePFMap":
        expected = expected.to_torch()

    calls = []

    def dense_block():
        calls.append(True)
        return dense

    monkeypatch.setattr(factored, "_dense_block", dense_block)
    actual = getattr(block, operation)(factored)
    if operation == "mmap" or operation == "solvePFMap":
        actual = actual.to_torch()

    assert calls
    torch.testing.assert_close(actual, expected)


def test_ekfac_block_multiplication_is_unsupported():
    layer = GroupNormLayer(num_groups=2, num_channels=4)
    block = PBlockEKFAC(
        (
            (torch.eye(2, dtype=torch.float64), torch.eye(4, dtype=torch.float64)),
            torch.ones(layer.numel(), dtype=torch.float64),
        ),
        layer,
    )

    with pytest.raises(NotImplementedError):
        block.mm(block)
