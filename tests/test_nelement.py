import torch
from torch import nn

from nngeometry.backend.dummy import DummyGenerator
from nngeometry.layercollection import LayerCollection
from nngeometry.object.fspace import FMatDense
from nngeometry.object.map import (
    PFMapBlockDense,
    PFMapBlockFactored,
    PFMapBlocks,
    PFMapDense,
    PFMapImplicit,
)
from nngeometry.object.pspace.pblocks import (
    PBlockDense,
    PBlockEKFAC,
    PBlockKFAC,
    PBlockQuasiDiag,
)
from nngeometry.object.pspace.pspace import (
    PMatBlockDiag,
    PMatDense,
    PMatDiag,
    PMatEye,
    PMatImplicit,
    PMatLowRank,
)
from nngeometry.object.vector import FVector, PVector, PVectorBlock


def test_nelement_counts_vector_storage():
    layer_collection = LayerCollection.from_model(nn.Sequential(nn.Linear(3, 2)))
    layer_id, layer = next(iter(layer_collection.layers.items()))
    weight = torch.zeros(layer.weight.size)
    bias = torch.zeros(layer.bias.size)
    block = PVectorBlock((weight, bias), layer)

    assert block.nelement() == weight.nelement() + bias.nelement()
    assert PVector(layer_collection, vector_repr=torch.zeros(8)).nelement() == 8
    dict_vector = PVector(layer_collection, dict_repr={layer_id: (weight, bias)})
    assert dict_vector.nelement() == 8
    assert FVector(torch.zeros(2, 3)).nelement() == 6


def test_nelement_counts_parameter_matrix_storage():
    layer_collection = LayerCollection.from_model(
        nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 1))
    )
    generator = DummyGenerator("cpu")
    size = layer_collection.numel()

    dense = PMatDense(layer_collection, generator, data=torch.zeros(size, size))
    diagonal = PMatDiag(layer_collection, generator, data=torch.zeros(size))
    assert dense.nelement() == size**2
    assert diagonal.nelement() == size
    assert (
        PMatLowRank(layer_collection, generator, data=torch.zeros(4, size)).nelement()
        == 4 * size
    )
    assert PMatEye(layer_collection).nelement() == 1
    assert PMatImplicit(layer_collection, generator).nelement() == 0

    blocks = {
        layer_id: PBlockDense(torch.zeros(layer.numel(), layer.numel()), layer)
        for layer_id, layer in layer_collection.layers.items()
    }
    expected_block_elements = sum(block.nelement() for block in blocks.values())
    assert (
        PMatBlockDiag(layer_collection, generator, data=blocks).nelement()
        == expected_block_elements
    )


def test_nelement_counts_parameter_block_storage():
    layer_collection = LayerCollection.from_model(nn.Sequential(nn.Linear(3, 2)))
    layer = next(iter(layer_collection.layers.values()))
    dense = PBlockDense(torch.zeros(8, 8), layer)
    kfac = PBlockKFAC((torch.zeros(4, 4), torch.zeros(2, 2)), layer)
    ekfac = PBlockEKFAC(((torch.zeros(4, 4), torch.zeros(2, 2)), torch.zeros(8)), layer)
    quasidiag = PBlockQuasiDiag((torch.zeros(8), torch.zeros(2, 3)), layer)

    assert dense.nelement() == 64
    assert kfac.nelement() == 20
    assert ekfac.nelement() == 28
    assert quasidiag.nelement() == 14


def test_nelement_counts_function_space_and_map_storage():
    layer_collection = LayerCollection.from_model(nn.Sequential(nn.Linear(3, 2)))
    layer = next(iter(layer_collection.layers.values()))
    generator = DummyGenerator("cpu")
    fmat = FMatDense(layer_collection, generator, data=torch.zeros(2, 3, 2, 3))
    pfmap_data = torch.zeros(2, 3, layer_collection.numel())
    pfmap_dense = PFMapDense(layer_collection, generator, data=pfmap_data)
    dense_block = PFMapBlockDense(
        (torch.zeros(2, 3, *layer.weight.size), torch.zeros(2, 3, *layer.bias.size)),
        layer,
    )
    factored_block = PFMapBlockFactored(
        (torch.zeros(3, 4), torch.zeros(2, 3, 2)), layer
    )
    raw_block = PFMapBlockFactored(
        (torch.zeros(2, 3), torch.zeros(2, 3, 2)), layer, raw=True
    )
    pfmap_blocks = PFMapBlocks(
        layer_collection,
        generator=generator,
        data={"0": factored_block},
    )

    assert fmat.nelement() == fmat.to_torch().nelement()
    assert pfmap_dense.nelement() == pfmap_data.nelement()
    assert dense_block.nelement() == pfmap_data.nelement()
    assert factored_block.nelement() == 24
    assert raw_block.nelement() == 18
    assert pfmap_blocks.nelement() == factored_block.nelement()
    assert PFMapImplicit(layer_collection, generator).nelement() == 0
