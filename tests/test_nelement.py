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
    PBlockDiag,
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


def test_pvector_nelement_counts_stored_representation():
    layer_collection = LayerCollection.from_model(nn.Sequential(nn.Linear(3, 2)))
    layer_id, layer = next(iter(layer_collection.layers.items()))
    vector_repr = torch.zeros(layer_collection.numel())
    dict_repr = {
        layer_id: (
            torch.zeros(layer.weight.size),
            torch.zeros(layer.bias.size),
        )
    }

    flat = PVector(layer_collection, vector_repr=vector_repr)
    structured = PVector(layer_collection, dict_repr=dict_repr)
    assert flat.nelement() == vector_repr.numel()
    assert structured.nelement() == layer_collection.numel()
    assert FVector(vector_repr).nelement() == vector_repr.numel()
    assert (
        structured.to_pvectorblock_layer(layer_id).nelement()
        == layer_collection.numel()
    )
    assert PVectorBlock(
        (dict_repr[layer_id][0], dict_repr[layer_id][1]), layer
    ).nelement() == layer_collection.numel()


def test_matrix_and_map_nelement_count_stored_tensors():
    layer_collection = LayerCollection.from_model(nn.Sequential(nn.Linear(3, 2)))
    generator = DummyGenerator("cpu")
    size = layer_collection.numel()
    matrix_data = torch.zeros(size, size)
    diagonal_data = torch.zeros(size)
    low_rank_data = torch.zeros(4, size)
    map_data = torch.zeros(2, 3, size)

    assert (
        PMatDense(layer_collection, generator, data=matrix_data).nelement()
        == size**2
    )
    assert PMatDiag(layer_collection, generator, data=diagonal_data).nelement() == size
    assert (
        PMatLowRank(layer_collection, generator, data=low_rank_data).nelement()
        == 4 * size
    )
    assert PMatEye(layer_collection).nelement() == 1
    assert PMatImplicit(layer_collection, generator).nelement() == 0
    pfmap = PFMapDense(layer_collection, data=map_data)
    assert pfmap.nelement() == map_data.numel()
    assert pfmap.adjoint().nelement() == map_data.numel()
    assert (
        FMatDense(layer_collection, generator, data=map_data).nelement()
        == map_data.numel()
    )
    assert PFMapImplicit(layer_collection, generator).nelement() == 0


def test_block_representations_nelement_count_factors():
    layer_collection = LayerCollection.from_model(nn.Sequential(nn.Linear(3, 2)))
    layer = next(iter(layer_collection.layers.values()))
    size = layer.numel()
    dense = torch.zeros(size, size)
    a = torch.zeros(4, 4)
    g = torch.zeros(2, 2)
    evecs = (torch.zeros_like(a), torch.zeros_like(g))
    diag = torch.zeros(size)
    cross = torch.zeros(2, 3)

    assert PBlockDense(dense, layer).nelement() == dense.numel()
    assert PBlockDiag(diag, layer).nelement() == diag.numel()
    assert PBlockKFAC((a, g), layer).nelement() == a.numel() + g.numel()
    assert PBlockEKFAC((evecs, diag), layer).nelement() == sum(
        value.numel() for value in evecs
    ) + diag.numel()
    quasi_diag = PBlockQuasiDiag((diag, cross), layer)
    assert quasi_diag.nelement() == diag.numel() + cross.numel()
    assert PMatBlockDiag(
        layer_collection,
        DummyGenerator("cpu"),
        data={next(iter(layer_collection.layers)): PBlockKFAC((a, g), layer)},
    ).nelement() == a.numel() + g.numel()


def test_pfmap_blocks_nelement_counts_dense_and_factored_storage():
    layer_collection = LayerCollection.from_model(nn.Sequential(nn.Linear(3, 2)))
    layer_id, layer = next(iter(layer_collection.layers.items()))
    dense_weight = torch.zeros(2, 3, *layer.weight.size)
    dense_bias = torch.zeros(2, 3, *layer.bias.size)
    dense = torch.cat([dense_weight.flatten(2), dense_bias.flatten(2)], dim=-1)
    dense_block = PFMapBlockDense(dense, layer)
    assert dense_block.nelement() == dense_weight.numel() + dense_bias.numel()

    inputs = torch.zeros(3, 3)
    gradients = torch.zeros(2, 3, 2)
    factored_block = PFMapBlockFactored((inputs, gradients), layer, raw=True)
    assert factored_block.nelement() == inputs.numel() + gradients.numel()
    blocks = PFMapBlocks(layer_collection, data={layer_id: factored_block})
    assert blocks.nelement() == inputs.numel() + gradients.numel()

    activations = torch.zeros(3, 1, 4)
    output_gradients = torch.zeros(2, 3, 1, 2)
    expanded_block = PFMapBlockFactored((activations, output_gradients), layer)
    assert expanded_block.nelement() == activations.numel() + output_gradients.numel()
