import pytest
import torch
import torch.nn as nn
import torch.nn.functional as tF
from tasks import ConvNet
from utils import check_ratio, check_tensors

from nngeometry.layercollection import LayerCollection
from nngeometry.object.map import PFMapBlockDense, PFMapDense
from nngeometry.object.pspace.pblocks import PBlockDense
from nngeometry.object.vector import (
    PVector,
    PVectorBlock,
    random_pvector,
    random_pvector_dict,
)


@pytest.fixture(autouse=True)
def make_test_deterministic():
    torch.manual_seed(1234)
    yield


def test_from_dict_to_pvector():
    eps = 1e-8
    model = ConvNet()
    v = PVector.from_model(model)
    d1 = v.to_dict()
    v2 = PVector(v.layer_collection, vector_repr=v.to_torch())
    d2 = v2.to_dict()
    assert d1.keys() == d2.keys()
    for k in d1.keys():
        assert torch.norm(d1[k].weight - d2[k].weight) < eps
        if len(d1[k]) == 2:
            assert torch.norm(d1[k].bias - d2[k].bias) < eps


def test_to_flat_dict():
    model = nn.Sequential(nn.Linear(3, 2, bias=True), nn.Linear(2, 1, bias=False))
    dict_vector = PVector.from_model(model)
    flat_vector = PVector(
        dict_vector.layer_collection, vector_repr=dict_vector.to_torch()
    )

    for vector in (dict_vector, flat_vector):
        flat_dict = vector.to_flat_dict()
        for layer_id, block in vector.to_dict().items():
            torch.testing.assert_close(flat_dict[layer_id + ".weight"], block.weight)
            if block.layer.has_bias():
                torch.testing.assert_close(flat_dict[layer_id + ".bias"], block.bias)


def test_pvector_block_conversions():
    model = nn.Sequential(nn.Linear(3, 2, bias=True))
    layer_collection = LayerCollection.from_model(model)
    layer = next(iter(layer_collection.layers.values()))
    weight = torch.randn(layer.weight.size)
    bias = torch.randn(layer.bias.size)

    block = PVectorBlock((weight, bias), layer=layer)
    dense = torch.cat([weight.reshape(-1), bias.reshape(-1)])
    torch.testing.assert_close(block.to_torch(), dense)
    kfac_dense = torch.cat([weight.reshape(2, -1), bias.unsqueeze(1)], dim=1)
    torch.testing.assert_close(block.to_torch_homogeneous(), kfac_dense)
    torch.testing.assert_close(
        PVectorBlock.from_tensor_homogeneous(kfac_dense, layer).to_torch_homogeneous(),
        kfac_dense,
    )
    torch.testing.assert_close(PVectorBlock.from_tensor(dense, layer).to_torch(), dense)
    padded_dense = torch.cat([torch.zeros(2), dense, torch.ones(1)])
    torch.testing.assert_close(
        PVectorBlock.from_tensor(padded_dense, layer, start=2).to_torch(), dense
    )
    with pytest.raises(TypeError, match="tuple or PVectorBlock"):
        PVectorBlock(dense, layer=layer)
    assert block.to_tuple()[0] is weight
    assert block.to_tuple()[1] is bias

    layer_id = next(iter(layer_collection.layers))
    vector = PVector(layer_collection, dict_repr={layer_id: (weight, bias)})
    assert isinstance(vector.to_dict()[layer_id], PVectorBlock)
    torch.testing.assert_close(vector.to_torch(), dense)

    no_bias_model = nn.Sequential(nn.Linear(3, 2, bias=False))
    no_bias_layer = next(
        iter(LayerCollection.from_model(no_bias_model).layers.values())
    )
    no_bias_weight = torch.randn(no_bias_layer.weight.size)
    no_bias_block = PVectorBlock((no_bias_weight,), layer=no_bias_layer)
    torch.testing.assert_close(no_bias_block.to_torch(), no_bias_weight.reshape(-1))
    torch.testing.assert_close(
        no_bias_block.to_torch_homogeneous(), no_bias_weight.reshape(2, -1)
    )
    torch.testing.assert_close(
        PVectorBlock.from_tensor_homogeneous(
            no_bias_block.to_torch_homogeneous(), no_bias_layer
        ).to_torch_homogeneous(),
        no_bias_block.to_torch_homogeneous(),
    )

    identity = torch.eye(layer.numel())
    dense_block = PBlockDense(identity, layer=layer)
    for vector_block in (block, PVectorBlock.from_tensor(dense, layer)):
        result = dense_block.mv(vector_block)
        for actual, expected in zip(result.to_tuple(), vector_block.to_tuple()):
            torch.testing.assert_close(actual, expected)


def test_pfmap_block_conversions():
    model = nn.Sequential(nn.Linear(3, 2, bias=True))
    layer_collection = LayerCollection.from_model(model)
    layer_id, layer = next(iter(layer_collection.layers.items()))
    weight = torch.randn(4, 5, *layer.weight.size)
    bias = torch.randn(4, 5, *layer.bias.size)

    block = PFMapBlockDense((weight, bias), layer=layer)
    dense = torch.cat([weight.reshape(4, 5, -1), bias.reshape(4, 5, -1)], dim=-1)
    assert block.size() == dense.size()
    assert block.size(1) == 5
    torch.testing.assert_close(block.to_torch(), dense)
    scaled_block = 2 * block
    assert scaled_block.layer is layer
    torch.testing.assert_close(scaled_block.weight, 2 * weight)
    torch.testing.assert_close(scaled_block.bias, 2 * bias)

    converted_block = block.to(dtype=torch.float64)
    assert converted_block.layer is layer
    assert converted_block.weight.dtype == torch.float64
    assert converted_block.bias.dtype == torch.float64
    torch.testing.assert_close(converted_block.weight, weight.to(torch.float64))
    torch.testing.assert_close(converted_block.bias, bias.to(torch.float64))

    torch.testing.assert_close(
        PFMapBlockDense.from_tensor(dense, layer).to_torch(), dense
    )
    padded_dense = torch.cat([torch.zeros(4, 5, 1), dense, torch.ones(4, 5, 2)], dim=-1)
    torch.testing.assert_close(
        PFMapBlockDense.from_tensor(padded_dense, layer, start=1).to_torch(), dense
    )
    assert block.to_tuple()[0] is weight
    assert block.to_tuple()[1] is bias
    homogeneous = torch.cat([weight.reshape(4, 5, 2, -1), bias.unsqueeze(-1)], dim=-1)
    torch.testing.assert_close(block.to_torch_homogeneous(), homogeneous)
    torch.testing.assert_close(
        PFMapBlockDense.from_tensor_homogeneous(
            homogeneous, layer
        ).to_torch_homogeneous(),
        homogeneous,
    )

    pfmap = PFMapDense(layer_collection=layer_collection, data=dense)
    layer_block = pfmap.to_layer_block(layer_id)
    assert isinstance(layer_block, PFMapBlockDense)
    torch.testing.assert_close(layer_block.to_torch(), dense)
    flat_dict = pfmap.to_flat_dict()
    assert flat_dict[layer_id + ".weight"].shape == (20, *layer.weight.size)
    assert flat_dict[layer_id + ".bias"].shape == (20, *layer.bias.size)
    torch.testing.assert_close(
        flat_dict[layer_id + ".weight"], weight.reshape(20, *layer.weight.size)
    )
    torch.testing.assert_close(
        flat_dict[layer_id + ".bias"], bias.reshape(20, *layer.bias.size)
    )

    no_bias_model = nn.Sequential(nn.Linear(3, 2, bias=False))
    no_bias_layer = next(
        iter(LayerCollection.from_model(no_bias_model).layers.values())
    )
    no_bias_weight = torch.randn(4, 5, *no_bias_layer.weight.size)
    no_bias_block = PFMapBlockDense((no_bias_weight,), layer=no_bias_layer)
    no_bias_homogeneous = no_bias_block.to_torch_homogeneous()
    torch.testing.assert_close(
        PFMapBlockDense.from_tensor_homogeneous(
            no_bias_homogeneous, no_bias_layer
        ).to_torch_homogeneous(),
        no_bias_homogeneous,
    )
    flattened = PFMapBlockDense(
        (no_bias_weight.reshape(4, 5, -1),), layer=no_bias_layer
    )
    torch.testing.assert_close(flattened.to_torch(), no_bias_block.to_torch())
    with pytest.raises(ValueError, match="Expected 1 layer map components"):
        PFMapBlockDense((no_bias_weight, no_bias_weight), layer=no_bias_layer)


def test_add():
    model = ConvNet()
    layer_collection = LayerCollection.from_model(model)
    r1 = random_pvector(layer_collection)
    r2 = random_pvector(layer_collection)
    sumr1r2 = r1 + r2
    assert torch.norm(sumr1r2.to_torch() - (r1.to_torch() + r2.to_torch())) < 1e-5

    r1 = random_pvector_dict(layer_collection)
    r2 = random_pvector_dict(layer_collection)
    sumr1r2 = r1 + r2
    assert torch.norm(sumr1r2.to_torch() - (r1.to_torch() + r2.to_torch())) < 1e-5

    r1 = random_pvector(layer_collection)
    r2 = random_pvector_dict(layer_collection)
    sumr1r2 = r1 + r2
    assert torch.norm(sumr1r2.to_torch() - (r1.to_torch() + r2.to_torch())) < 1e-5


def test_sub():
    model = ConvNet()
    layer_collection = LayerCollection.from_model(model)
    r1 = random_pvector(layer_collection)
    r2 = random_pvector(layer_collection)
    sumr1r2 = r1 - r2
    assert torch.norm(sumr1r2.to_torch() - (r1.to_torch() - r2.to_torch())) < 1e-5

    r1 = random_pvector_dict(layer_collection)
    r2 = random_pvector_dict(layer_collection)
    sumr1r2 = r1 - r2
    assert torch.norm(sumr1r2.to_torch() - (r1.to_torch() - r2.to_torch())) < 1e-5

    r1 = random_pvector(layer_collection)
    r2 = random_pvector_dict(layer_collection)
    sumr1r2 = r1 - r2
    assert torch.norm(sumr1r2.to_torch() - (r1.to_torch() - r2.to_torch())) < 1e-5


def test_pow():
    model = ConvNet()
    layer_collection = LayerCollection.from_model(model)
    r1 = random_pvector(layer_collection)
    sqrt_r1 = r1**3
    assert torch.norm(sqrt_r1.to_torch() - r1.to_torch() ** 3) < 1e-5

    r1 = random_pvector_dict(layer_collection)
    sqrt_r1 = r1**3
    assert torch.norm(sqrt_r1.to_torch() - r1.to_torch() ** 3) < 1e-5


def test_clone():
    eps = 1e-8
    model = ConvNet()
    pvec = PVector.from_model(model)
    pvec_clone = pvec.clone()
    l_to_m = pvec.layer_collection.get_layerid_module_map(model)

    for layer_id, layer in pvec.layer_collection.layers.items():
        m = l_to_m[layer_id]
        assert m.weight is pvec.to_dict()[layer_id].weight
        assert m.weight is not pvec_clone.to_dict()[layer_id].weight
        assert torch.norm(m.weight - pvec_clone.to_dict()[layer_id].weight) < eps
        if layer.has_bias():
            assert m.bias is pvec.to_dict()[layer_id].bias
            assert m.bias is not pvec_clone.to_dict()[layer_id].bias
            assert torch.norm(m.bias - pvec_clone.to_dict()[layer_id].bias) < eps


def test_detach():
    eps = 1e-8
    model = ConvNet()
    pvec = PVector.from_model(model)
    pvec_clone = pvec.clone()

    # first check grad on pvec_clone
    loss = torch.norm(pvec_clone.to_torch())
    loss.backward()
    pvec_clone_dict = pvec_clone.to_dict()
    pvec_dict = pvec.to_dict()
    for layer_id, layer in pvec.layer_collection.layers.items():
        assert torch.norm(pvec_dict[layer_id].weight.grad) > eps
        # Cloned vector components are non-leaf tensors, so they
        # are expected to raise a warning.
        with pytest.warns(UserWarning, match="not a leaf Tensor"):
            assert pvec_clone_dict[layer_id].weight.grad is None
        pvec_dict[layer_id].weight.grad.zero_()
        if layer.has_bias():
            assert torch.norm(pvec_dict[layer_id].bias.grad) > eps
            with pytest.warns(UserWarning, match="not a leaf Tensor"):
                assert pvec_clone_dict[layer_id].bias.grad is None
            pvec_dict[layer_id].bias.grad.zero_()

    # second check that detached grad stays at 0 when detaching
    y = torch.tensor(1.0, requires_grad=True)
    loss = torch.norm(pvec.detach().to_torch()) + y
    loss.backward()
    for layer_id, layer in pvec.layer_collection.layers.items():
        assert torch.norm(pvec_dict[layer_id].weight.grad) < eps
        if layer.has_bias():
            assert torch.norm(pvec_dict[layer_id].bias.grad) < eps

    flat_pvec = PVector(pvec.layer_collection, vector_repr=pvec.to_torch())
    detached_flat_pvec = flat_pvec.detach()
    assert not detached_flat_pvec.vector_repr.requires_grad
    assert torch.equal(detached_flat_pvec.vector_repr, flat_pvec.vector_repr)


def test_norm():
    model = ConvNet()
    layer_collection = LayerCollection.from_model(model)

    v = random_pvector(layer_collection)
    check_ratio(torch.norm(v.to_torch()), v.norm())

    v = random_pvector_dict(layer_collection)
    check_ratio(torch.norm(v.to_torch()), v.norm())


def test_from_to_model():
    model1 = ConvNet()
    model2 = ConvNet()

    w1 = PVector.from_model(model1).clone()
    w2 = PVector.from_model(model2).clone()

    model3 = ConvNet()
    w1.copy_to_model(model3)
    # now model1 and model3 should be the same

    for p1, p3 in zip(model1.parameters(), model3.parameters()):
        check_tensors(p1, p3)

    ###
    diff_1_2 = w2 - w1
    diff_1_2.add_to_model(model3)
    # now model2 and model3 should be the same

    for p2, p3 in zip(model2.parameters(), model3.parameters()):
        check_tensors(p2, p3)


def test_from_to_model_with_lc():
    model1 = ConvNet()
    model2 = ConvNet()

    lc = LayerCollection()
    lc_other = LayerCollection()
    for layer_name, mod in model1.named_modules():
        if len(list(mod.children())) == 0:
            if layer_name != "conv3":
                lc.add_layer_from_model(model1, mod)
            else:
                lc_other.add_layer_from_model(model1, mod)

    w1 = PVector.from_model(model1, layer_collection=lc).clone()
    w2 = PVector.from_model(model2, layer_collection=lc).clone()

    model3 = ConvNet()
    w1.copy_to_model(model3)
    # now model1 and model3 should be the same

    for id1, p1 in model1.named_parameters():
        p3 = model3.get_parameter(id1)
        if id1.split(".")[0] == "conv3":
            assert torch.norm(p1 - p3) > 0.1
        else:
            torch.testing.assert_close(p1, p3)

    ###
    diff_1_2 = w2 - w1
    diff_1_2.add_to_model(model3)
    # now model2 and model3 should be the same

    for id2, p2 in model2.named_parameters():
        p3 = model3.get_parameter(id2)
        if id2.split(".")[0] == "conv3":
            assert torch.norm(p2 - p3) > 0.1
        else:
            torch.testing.assert_close(p2, p3)


def test_dot():
    model = ConvNet()
    layer_collection = LayerCollection.from_model(model)
    r1 = random_pvector(layer_collection)
    r2 = random_pvector(layer_collection)
    dotr1r2 = r1.dot(r2)
    check_ratio(torch.dot(r1.to_torch(), r2.to_torch()), dotr1r2)

    r1 = random_pvector_dict(layer_collection)
    r2 = random_pvector_dict(layer_collection)
    dotr1r2 = r1.dot(r2)
    check_ratio(torch.dot(r1.to_torch(), r2.to_torch()), dotr1r2)

    r1 = random_pvector(layer_collection)
    r2 = random_pvector_dict(layer_collection)
    dotr1r2 = r1.dot(r2)
    dotr2r1 = r2.dot(r1)
    check_ratio(torch.dot(r1.to_torch(), r2.to_torch()), dotr1r2)
    check_ratio(torch.dot(r1.to_torch(), r2.to_torch()), dotr2r1)

    r1 = random_pvector(layer_collection)
    r2 = random_pvector_dict(layer_collection)
    dotr1r2 = r1 @ r2
    dotr2r1 = r2 @ r1
    check_ratio(r1.to_torch() @ r2.to_torch(), dotr1r2)
    check_ratio(r1.to_torch() @ r2.to_torch(), dotr2r1)


def test_inplace():
    model = ConvNet()
    layer_collection = LayerCollection.from_model(model)
    for r1, r2 in [
        (random_pvector(layer_collection), random_pvector(layer_collection)),
        (random_pvector_dict(layer_collection), random_pvector_dict(layer_collection)),
    ]:
        og_r1 = r1.clone()
        iopr1r2 = og_r1
        iopr1r2 += r2
        opr1r2 = r1 + r2
        check_tensors(opr1r2.to_torch(), iopr1r2.to_torch())
        assert not torch.allclose(og_r1.to_torch(), r1.to_torch())

        og_r1 = r1.clone()
        iopr1r2 = og_r1
        iopr1r2 -= r2
        opr1r2 = r1 - r2
        check_tensors(opr1r2.to_torch(), iopr1r2.to_torch())
        assert not torch.allclose(og_r1.to_torch(), r1.to_torch())

        og_r1 = r1.clone()
        iopr1r2 = og_r1
        iopr1r2 *= 2
        opr1r2 = 2 * r1
        check_tensors(opr1r2.to_torch(), iopr1r2.to_torch())
        assert not torch.allclose(og_r1.to_torch(), r1.to_torch())

    # can't use inplace operations for different representations
    r1, r2 = random_pvector(layer_collection), random_pvector_dict(layer_collection)
    with pytest.raises(NotImplementedError):
        r1 += r2
    with pytest.raises(NotImplementedError):
        r1 -= r2


def test_size():
    model = ConvNet()
    layer_collection = LayerCollection.from_model(model)

    v = random_pvector(layer_collection)
    assert v.size() == v.to_torch().size()

    v = random_pvector_dict(layer_collection)
    assert v.size() == v.to_torch().size()
