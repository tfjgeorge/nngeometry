import pytest
import torch
from tasks import (
    get_conv1d_task,
    get_conv_gn_task,
    get_conv_task,
    get_embedding_task,
    get_fullyconnect_task,
    get_linear_fc_task,
)

from nngeometry import Jacobian
from nngeometry.gram import GramMatrix
from nngeometry.metrics import GradientSecondMoment
from nngeometry.object.fspace import FMatDense
from nngeometry.object.map import (
    PFMapBlockDense,
    PFMapBlockFactored,
    PFMapBlocks,
    PFMapDense,
)
from nngeometry.object.pspace import PMatBlockDiag, PMatDense
from nngeometry.object.pspace.pblocks import PBlockDense
from nngeometry.object.vector import (
    FVector,
    PVector,
    PVectorBlock,
    random_fvector,
    random_pvector,
)

nonlinear_tasks = [get_conv_gn_task, get_fullyconnect_task, get_conv_task]


def test_jacobian():
    for get_task in nonlinear_tasks:
        loader, lc, parameters, model, function = get_task()

        jacobian = Jacobian(
            model=model,
            function=function,
            loader=loader,
            layer_collection=lc,
            representation=PFMapDense,
        )
        gram = GramMatrix(
            model=model,
            function=function,
            loader=loader,
            layer_collection=lc,
            representation=FMatDense,
        )
        fim = GradientSecondMoment(
            model=model,
            function=function,
            loader=loader,
            layer_collection=lc,
            representation=PMatDense,
        )

        dw = random_pvector(layer_collection=lc)
        df = random_fvector(n_samples=jacobian.size(1), n_output=jacobian.size(0))

        torch.testing.assert_close(
            gram.to_torch(), (jacobian @ jacobian.adjoint()).to_torch()
        )
        torch.testing.assert_close(
            fim.to_torch(),
            (1 / jacobian.size(1) * (jacobian.adjoint() @ jacobian)).to_torch(),
        )
        torch.testing.assert_close(
            jacobian.to_torch(), jacobian.adjoint().adjoint().to_torch()
        )

        torch.testing.assert_close(
            (jacobian @ dw).to_torch(), (dw @ jacobian.adjoint()).to_torch()
        )
        torch.testing.assert_close(
            (df @ jacobian).to_torch(), (jacobian.adjoint() @ df).to_torch()
        )

        with pytest.raises(TypeError):
            jacobian.adjoint() @ jacobian.adjoint()
        with pytest.raises(TypeError):
            jacobian @ jacobian
        with pytest.raises(TypeError):
            jacobian.adjoint() @ dw
        with pytest.raises(TypeError):
            df @ jacobian.adjoint()


@pytest.mark.parametrize(
    "get_task",
    [
        get_fullyconnect_task,
        get_conv_task,
        get_conv1d_task,
        get_embedding_task,
        get_linear_fc_task,
    ],
)
def test_factored_jacobian_products(get_task):
    loader, layer_collection, _, model, function = get_task()
    dense = Jacobian(model, loader, function, PFMapDense, layer_collection)
    factored = Jacobian(model, loader, function, PFMapBlocks, layer_collection)

    torch.testing.assert_close(factored.to_torch(), dense.to_torch())
    for (i, j, dense_vector), (block_i, block_j, block_vector) in zip(
        dense.iter_f_dim(), factored.iter_f_dim()
    ):
        assert (i, j) == (block_i, block_j)
        assert isinstance(dense_vector, PVector)
        assert isinstance(block_vector, PVector)
        torch.testing.assert_close(dense_vector.to_torch(), dense.to_torch()[i, j])
        torch.testing.assert_close(block_vector.to_torch(), factored.to_torch()[i, j])

    for layer_id in layer_collection.layers:
        factored_block = factored.to_layer_block(layer_id)
        dense_block = dense.to_layer_block(layer_id)
        for (i, j, dense_vector), (block_i, block_j, block_vector) in zip(
            dense_block.iter_f_dim(), factored_block.iter_f_dim()
        ):
            assert (i, j) == (block_i, block_j)
            assert isinstance(dense_vector, PVectorBlock)
            assert isinstance(block_vector, PVectorBlock)
            torch.testing.assert_close(
                dense_vector.to_torch(), dense_block.to_torch()[i, j]
            )
            torch.testing.assert_close(
                block_vector.to_torch(), factored_block.to_torch()[i, j]
            )
        torch.testing.assert_close(factored_block.weight, dense_block.weight)
        if factored_block.layer.has_bias():
            torch.testing.assert_close(factored_block.bias, dense_block.bias)
        else:
            assert factored_block.bias is None
        for expected, actual in zip(
            dense_block.to_tuple(), factored_block.to_tuple()
        ):
            torch.testing.assert_close(actual, expected)

    parameter_map = PFMapDense(
        layer_collection,
        data=torch.randn(2, 3, layer_collection.numel(), dtype=dense.to_torch().dtype),
    )
    parameter_vector = random_pvector(layer_collection, dtype=dense.to_torch().dtype)
    function_vector = FVector(
        torch.randn(factored.size(0), factored.size(1), dtype=dense.to_torch().dtype)
    )
    function_map = PFMapDense(
        layer_collection,
        data=torch.randn(
            factored.size(0), factored.size(1), 4, dtype=dense.to_torch().dtype
        ),
    )

    torch.testing.assert_close(
        factored.jvp(parameter_vector).to_torch(),
        dense.jvp(parameter_vector).to_torch(),
    )
    torch.testing.assert_close(
        factored.vjp(function_vector).to_torch(), dense.vjp(function_vector).to_torch()
    )
    torch.testing.assert_close(
        factored.batched_jvp(parameter_map).to_torch(),
        dense.batched_jvp(parameter_map).to_torch(),
    )
    torch.testing.assert_close(
        factored.batched_vjp(function_map).to_torch(),
        dense.batched_vjp(function_map).to_torch(),
    )
    torch.testing.assert_close(
        function_vector.to_torch().mul(factored.jvp(parameter_vector).to_torch()).sum(),
        parameter_vector.to_torch().dot(factored.vjp(function_vector).to_torch()),
    )


def test_pmat_abstract_mmap_uses_pmap_dimension_iterator():
    _, layer_collection, _, _, _ = get_fullyconnect_task()
    matrix_data = torch.randn(
        layer_collection.numel(), layer_collection.numel(), dtype=torch.float64
    )
    pfmap_data = torch.randn(2, 3, layer_collection.numel(), dtype=torch.float64)
    matrix = PMatDense(layer_collection, generator=None, data=matrix_data)
    pfmap = PFMapDense(layer_collection, data=pfmap_data)

    result = matrix.mmap(pfmap)

    torch.testing.assert_close(
        result.to_torch(), torch.matmul(pfmap_data, matrix_data.T)
    )


@pytest.mark.parametrize("get_task", [get_conv_task, get_embedding_task])
def test_factored_backend_stores_raw_inputs(get_task):
    loader, layer_collection, _, model, function = get_task()
    factored = Jacobian(model, loader, function, PFMapBlocks, layer_collection)

    for layer_id, block in factored.data.items():
        if not isinstance(block, PFMapBlockFactored):
            continue
        assert block._raw
        assert block.size() == torch.Size(
            (factored.size(0), factored.size(1), layer_collection[layer_id].numel())
        )
        assert block.x.shape[0] == len(loader.dataset)
        assert block.gy.shape[:2] == (factored.size(0), factored.size(1))
        assert block.activations.shape[1] == block.output_gradients.shape[2]


def test_factored_map_to_preserves_embedding_indices_and_converts_dtype():
    loader, layer_collection, _, model, function = get_embedding_task()
    dense = Jacobian(model, loader, function, PFMapDense, layer_collection)
    factored = Jacobian(model, loader, function, PFMapBlocks, layer_collection)

    converted = factored.to(dtype=torch.float64)
    torch.testing.assert_close(
        converted.to_torch(), dense.to(dtype=torch.float64).to_torch()
    )
    for block in converted.data.values():
        assert not block._raw
        assert block.size() == block.to_torch().size()
    assert all(
        block.to_torch().dtype == torch.float64 for block in converted.data.values()
    )


def test_factored_ekfac_mmap_does_not_materialize_input_map(monkeypatch):
    loader, layer_collection, _, model, function = get_fullyconnect_task()
    from nngeometry.backend import TorchHooksJacobianBackend
    from nngeometry.object.pspace import PMatEKFAC

    generator = TorchHooksJacobianBackend(model, function=function)
    matrix = PMatEKFAC(
        layer_collection=layer_collection, generator=generator, examples=loader
    )
    matrix.update_diag(loader)
    factored = Jacobian(model, loader, function, PFMapBlocks, layer_collection)

    def fail_dense_conversion(*args, **kwargs):
        raise AssertionError("factored EKFAC map multiplication converted a block")

    monkeypatch.setattr(PFMapBlockFactored, "to_torch", fail_dense_conversion)
    result = matrix.mmap(factored)
    assert all(isinstance(block, PFMapBlockDense) for block in result.data.values())


def test_factored_jacobian_falls_back_to_dense_for_unsupported_layer():
    loader, layer_collection, _, model, function = get_conv_gn_task()
    dense = Jacobian(model, loader, function, PFMapDense, layer_collection)
    mixed = Jacobian(model, loader, function, PFMapBlocks, layer_collection)

    torch.testing.assert_close(mixed.to_torch(), dense.to_torch())
    assert any(isinstance(block, PFMapBlockDense) for block in mixed.data.values())


def test_factored_jvp_vjp_with_unsupported_layer():
    from nngeometry.backend import TorchHooksJacobianBackend

    loader, layer_collection, _, model, function = get_conv_gn_task()
    dense = Jacobian(model, loader, function, PFMapDense, layer_collection)
    generator = TorchHooksJacobianBackend(model, function=function)
    factors = generator.get_jacobian_factored(loader, layer_collection)
    module_map = layer_collection.get_layerid_module_map(model)
    mixed = PFMapBlocks(
        layer_collection,
        data={
            layer_id: PFMapBlockFactored(
                factors[layer_id],
                layer,
                mod=module_map[layer_id],
                raw=True,
            )
            for layer_id, layer in layer_collection.layers.items()
        },
    )

    assert any(block._supports_factored_operations for block in mixed.data.values())
    assert any(not block._supports_factored_operations for block in mixed.data.values())
    torch.testing.assert_close(mixed.to_torch(), dense.to_torch())

    parameter_vector = random_pvector(layer_collection, dtype=dense.to_torch().dtype)
    function_vector = FVector(
        torch.randn(mixed.size(0), mixed.size(1), dtype=dense.to_torch().dtype)
    )
    torch.testing.assert_close(
        mixed.jvp(parameter_vector).to_torch(), dense.jvp(parameter_vector).to_torch()
    )
    torch.testing.assert_close(
        mixed.vjp(function_vector).to_torch(), dense.vjp(function_vector).to_torch()
    )


def test_raw_unsupported_factored_block_falls_back_to_dense():
    from nngeometry.backend import TorchHooksJacobianBackend

    loader, layer_collection, _, model, function = get_conv_gn_task()
    dense = Jacobian(model, loader, function, PFMapDense, layer_collection)

    generator = TorchHooksJacobianBackend(model, function=function)
    factors = generator.get_jacobian_factored(loader, layer_collection)
    module_map = layer_collection.get_layerid_module_map(model)
    raw_blocks = {
        layer_id: PFMapBlockFactored(
            factors[layer_id],
            layer,
            mod=module_map[layer_id],
            raw=True,
        )
        for layer_id, layer in layer_collection.layers.items()
    }

    layer_id = next(
        layer_id
        for layer_id, block in raw_blocks.items()
        if not block._supports_factored_operations
    )
    block = raw_blocks[layer_id]
    expected = dense.to_layer_block(layer_id)

    torch.testing.assert_close(block.weight, expected.weight)
    torch.testing.assert_close(block.bias, expected.bias)
    for actual, reference in zip(block.to_tuple(), expected.to_tuple()):
        torch.testing.assert_close(actual, reference)

    parameter_vector = random_pvector(layer_collection, dtype=dense.to_torch().dtype)
    function_vector = FVector(
        torch.randn(dense.size(0), dense.size(1), dtype=dense.to_torch().dtype)
    )
    parameter_block = parameter_vector.to_pvectorblock_layer(layer_id)

    torch.testing.assert_close(
        block.jvp(parameter_block),
        expected.jvp(parameter_block),
    )
    torch.testing.assert_close(
        block.vjp(function_vector).to_torch(),
        expected.vjp(function_vector).to_torch(),
    )


def test_mixed_pfmap_block_representations():
    loader, layer_collection, _, model, function = get_fullyconnect_task()
    dense = Jacobian(model, loader, function, PFMapDense, layer_collection)
    factored = Jacobian(model, loader, function, PFMapBlocks, layer_collection)
    layer_ids = list(layer_collection.layers)
    mixed = PFMapBlocks(
        layer_collection,
        data={
            layer_id: (
                dense.to_layer_block(layer_id)
                if index % 2 == 0
                else factored.to_layer_block(layer_id)
            )
            for index, layer_id in enumerate(layer_ids)
        },
    )

    assert any(isinstance(block, PFMapBlockDense) for block in mixed.data.values())
    assert any(isinstance(block, PFMapBlockFactored) for block in mixed.data.values())
    torch.testing.assert_close(mixed.to_torch(), dense.to_torch())

    parameter_vector = random_pvector(layer_collection, dtype=dense.to_torch().dtype)
    function_vector = FVector(
        torch.randn(mixed.size(0), mixed.size(1), dtype=dense.to_torch().dtype)
    )
    parameter_map = PFMapDense(
        layer_collection,
        data=torch.randn(2, 3, layer_collection.numel(), dtype=dense.to_torch().dtype),
    )
    function_map = PFMapDense(
        layer_collection,
        data=torch.randn(mixed.size(0), mixed.size(1), 4, dtype=dense.to_torch().dtype),
    )

    torch.testing.assert_close(
        mixed.jvp(parameter_vector).to_torch(),
        dense.jvp(parameter_vector).to_torch(),
    )
    torch.testing.assert_close(
        mixed.vjp(function_vector).to_torch(), dense.vjp(function_vector).to_torch()
    )
    torch.testing.assert_close(
        mixed.batched_jvp(parameter_map).to_torch(),
        dense.batched_jvp(parameter_map).to_torch(),
    )
    torch.testing.assert_close(
        mixed.batched_vjp(function_map).to_torch(),
        dense.batched_vjp(function_map).to_torch(),
    )


def test_factored_jacobian_rejects_centering():
    loader, layer_collection, _, model, function = get_fullyconnect_task()
    from nngeometry.backend import TorchHooksJacobianBackend

    backend = TorchHooksJacobianBackend(model, function=function, centering=True)
    with pytest.raises(NotImplementedError, match="centered"):
        PFMapBlocks(
            generator=backend, examples=loader, layer_collection=layer_collection
        )


def test_factored_jacobian_blockdiag_consumers():
    loader, layer_collection, _, model, function = get_fullyconnect_task()
    dense = Jacobian(model, loader, function, PFMapDense, layer_collection)
    factored = Jacobian(model, loader, function, PFMapBlocks, layer_collection)
    blocks = {
        layer_id: PBlockDense(
            torch.eye(layer.numel(), dtype=dense.to_torch().dtype), layer
        )
        for layer_id, layer in layer_collection.layers.items()
    }
    pmat = PMatBlockDiag(layer_collection, generator=None, data=blocks)

    torch.testing.assert_close(
        pmat.mapTMmap(factored, reduction="diag"),
        pmat.mapTMmap(dense, reduction="diag"),
    )
    product = pmat @ factored.adjoint()
    torch.testing.assert_close(product.adjoint().to_torch(), dense.to_torch())


def test_factored_embedding_map_quadratic_form():
    loader, layer_collection, _, model, function = get_embedding_task()
    dense = Jacobian(model, loader, function, PFMapDense, layer_collection)
    factored = Jacobian(model, loader, function, PFMapBlocks, layer_collection)
    blocks = {
        layer_id: PBlockDense(
            torch.eye(layer.numel(), dtype=dense.to_torch().dtype), layer
        )
        for layer_id, layer in layer_collection.layers.items()
    }
    pmat = PMatBlockDiag(layer_collection, generator=None, data=blocks)

    torch.testing.assert_close(
        pmat.mapTMmap(factored, reduction="diag"),
        pmat.mapTMmap(dense, reduction="diag"),
    )
    torch.testing.assert_close(
        (pmat @ factored.adjoint()).adjoint().to_torch(), dense.to_torch()
    )


def test_fspace_dense_multiplication_with_factored_map():
    loader, layer_collection, _, model, function = get_fullyconnect_task()
    dense = Jacobian(model, loader, function, PFMapDense, layer_collection)
    factored = Jacobian(model, loader, function, PFMapBlocks, layer_collection)
    fmat = FMatDense(
        layer_collection,
        generator=None,
        data=torch.eye(factored.size(0) * factored.size(1)).reshape(
            factored.size(0), factored.size(1), factored.size(0), factored.size(1)
        ),
    )

    with pytest.warns(UserWarning, match="loses the memory benefit"):
        factored_product = (fmat @ factored).to_torch()
    torch.testing.assert_close(factored_product, (fmat @ dense).to_torch())


def test_fspace_dense_solve_with_factored_map():
    loader, layer_collection, _, model, function = get_fullyconnect_task()
    dense = Jacobian(model, loader, function, PFMapDense, layer_collection)
    factored = Jacobian(model, loader, function, PFMapBlocks, layer_collection)
    fmat = FMatDense(
        layer_collection,
        generator=None,
        data=torch.eye(dense.size(0) * dense.size(1)).reshape(
            dense.size(0), dense.size(1), dense.size(0), dense.size(1)
        ),
    )

    assert any(
        isinstance(block, PFMapBlockFactored) for block in factored.data.values()
    )
    torch.testing.assert_close(
        fmat.solve(factored, regul=1e-4).to_torch(),
        fmat.solve(dense, regul=1e-4).to_torch(),
    )
