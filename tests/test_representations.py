import pickle

import pytest
import torch
from tasks import (
    get_conv_gn_task,
    get_conv_task,
    get_fullyconnect_task,
    get_linear_3d_task,
)
from utils import check_tensors

from nngeometry.backend import TorchHooksJacobianBackend
from nngeometry.layercollection import LayerCollection, LinearLayer
from nngeometry.object import (
    PBlockDense,
    PBlockDiag,
    PBlockEKFAC,
    PBlockKFAC,
    PBlockQuasiDiag,
    PFMapBlocks,
    PFMapDense,
    PMatBlockDiag,
    PMatDense,
    PMatDiag,
    PMatEKFAC,
    PMatKFAC,
    PMatQuasiDiag,
)
from nngeometry.object.map import PFMapBlockFactored, random_pfmap
from nngeometry.object.vector import random_pvector

nonlinear_tasks = [get_conv_gn_task, get_fullyconnect_task, get_conv_task]

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


@pytest.fixture(autouse=True)
def make_test_deterministic():
    torch.manual_seed(1234)
    yield


def test_diag():
    for get_task in nonlinear_tasks:
        loader, lc, parameters, model1, function1 = get_task()
        _, _, _, model2, function2 = get_task()

        generator1 = TorchHooksJacobianBackend(model=model1, function=function1)
        generator2 = TorchHooksJacobianBackend(model=model2, function=function2)
        M_diag1 = PMatDiag(generator=generator1, examples=loader, layer_collection=lc)
        M_diag2 = PMatDiag(generator=generator2, examples=loader, layer_collection=lc)

        prod = M_diag1.mm(M_diag2)

        M_diag1_tensor = M_diag1.to_torch()
        M_diag2_tensor = M_diag2.to_torch()

        prod_tensor = prod.to_torch()

        check_tensors(torch.mm(M_diag1_tensor, M_diag2_tensor), prod_tensor)


def test_dense():
    for get_task in nonlinear_tasks:
        loader, lc, parameters, model1, function1 = get_task()
        _, _, _, model2, function2 = get_task()

        generator1 = TorchHooksJacobianBackend(model=model1, function=function1)
        generator2 = TorchHooksJacobianBackend(model=model2, function=function2)
        M_dense1 = PMatDense(generator=generator1, examples=loader, layer_collection=lc)
        M_dense2 = PMatDense(generator=generator2, examples=loader, layer_collection=lc)

        # mm between 2 PMapDense
        prod = M_dense1.mm(M_dense2)

        M_dense1_tensor = M_dense1.to_torch()
        M_dense2_tensor = M_dense2.to_torch()

        prod_tensor = prod.to_torch()

        check_tensors(torch.mm(M_dense1_tensor, M_dense2_tensor), prod_tensor)

        # matmul with pfmap
        pfmap = random_pfmap(layer_collection=lc, output_size=(3, 4))
        torch.testing.assert_close(
            torch.mm(pfmap.to_torch().view(3 * 4, -1), M_dense1_tensor).view(3, 4, -1),
            (M_dense1 @ pfmap.adjoint()).adjoint().to_torch(),
        )

        M_dense1 @ pfmap.adjoint()
        with pytest.raises(TypeError):
            M_dense1 @ pfmap
        with pytest.raises(TypeError):
            pfmap @ M_dense1
        with pytest.raises(TypeError):
            pfmap.adjoint() @ M_dense1

        # matmul with pvector
        v = random_pvector(layer_collection=lc)
        torch.testing.assert_close(
            torch.mv(M_dense1_tensor, v.to_torch()), (M_dense1 @ v).to_torch()
        )


def test_blockdiag():
    for get_task in nonlinear_tasks:
        loader, lc, parameters, model1, function1 = get_task()
        _, _, _, model2, function2 = get_task()

        generator1 = TorchHooksJacobianBackend(model=model1, function=function1)
        generator2 = TorchHooksJacobianBackend(model=model2, function=function2)
        M_blockdiag1 = PMatBlockDiag(
            generator=generator1, examples=loader, layer_collection=lc
        )
        M_blockdiag2 = PMatBlockDiag(
            generator=generator2, examples=loader, layer_collection=lc
        )

        prod = M_blockdiag1.mm(M_blockdiag2)

        M_blockdiag1_tensor = M_blockdiag1.to_torch()
        M_blockdiag2_tensor = M_blockdiag2.to_torch()

        prod_tensor = prod.to_torch()

        check_tensors(torch.mm(M_blockdiag1_tensor, M_blockdiag2_tensor), prod_tensor)


def test_blockdiag_arithmetic_preserves_block_representation():
    loader, lc, _, model, function = get_fullyconnect_task()
    generator = TorchHooksJacobianBackend(model=model, function=function)
    for matrix_type, block_type in (
        (PMatKFAC, PBlockKFAC),
        (PMatEKFAC, PBlockEKFAC),
        (PMatQuasiDiag, PBlockQuasiDiag),
    ):
        matrix = matrix_type(generator=generator, examples=loader, layer_collection=lc)
        if isinstance(matrix, PMatEKFAC):
            matrix.update_diag(loader)
        dense = matrix.to_torch()

        added = matrix + matrix
        subtracted = matrix - matrix
        scaled = 2 * matrix

        for result in (added, subtracted, scaled):
            assert all(isinstance(block, block_type) for block in result.data.values())
        torch.testing.assert_close(added.to_torch(), 2 * dense)
        torch.testing.assert_close(subtracted.to_torch(), torch.zeros_like(dense))
        torch.testing.assert_close(scaled.to_torch(), 2 * dense)


def test_quasidiag_matrix_multiplication_is_unsupported():
    loader, lc, _, model, function = get_fullyconnect_task()
    generator = TorchHooksJacobianBackend(model=model, function=function)
    matrix = PMatQuasiDiag(generator=generator, examples=loader, layer_collection=lc)

    with pytest.raises(NotImplementedError):
        matrix.mm(matrix)


def test_blockdiag_diagonal_blocks_match_pmatdiag():
    loader, lc, _, model, function = get_conv_gn_task()
    generator = TorchHooksJacobianBackend(model=model, function=function)
    block_types = {
        layer_id: (PBlockDiag if index % 2 == 0 else PBlockDense)
        for index, layer_id in enumerate(lc.layers)
    }
    mixed = PMatBlockDiag(
        generator=generator,
        examples=loader,
        layer_collection=lc,
        block_types=block_types,
    )
    diagonal = PMatBlockDiag(
        generator=generator,
        examples=loader,
        layer_collection=lc,
        block_types={layer_id: PBlockDiag for layer_id in lc.layers},
    )
    reference = PMatDiag(generator=generator, examples=loader, layer_collection=lc)

    assert any(isinstance(block, PBlockDiag) for block in mixed.data.values())
    assert any(isinstance(block, PBlockDense) for block in mixed.data.values())
    for block in diagonal.data.values():
        for order in (2, -2):
            torch.testing.assert_close(
                block.norm(ord=order), torch.linalg.norm(block.to_torch(), ord=order)
            )
    torch.testing.assert_close(diagonal.to_torch(), reference.to_torch())
    torch.testing.assert_close(diagonal.get_diag(), reference.get_diag())
    torch.testing.assert_close(mixed.get_diag(), reference.get_diag())
    with pytest.raises(NotImplementedError):
        mixed.mm(diagonal)
    with pytest.raises(NotImplementedError):
        diagonal.mm(mixed)

    vector = random_pvector(layer_collection=lc)
    torch.testing.assert_close(
        diagonal.mv(vector).to_torch(), reference.mv(vector).to_torch()
    )
    torch.testing.assert_close(diagonal.vTMv(vector), reference.vTMv(vector))
    torch.testing.assert_close(diagonal.trace(), reference.trace())
    torch.testing.assert_close(diagonal.norm(ord="fro"), reference.norm(ord="fro"))

    pinv = diagonal.pinv(atol=1e-6)
    assert all(isinstance(block, PBlockDiag) for block in pinv.data.values())
    torch.testing.assert_close(
        pinv.to_torch(), torch.linalg.pinv(diagonal.to_torch(), atol=1e-6)
    )

    regul = 1e-5
    inverse = diagonal.inv(regul=regul)
    powered = diagonal.pow(2, regul=regul)
    added = diagonal + diagonal
    subtracted = diagonal - diagonal
    scaled = 2 * diagonal
    for result in (inverse, powered, added, subtracted, scaled):
        assert all(isinstance(block, PBlockDiag) for block in result.data.values())
    torch.testing.assert_close(
        inverse.to_torch(),
        torch.diag(1 / (diagonal.get_diag() + regul)),
    )
    torch.testing.assert_close(
        powered.to_torch(), torch.diag((diagonal.get_diag() + regul) ** 2)
    )
    torch.testing.assert_close(added.to_torch(), 2 * diagonal.to_torch())
    torch.testing.assert_close(
        subtracted.to_torch(), torch.zeros_like(diagonal.to_torch())
    )
    torch.testing.assert_close(scaled.to_torch(), 2 * diagonal.to_torch())

    torch.testing.assert_close(
        diagonal.solvePVec(diagonal.mv(vector), regul=regul).to_torch(),
        reference.solvePVec(reference.mv(vector), regul=regul).to_torch(),
    )


def test_blockdiag_dense_operations():
    loader, lc, _, model, function = get_linear_3d_task()
    generator = TorchHooksJacobianBackend(model=model, function=function)
    blockdiag = PMatBlockDiag(generator=generator, examples=loader, layer_collection=lc)
    other = PMatBlockDiag(generator=generator, data=blockdiag.data, layer_collection=lc)
    vector = random_pvector(layer_collection=lc)
    pfmap = random_pfmap(layer_collection=lc, output_size=(2, 3))

    assert all(isinstance(block, PBlockDense) for block in blockdiag.data.values())
    dense = blockdiag.to_torch()
    torch.testing.assert_close(blockdiag.trace(), torch.trace(dense))
    with pytest.warns(DeprecationWarning):
        torch.testing.assert_close(blockdiag.frobenius_norm(), torch.linalg.norm(dense))
    torch.testing.assert_close(blockdiag.get_diag(), torch.diag(dense))
    assert blockdiag.get_device() == dense.device
    assert blockdiag.size() == dense.shape
    assert blockdiag.size(0) == dense.size(0)
    for layer_id, layer in lc.layers.items():
        start = lc.p_pos[layer_id]
        reference_block = dense[
            start : start + layer.numel(), start : start + layer.numel()
        ]
        torch.testing.assert_close(blockdiag.get_block_torch(layer_id), reference_block)
        block = blockdiag.data[layer_id]
        torch.testing.assert_close(block.to_torch(), reference_block)
        torch.testing.assert_close(block.trace(), torch.trace(reference_block))
        torch.testing.assert_close(block.get_diag(), torch.diag(reference_block))
        torch.testing.assert_close(block.norm(), torch.linalg.norm(reference_block))
        for order in (None, "fro", 2, -2):
            torch.testing.assert_close(
                block.norm(order),
                torch.linalg.norm(reference_block, ord=order),
            )
        vector_block = vector.to_pvectorblock_layer(layer_id)
        block_vector = vector_block.to_torch().reshape(-1)
        torch.testing.assert_close(
            block.mv(vector_block).to_torch().reshape(-1),
            torch.mv(reference_block, block_vector),
        )
        torch.testing.assert_close(
            block.mm(block).to_torch(),
            torch.mm(reference_block, reference_block),
        )
        regularized_block = reference_block + 1e-3 * torch.eye(
            reference_block.size(0),
            device=reference_block.device,
            dtype=reference_block.dtype,
        )
        torch.testing.assert_close(
            block.solvePVec(vector_block, regul=1e-3).to_torch().reshape(-1),
            torch.linalg.solve(regularized_block, block_vector),
        )
        torch.testing.assert_close(
            block.solvePVec(vector_block, regul=1e-3, solve=torch.linalg.solve)
            .to_torch()
            .reshape(-1),
            torch.linalg.solve(regularized_block, block_vector),
        )
        torch.testing.assert_close(
            block.inv(1e-3).to_torch(),
            torch.linalg.inv(regularized_block),
        )
        torch.testing.assert_close((block + block).to_torch(), 2 * reference_block)
        torch.testing.assert_close(
            (block - block).to_torch(), torch.zeros_like(reference_block)
        )
        torch.testing.assert_close((2.5 * block).to_torch(), 2.5 * reference_block)

    for order in (None, "fro", 2, -2):
        torch.testing.assert_close(
            blockdiag.norm(order), torch.linalg.norm(dense, ord=order)
        )
    torch.testing.assert_close(
        blockdiag.mv(vector).to_torch(), torch.mv(dense, vector.to_torch())
    )
    torch.testing.assert_close(
        (blockdiag @ vector).to_torch(), torch.mv(dense, vector.to_torch())
    )
    torch.testing.assert_close(
        blockdiag.vTMv(vector),
        torch.dot(vector.to_torch(), torch.mv(dense, vector.to_torch())),
    )
    regularized = dense + 1e-3 * torch.eye(
        dense.size(0), device=dense.device, dtype=dense.dtype
    )
    torch.testing.assert_close(
        blockdiag.solve(vector, regul=1e-3).to_torch(),
        torch.linalg.solve(regularized, vector.to_torch()),
    )
    torch.testing.assert_close(
        blockdiag.solve(pfmap, regul=1e-3).to_torch(),
        torch.linalg.solve(
            regularized, pfmap.to_torch().reshape(-1, dense.size(0)).T
        ).T.reshape_as(pfmap.to_torch()),
    )
    torch.testing.assert_close(
        blockdiag.inv(1e-3).to_torch(), torch.linalg.inv(regularized)
    )
    pinv = blockdiag.pinv(atol=1e-6)
    assert all(isinstance(block, PBlockDense) for block in pinv.data.values())
    for layer_id, block in blockdiag.data.items():
        torch.testing.assert_close(
            pinv.data[layer_id].to_torch(),
            torch.linalg.pinv(block.to_torch(), atol=1e-6),
        )
    torch.testing.assert_close((blockdiag + other).to_torch(), 2 * dense)
    torch.testing.assert_close((blockdiag - other).to_torch(), torch.zeros_like(dense))
    torch.testing.assert_close((2.5 * blockdiag).to_torch(), 2.5 * dense)
    torch.testing.assert_close(blockdiag.mm(other).to_torch(), torch.mm(dense, dense))
    torch.testing.assert_close(
        blockdiag.mmap(pfmap).to_torch(),
        torch.matmul(pfmap.to_torch(), dense),
    )
    torch.testing.assert_close(
        (blockdiag @ pfmap.adjoint()).adjoint().to_torch(),
        torch.matmul(pfmap.to_torch(), dense),
    )
    explicit_quadratic = torch.einsum(
        "...i,ij,...j->...", pfmap.to_torch(), dense, pfmap.to_torch()
    )
    torch.testing.assert_close(
        blockdiag.mapTMmap(pfmap, reduction="diag"), explicit_quadratic
    )
    torch.testing.assert_close(
        blockdiag.mapTMmap(pfmap, reduction="sum"), explicit_quadratic.sum(dim=0)
    )
    restored = pickle.loads(pickle.dumps(blockdiag))
    torch.testing.assert_close(restored.to_torch(), blockdiag.to_torch())


def test_blockdiag_dense_with_factored_map():
    layer = LinearLayer(in_features=2, out_features=2)
    layers = LayerCollection()
    layers.add_layer("linear", layer)

    factor = torch.randn(6, 6, dtype=torch.float64)
    matrix = factor @ factor.T + torch.eye(6, dtype=factor.dtype)
    blockdiag = PMatBlockDiag(
        layer_collection=layers,
        generator=None,
        data={"linear": PBlockDense(matrix, layer=layer)},
    )

    factored_block = PFMapBlockFactored(
        (
            torch.randn(3, 1, 3, dtype=matrix.dtype),
            torch.randn(2, 3, 1, 2, dtype=matrix.dtype),
        ),
        layer=layer,
    )
    pfmap = PFMapBlocks(
        layer_collection=layers,
        data={"linear": factored_block},
    )
    jacobian = pfmap.to_torch()

    regul = 1e-3
    regularized = matrix + regul * torch.eye(6, dtype=matrix.dtype)
    expected_solve = torch.linalg.solve(
        regularized, jacobian.reshape(-1, 6).T
    ).T.reshape_as(jacobian)
    solved = blockdiag.solvePFMap(pfmap, regul=regul)
    assert isinstance(solved, PFMapBlocks)
    torch.testing.assert_close(solved.to_torch(), expected_solve)

    expected_quadratic = torch.einsum(
        "...i,ij,...j->...", jacobian, matrix, jacobian
    )
    torch.testing.assert_close(
        blockdiag.mapTMmap(pfmap, reduction="sum"),
        expected_quadratic.sum(dim=0),
    )


def test_pfmap():
    for get_task in nonlinear_tasks:
        loader, lc, parameters, model1, function1 = get_task()
        _, _, _, model2, function2 = get_task()

        generator1 = TorchHooksJacobianBackend(model=model1, function=function1)
        pfmap1 = PFMapDense(generator=generator1, examples=loader, layer_collection=lc)
        pfmap2 = random_pfmap(
            layer_collection=lc, output_size=(pfmap1.size(0), pfmap1.size(1))
        )

        torch.testing.assert_close(
            pfmap1.to_torch() + pfmap2.to_torch(), (pfmap1 + pfmap2).to_torch()
        )
        torch.testing.assert_close(1.23 * pfmap1.to_torch(), (1.23 * pfmap1).to_torch())
        torch.testing.assert_close(
            pfmap1.to_torch() - pfmap2.to_torch(), (pfmap1 - pfmap2).to_torch()
        )


def test_pfmap_factored_scalar_operations():
    loader, lc, _, model, function = get_fullyconnect_task()
    generator = TorchHooksJacobianBackend(model=model, function=function)
    dense = PFMapDense(generator=generator, examples=loader, layer_collection=lc)
    factored = PFMapBlocks(generator=generator, examples=loader, layer_collection=lc)

    expected = dense.to_torch()
    torch.testing.assert_close((1.23 * factored).to_torch(), 1.23 * expected)
    torch.testing.assert_close((factored * 1.23).to_torch(), 1.23 * expected)
    torch.testing.assert_close((factored / 1.23).to_torch(), expected / 1.23)
    torch.testing.assert_close(
        factored.to(dtype=torch.float64).to_torch(),
        dense.to(dtype=torch.float64).to_torch(),
    )
