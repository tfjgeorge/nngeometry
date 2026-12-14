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
from nngeometry.object.map import PFMapDense, random_pfmap
from nngeometry.object.pspace import (
    PMatBlockDiag,
    PMatDense,
    PMatDiag,
    PMatEKFAC,
    PMatKFAC,
    PMatQuasiDiag,
)
from nngeometry.object.pspace.pblocks import (
    PBlockDense,
    PBlockEKFAC,
    PBlockKFAC,
    PBlockQuasiDiag,
)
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


def test_blocks():
    for get_task in nonlinear_tasks:
        loader, lc, parameters, model1, function1 = get_task()
        _, _, _, model2, function2 = get_task()

        generator1 = TorchHooksJacobianBackend(model=model1, function=function1)
        generator2 = TorchHooksJacobianBackend(model=model2, function=function2)
        M_blocks1 = PMatBlockDiag(
            generator=generator1, examples=loader, layer_collection=lc
        )
        M_blocks2 = PMatBlockDiag(
            generator=generator2, examples=loader, layer_collection=lc
        )

        prod = M_blocks1.mm(M_blocks2)

        M_blocks1_tensor = M_blocks1.to_torch()
        M_blocks2_tensor = M_blocks2.to_torch()

        prod_tensor = prod.to_torch()

        check_tensors(torch.mm(M_blocks1_tensor, M_blocks2_tensor), prod_tensor)


def test_blockdiag_arithmetic_preserves_block_representation():
    loader, lc, _, model, function = get_fullyconnect_task()
    generator = TorchHooksJacobianBackend(model=model, function=function)
    for matrix_type, block_type in (
        (PMatKFAC, PBlockKFAC),
        (PMatEKFAC, PBlockEKFAC),
        (PMatQuasiDiag, PBlockQuasiDiag),
    ):
        matrix = matrix_type(
            generator=generator, examples=loader, layer_collection=lc
        )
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


def test_blocks_dense_operations():
    loader, lc, _, model, function = get_linear_3d_task()
    generator = TorchHooksJacobianBackend(model=model, function=function)
    blocks = PMatBlockDiag(
        generator=generator, examples=loader, layer_collection=lc
    )
    other = PMatBlockDiag(generator=generator, data=blocks.data, layer_collection=lc)
    vector = random_pvector(layer_collection=lc)
    pfmap = random_pfmap(layer_collection=lc, output_size=(2, 3))

    assert all(isinstance(block, PBlockDense) for block in blocks.data.values())
    dense = blocks.to_torch()
    torch.testing.assert_close(blocks.trace(), torch.trace(dense))
    with pytest.warns(DeprecationWarning):
        torch.testing.assert_close(blocks.frobenius_norm(), torch.linalg.norm(dense))
    torch.testing.assert_close(blocks.get_diag(), torch.diag(dense))
    assert blocks.get_device() == dense.device
    assert blocks.size() == dense.shape
    assert blocks.size(0) == dense.size(0)
    for layer_id, layer in lc.layers.items():
        start = lc.p_pos[layer_id]
        reference_block = dense[
            start : start + layer.numel(), start : start + layer.numel()
        ]
        torch.testing.assert_close(
            blocks.get_block_torch(layer_id), reference_block
        )
        block = blocks.data[layer_id]
        torch.testing.assert_close(block.to_torch(), reference_block)
        torch.testing.assert_close(block.trace(), torch.trace(reference_block))
        torch.testing.assert_close(block.get_diag(), torch.diag(reference_block))
        torch.testing.assert_close(block.norm(), torch.linalg.norm(reference_block))
        for order in (None, "fro", 2, -2):
            torch.testing.assert_close(
                block.norm(order),
                torch.linalg.norm(reference_block, ord=order),
            )
        vector_parts = vector.to_torch_layer(layer_id)
        block_vector = torch.cat([part.reshape(-1) for part in vector_parts])
        torch.testing.assert_close(
            block.mv(block_vector),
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
            block.solvePVec(block_vector, regul=1e-3),
            torch.linalg.solve(regularized_block, block_vector),
        )
        torch.testing.assert_close(
            block.solvePVec(block_vector, regul=1e-3, solve=torch.linalg.solve),
            torch.linalg.solve(regularized_block, block_vector),
        )
        torch.testing.assert_close(
            block.inv(1e-3).to_torch(),
            torch.linalg.inv(regularized_block),
        )
        torch.testing.assert_close(
            (block + block).to_torch(), 2 * reference_block
        )
        torch.testing.assert_close(
            (block - block).to_torch(), torch.zeros_like(reference_block)
        )
        torch.testing.assert_close(
            (2.5 * block).to_torch(), 2.5 * reference_block
        )

    for order in (None, "fro", 2, -2):
        torch.testing.assert_close(
            blocks.norm(order), torch.linalg.norm(dense, ord=order)
        )
    torch.testing.assert_close(
        blocks.mv(vector).to_torch(), torch.mv(dense, vector.to_torch())
    )
    torch.testing.assert_close(
        (blocks @ vector).to_torch(), torch.mv(dense, vector.to_torch())
    )
    torch.testing.assert_close(
        blocks.vTMv(vector),
        torch.dot(vector.to_torch(), torch.mv(dense, vector.to_torch())),
    )
    regularized = dense + 1e-3 * torch.eye(
        dense.size(0), device=dense.device, dtype=dense.dtype
    )
    torch.testing.assert_close(
        blocks.solve(vector, regul=1e-3).to_torch(),
        torch.linalg.solve(regularized, vector.to_torch()),
    )
    torch.testing.assert_close(
        blocks.solve(pfmap, regul=1e-3).to_torch(),
        torch.linalg.solve(
            regularized, pfmap.to_torch().reshape(-1, dense.size(0)).T
        )
        .T.reshape_as(pfmap.to_torch()),
    )
    torch.testing.assert_close(
        blocks.inv(1e-3).to_torch(), torch.linalg.inv(regularized)
    )
    torch.testing.assert_close((blocks + other).to_torch(), 2 * dense)
    torch.testing.assert_close(
        (blocks - other).to_torch(), torch.zeros_like(dense)
    )
    torch.testing.assert_close((2.5 * blocks).to_torch(), 2.5 * dense)
    torch.testing.assert_close(
        blocks.mm(other).to_torch(), torch.mm(dense, dense)
    )
    torch.testing.assert_close(
        blocks.mmap(pfmap).to_torch(),
        torch.matmul(pfmap.to_torch(), dense),
    )
    torch.testing.assert_close(
        (blocks @ pfmap.adjoint()).adjoint().to_torch(),
        torch.matmul(pfmap.to_torch(), dense),
    )
    explicit_quadratic = torch.einsum(
        "...i,ij,...j->...", pfmap.to_torch(), dense, pfmap.to_torch()
    )
    torch.testing.assert_close(
        blocks.mapTMmap(pfmap, reduction="diag"), explicit_quadratic
    )
    torch.testing.assert_close(
        blocks.mapTMmap(pfmap, reduction="sum"), explicit_quadratic.sum(dim=0)
    )
    restored = pickle.loads(pickle.dumps(blocks))
    torch.testing.assert_close(restored.to_torch(), blocks.to_torch())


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
