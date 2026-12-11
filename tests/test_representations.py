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
from nngeometry.object.pspace import PMatBlockDiag, PMatBlocks, PMatDense, PMatDiag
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


def test_blocks_match_blockdiag():
    loader, lc, _, model, function = get_linear_3d_task()
    generator = TorchHooksJacobianBackend(model=model, function=function)
    blockdiag = PMatBlockDiag(
        generator=generator, examples=loader, layer_collection=lc
    )
    blocks_from_examples = PMatBlocks(
        generator=generator, examples=loader, layer_collection=lc
    )
    blocks = PMatBlocks(generator=generator, data=blockdiag.data, layer_collection=lc)
    other = PMatBlocks(generator=generator, data=blockdiag.data, layer_collection=lc)
    other_blockdiag = PMatBlockDiag(
        generator=generator, data=blockdiag.data, layer_collection=lc
    )
    vector = random_pvector(layer_collection=lc)
    pfmap = random_pfmap(layer_collection=lc, output_size=(2, 3))

    torch.testing.assert_close(blocks.to_torch(), blockdiag.to_torch())
    torch.testing.assert_close(blocks_from_examples.to_torch(), blockdiag.to_torch())
    torch.testing.assert_close(blocks.trace(), blockdiag.trace())
    with pytest.warns(DeprecationWarning):
        torch.testing.assert_close(blocks.frobenius_norm(), blockdiag.frobenius_norm())
    torch.testing.assert_close(blocks.get_diag(), blockdiag.get_diag())
    assert blocks.get_device() == blockdiag.get_device()
    assert blocks.size() == blockdiag.size()
    assert blocks.size(0) == blockdiag.size(0)
    for layer_id, layer in lc.layers.items():
        torch.testing.assert_close(
            blocks.get_block_torch(layer_id, layer),
            blockdiag.get_block_torch(layer_id, layer),
        )
        block = blocks.data[layer_id]
        torch.testing.assert_close(block.to_torch(), blockdiag.data[layer_id])
        torch.testing.assert_close(
            block.trace(), torch.trace(blockdiag.data[layer_id])
        )
        torch.testing.assert_close(
            block.get_diag(), torch.diag(blockdiag.data[layer_id])
        )
        torch.testing.assert_close(
            block.norm(), torch.linalg.norm(blockdiag.data[layer_id])
        )
        for order in (None, "fro", 2, -2):
            torch.testing.assert_close(
                block.norm(order),
                torch.linalg.norm(blockdiag.data[layer_id], ord=order),
            )
        vector_parts = vector.to_torch_layer(layer_id)
        block_vector = torch.cat([part.reshape(-1) for part in vector_parts])
        torch.testing.assert_close(
            block.mv(block_vector),
            torch.mv(blockdiag.data[layer_id], block_vector),
        )
        torch.testing.assert_close(
            block.mm(block).to_torch(),
            torch.mm(blockdiag.data[layer_id], blockdiag.data[layer_id]),
        )
        regularized_block = blockdiag.data[layer_id] + 1e-3 * torch.eye(
            blockdiag.data[layer_id].size(0),
            device=blockdiag.data[layer_id].device,
            dtype=blockdiag.data[layer_id].dtype,
        )
        torch.testing.assert_close(
            block.solve(block_vector, regul=1e-3),
            torch.linalg.solve(regularized_block, block_vector),
        )
        torch.testing.assert_close(
            block.inv(1e-3).to_torch(),
            torch.linalg.inv(regularized_block),
        )
        torch.testing.assert_close(
            (block + block).to_torch(), 2 * blockdiag.data[layer_id]
        )
        torch.testing.assert_close(
            (block - block).to_torch(), torch.zeros_like(blockdiag.data[layer_id])
        )
        torch.testing.assert_close(
            (2.5 * block).to_torch(), 2.5 * blockdiag.data[layer_id]
        )

    for order in (None, "fro", 2, -2):
        torch.testing.assert_close(blocks.norm(order), blockdiag.norm(order))
    torch.testing.assert_close(
        blocks.mv(vector).to_torch(), blockdiag.mv(vector).to_torch()
    )
    torch.testing.assert_close(
        (blocks @ vector).to_torch(), (blockdiag @ vector).to_torch()
    )
    torch.testing.assert_close(blocks.vTMv(vector), blockdiag.vTMv(vector))
    torch.testing.assert_close(
        blocks.solve(vector, regul=1e-3).to_torch(),
        blockdiag.solve(vector, regul=1e-3).to_torch(),
    )
    torch.testing.assert_close(
        blocks.solve(pfmap, regul=1e-3).to_torch(),
        blockdiag.solve(pfmap, regul=1e-3).to_torch(),
    )
    layer_id = next(iter(lc.layers))
    for blocks_result, blockdiag_result in zip(
        blocks.solve_block(
            vector.to_torch_layer(layer_id),
            layer_id,
            regul=1e-3,
            solve="solve",
        ),
        blockdiag.solve_block(
            vector.to_torch_layer(layer_id),
            layer_id,
            regul=1e-3,
            solve="solve",
        ),
    ):
        for blocks_part, blockdiag_part in zip(blocks_result, blockdiag_result):
            torch.testing.assert_close(blocks_part, blockdiag_part)
    torch.testing.assert_close(
        blocks.inv(1e-3).to_torch(), blockdiag.inv(1e-3).to_torch()
    )
    torch.testing.assert_close(
        (blocks + other).to_torch(), (blockdiag + other_blockdiag).to_torch()
    )
    torch.testing.assert_close(
        (blocks - other).to_torch(), (blockdiag - other_blockdiag).to_torch()
    )
    torch.testing.assert_close((2.5 * blocks).to_torch(), (2.5 * blockdiag).to_torch())
    torch.testing.assert_close(
        blocks.mm(other).to_torch(), blockdiag.mm(other_blockdiag).to_torch()
    )
    torch.testing.assert_close(
        blocks.mmap(pfmap).to_torch(), blockdiag.mmap(pfmap).to_torch()
    )
    torch.testing.assert_close(
        (blocks @ pfmap.adjoint()).adjoint().to_torch(),
        (blockdiag @ pfmap.adjoint()).adjoint().to_torch(),
    )
    torch.testing.assert_close(
        blocks.mapTMmap(pfmap), blockdiag.mapTMmap(pfmap)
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
