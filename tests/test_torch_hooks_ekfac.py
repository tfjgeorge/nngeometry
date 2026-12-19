import pytest
import torch
import torch.nn as nn
from tasks import (
    device,
    get_conv1d_task,
    get_conv_task,
    get_embedding_task,
    get_fullyconnect_task,
    get_linear_3d_task,
)
from utils import check_ratio

from nngeometry.backend import TorchHooksJacobianBackend
from nngeometry.backend.torch_hooks.grads import EmbeddingJacobianFactory
from nngeometry.layercollection import EmbeddingLayer
from nngeometry.object.map import (
    PFMapBlockDense,
    PFMapBlocks,
    PFMapDense,
)
from nngeometry.object.pspace import PMatBlockDiag, PMatEKFAC, PMatKFAC
from nngeometry.object.pspace.pblocks import PBlockEKFAC
from nngeometry.object.vector import random_pvector


@pytest.fixture(autouse=True)
def make_test_deterministic():
    torch.manual_seed(1234)
    yield


def _eigh_eigendecomposition(matrix):
    return torch.linalg.eigh(matrix)


def _svd_eigendecomposition(matrix):
    left, singular_values, _ = torch.linalg.svd(matrix)
    return singular_values, left


def _svd_lowrank_eigendecomposition(matrix):
    left, singular_values, _ = torch.svd_lowrank(matrix, q=min(2, min(matrix.shape)))
    return singular_values, left


def test_ekfac_embedding_kfe_diagonal_transposed():
    mod = nn.Embedding(num_embeddings=3, embedding_dim=2)
    layer = EmbeddingLayer(num_embeddings=3, embedding_dim=2)
    x = torch.tensor([0, 2, 1])
    gy = torch.tensor([[1.0, 2.0], [-1.0, 0.5], [0.25, -2.0]])
    evecs_a = torch.linalg.qr(torch.randn(3, 3)).Q
    evecs_g = torch.linalg.qr(torch.randn(2, 2)).Q
    actual = torch.zeros(layer.numel())

    EmbeddingJacobianFactory.kfe_diag(actual, mod, layer, x, gy, evecs_a, evecs_g)

    x_onehot = torch.nn.functional.one_hot(x, num_classes=layer.num_embeddings).float()
    per_example_grads = x_onehot.unsqueeze(2) * gy.unsqueeze(1)
    projected_grads = torch.matmul(
        torch.matmul(evecs_a.t(), per_example_grads), evecs_g
    )
    expected = (projected_grads**2).sum(dim=0).reshape(-1)

    torch.testing.assert_close(actual, expected)


def test_embedding_diag_repeated_indices():
    mod = nn.Embedding(num_embeddings=4, embedding_dim=3)
    layer = EmbeddingLayer(num_embeddings=4, embedding_dim=3)
    x = torch.tensor([[1, 1, 2], [1, 3, 3]])
    gy = torch.randn(2, 3, 3)
    actual = torch.zeros(layer.numel(), dtype=gy.dtype)

    EmbeddingJacobianFactory.diag(actual, mod, layer, x, gy)
    x_onehot = torch.nn.functional.one_hot(x, num_classes=layer.num_embeddings).to(
        gy.dtype
    )
    per_example_grads = torch.bmm(x_onehot.transpose(1, 2), gy)
    expected = per_example_grads.square().sum(dim=0).reshape(-1)

    torch.testing.assert_close(actual, expected)


def test_pspace_ekfac_vs_kfac():
    """
    Check that EKFAC matrix is closer to block diag one in the
    sense of the Frobenius norm
    """
    for get_task in [
        get_conv_task,
        get_linear_3d_task,
        get_embedding_task,
        get_conv1d_task,
        get_fullyconnect_task,
    ]:
        loader, lc, parameters, model, function = get_task()
        model.train()
        generator = TorchHooksJacobianBackend(model=model, function=function)

        M_kfac = PMatKFAC(generator=generator, examples=loader, layer_collection=lc)
        M_ekfac = PMatEKFAC(generator=generator, examples=loader, layer_collection=lc)
        M_blockdiag = PMatBlockDiag(
            generator=generator, examples=loader, layer_collection=lc
        )

        # here KFAC and EKFAC should be the same
        for split in [True, False]:
            torch.testing.assert_close(
                M_kfac.to_torch(split_weight_bias=split),
                M_ekfac.to_torch(split_weight_bias=split),
            )

        # now we compute the exact diagonal:
        M_ekfac.update_diag(loader)

        assert torch.norm(M_kfac.to_torch() - M_blockdiag.to_torch()) > torch.norm(
            M_ekfac.to_torch() - M_blockdiag.to_torch()
        )


@pytest.mark.filterwarnings("ignore:It is required")
@pytest.mark.parametrize(
    ("eigendecomposition_name", "eigendecomposition"),
    [
        ("eigh", _eigh_eigendecomposition),
        ("svd", _svd_eigendecomposition),
        ("svd_lowrank", _svd_lowrank_eigendecomposition),
    ],
)
def test_pspace_ekfac_vs_direct(eigendecomposition_name, eigendecomposition):
    """
    Check EKFAC basic operations against direct computation using
    to_torch
    """
    for get_task in [
        get_embedding_task,
        get_conv1d_task,
        get_fullyconnect_task,
        get_conv_task,
    ]:
        loader, lc, parameters, model, function = get_task()
        model.train()

        generator = TorchHooksJacobianBackend(model=model, function=function)

        M_ekfac = PMatEKFAC(
            generator=generator,
            examples=loader,
            layer_collection=lc,
            eigendecomposition=eigendecomposition,
        )
        assert isinstance(M_ekfac, PMatBlockDiag)
        assert all(isinstance(block, PBlockEKFAC) for block in M_ekfac.data.values())
        v = random_pvector(lc, device=device, dtype=torch.double)
        for layer_id, block in M_ekfac.data.items():
            vector_block = v.to_pvectorblock_layer(layer_id)
            projected = block.project_to_kfe(vector_block)
            assert isinstance(projected, torch.Tensor)
            round_trip = block.project_from_kfe(projected)
            if eigendecomposition_name == "svd_lowrank":
                torch.testing.assert_close(block.project_to_kfe(round_trip), projected)
                assert block.diag.numel() == (
                    block.evecs[0].size(1) * block.evecs[1].size(1)
                )
            else:
                torch.testing.assert_close(
                    round_trip.to_torch(), vector_block.to_torch()
                )
            layer = block.layer
            row_size = layer.weight.numel() // layer.weight.size[0]
            homogeneous_shape = (
                2,
                3,
                layer.weight.size[0],
                row_size + int(layer.has_bias()),
            )
            map_block = PFMapBlockDense.from_tensor_homogeneous(
                torch.randn(*homogeneous_shape, dtype=torch.double, device=device),
                layer=layer,
            )
            projected_map = block.project_to_kfe_pfmapblockdense(map_block)
            round_trip_map = block.project_from_kfe_pfmapblockdense(projected_map)
            if eigendecomposition_name != "svd_lowrank":
                torch.testing.assert_close(
                    round_trip_map.to_torch(), map_block.to_torch()
                )
            else:
                torch.testing.assert_close(
                    block.project_to_kfe_pfmapblockdense(round_trip_map), projected_map
                )

        # the second time we will have called update_diag
        for i in range(2):
            M_ekfac_torch = M_ekfac.to_torch()

            vTMv_direct = torch.dot(
                torch.mv(M_ekfac_torch, v.to_torch()),
                v.to_torch(),
            )
            vTMv_ekfac = M_ekfac.vTMv(v)
            check_ratio(vTMv_direct, vTMv_ekfac)

            trace_ekfac = M_ekfac.trace()
            trace_direct = torch.trace(M_ekfac_torch)
            check_ratio(trace_direct, trace_ekfac)

            # Test norm
            norm_orders = ["fro", 2]
            if eigendecomposition_name != "svd_lowrank":
                norm_orders.append(-2)
            for norm_order in norm_orders:
                norm_direct = torch.linalg.norm(M_ekfac_torch, ord=norm_order)
                norm_ekfac = M_ekfac.norm(ord=norm_order)
                torch.testing.assert_close(norm_ekfac, norm_direct)

            with pytest.raises(RuntimeError):
                M_ekfac.norm("prout")

            mv_direct = torch.mv(M_ekfac_torch, v.to_torch())
            mv_ekfac = M_ekfac.mv(v)
            torch.testing.assert_close(mv_direct, mv_ekfac.to_torch())

            # Test pow
            torch.testing.assert_close(
                (M_ekfac**2).to_torch(),
                torch.mm(M_ekfac_torch, M_ekfac_torch),
            )
            torch.testing.assert_close(
                torch.mm(
                    (M_ekfac ** (1 / 3)).to_torch(),
                    (M_ekfac ** (2 / 3)).to_torch(),
                ),
                M_ekfac_torch,
            )

            # Test inverse
            regul = 1e-6
            if eigendecomposition_name != "svd_lowrank":
                M_inv = M_ekfac.inv(regul=regul)
                v_back = M_inv.mv(mv_ekfac + regul * v)
                torch.testing.assert_close(v.to_torch(), v_back.to_torch())

            # Test pinv
            M_inv = M_ekfac.pinv(atol=regul)
            torch.testing.assert_close(
                M_inv.mv(v).to_torch(),
                M_ekfac.solve(v, regul=regul, solve="lstsq").to_torch(),
            )

            # Test solve with vector
            if eigendecomposition_name != "svd_lowrank":
                v_back = M_ekfac.solve(mv_ekfac + regul * v, regul=regul)
                torch.testing.assert_close(v.to_torch(), v_back.to_torch())

            # Test solve with jacobian
            # TODO imp
            c = 1.678
            stacked_mv = torch.stack([c**i * mv_direct for i in range(6)]).reshape(
                2, 3, -1
            )
            stacked_v = torch.stack([c**i * v.to_torch() for i in range(6)]).reshape(
                2, 3, -1
            )
            jaco = PFMapDense(
                generator=generator,
                data=stacked_mv + regul * stacked_v,
                layer_collection=lc,
            )
            jaco_dense = jaco.to_torch().reshape(-1, M_ekfac.size(0))
            mapTMmap_direct = (
                ((jaco_dense @ M_ekfac_torch) * jaco_dense).sum(dim=-1).reshape(2, 3)
            )
            torch.testing.assert_close(
                M_ekfac.mapTMmap(jaco, reduction="diag"), mapTMmap_direct
            )
            torch.testing.assert_close(
                M_ekfac.mapTMmap(jaco, reduction="sum"), mapTMmap_direct.sum(dim=0)
            )

            if eigendecomposition_name != "svd_lowrank":
                J_back = M_ekfac.solve(jaco, regul=regul)
                torch.testing.assert_close(
                    stacked_v,
                    J_back.to_torch(),
                )

            # Test solve lstsq with jacobian, against torch.linalg.lstsq
            # on the dense matrix
            max_eval = M_ekfac.norm(ord=2)

            torch.testing.assert_close(
                torch.linalg.lstsq(
                    M_ekfac_torch,
                    jaco.to_torch().view(-1, M_ekfac.size(0)).t(),
                    rcond=regul,
                    driver="gelsd",
                )[0],
                M_ekfac.solve(jaco, regul=regul * max_eval, solve="lstsq")
                .to_torch()
                .view(-1, M_ekfac.size(0))
                .t(),
            )

            # Test solve lstsq with vector
            v_back = M_ekfac.solve(mv_ekfac + regul * v, regul=regul)
            torch.testing.assert_close(
                torch.linalg.lstsq(
                    M_ekfac_torch,
                    mv_direct,
                    rcond=regul,
                    driver="gelsd",
                )[0],
                M_ekfac.solve(
                    mv_ekfac, regul=regul * max_eval, solve="lstsq"
                ).to_torch(),
            )

            # Test rmul
            M_mul = 1.23 * M_ekfac
            torch.testing.assert_close(1.23 * M_ekfac_torch, M_mul.to_torch())

            M_ekfac.update_diag(loader)


@pytest.mark.parametrize(
    "get_task", [get_fullyconnect_task, get_embedding_task, get_conv_task]
)
def test_ekfac_mmap_factored_map(get_task):
    loader, lc, _, model, function = get_task()
    generator = TorchHooksJacobianBackend(model=model, function=function)
    matrix = PMatEKFAC(generator=generator, examples=loader, layer_collection=lc)
    matrix.update_diag(loader)
    factored = PFMapBlocks(generator=generator, examples=loader, layer_collection=lc)

    result = matrix.mmap(factored)
    assert isinstance(result, PFMapBlocks)
    assert all(isinstance(block, PFMapBlockDense) for block in result.data.values())
    expected = torch.matmul(factored.to_torch(), matrix.to_torch().t())
    torch.testing.assert_close(result.to_torch(), expected)

    regul = 1e-6
    dense_matrix = matrix.to_torch()
    max_eval = torch.linalg.norm(dense_matrix, ord=2)
    solved = matrix.solve(factored, regul=regul * max_eval, solve="lstsq")
    dense_rhs = factored.to_torch().reshape(-1, matrix.size(0)).t()
    expected_solve = (
        torch.linalg.lstsq(dense_matrix, dense_rhs, rcond=regul, driver="gelsd")[0]
        .t()
        .reshape_as(factored.to_torch())
    )
    torch.testing.assert_close(solved.to_torch(), expected_solve)

    for layer_id, block in matrix.data.items():
        factored_block = factored.to_layer_block(layer_id)
        projected = block.project_to_kfe_pfmapblockfactored(factored_block)
        assert isinstance(projected, tuple)
        assert len(projected) == 2
        projected_activations, projected_gradients = projected
        projected_dense = torch.einsum(
            "onsg,nsa->onga", projected_gradients, projected_activations
        )
        if block.layer.transposed:
            projected_dense = projected_dense.transpose(-1, -2)
        projected_dense = block.project_from_kfe_pfmapblockdense(projected_dense)
        torch.testing.assert_close(
            projected_dense.to_torch(), factored_block.to_torch()
        )

        dense_block = PFMapBlockDense(factored_block.to_torch(), layer=block.layer)
        solved_factored = block.solvePFMap(factored_block, regul=1e-6)
        solved_dense = block.solvePFMap(dense_block, regul=1e-6)
        torch.testing.assert_close(solved_factored.to_torch(), solved_dense.to_torch())

        quadratic = block.mapTMmap(factored_block, reduction="diag")
        dense_values = factored_block.to_torch()
        direct = torch.einsum(
            "...p,pq,...q->...", dense_values, block.to_torch(), dense_values
        )
        torch.testing.assert_close(quadratic, direct)

    dense = PFMapDense(
        layer_collection=lc,
        generator=generator,
        data=factored.to_torch(),
    )
    dense_result = matrix.mmap(dense)
    assert isinstance(dense_result, PFMapBlocks)
    assert all(
        isinstance(block, PFMapBlockDense) for block in dense_result.data.values()
    )
    torch.testing.assert_close(
        dense_result.to_torch(), torch.matmul(dense.to_torch(), matrix.to_torch().t())
    )

    layer_id = next(iter(lc.layers))
    dense_block_result = matrix.data[layer_id].mmap(dense.to_layer_block(layer_id))
    dense_block_expected = torch.matmul(
        dense.to_layer_block(layer_id).to_torch(),
        matrix.data[layer_id].to_torch().t(),
    )
    torch.testing.assert_close(dense_block_result.to_torch(), dense_block_expected)

    block_result = matrix.data[layer_id].mmap(factored.to_layer_block(layer_id))
    block_expected = torch.matmul(
        factored.to_layer_block(layer_id).to_torch(),
        matrix.data[layer_id].to_torch().t(),
    )
    torch.testing.assert_close(block_result.to_torch(), block_expected)


def test_ekfac_kfac_vs_one_iter_kpsvd():
    """
    Check that KPSVD-based EKFAC is closer to the BlockDiag matrix than KFAC is.
    """
    for get_task in [
        get_fullyconnect_task,
        get_embedding_task,
        get_conv1d_task,
        get_conv_task,
    ]:
        loader, lc, parameters, model, function = get_task()
        model.train()
        generator = TorchHooksJacobianBackend(model=model, function=function)

        M_ekfac = PMatEKFAC(generator=generator, examples=loader, layer_collection=lc)
        M_one_iter_kpsvd = PMatEKFAC(
            generator=generator,
            examples=loader,
            layer_collection=lc,
            strategy="one_iter_kpsvd",
        )
        M_blockdiag = PMatBlockDiag(
            generator=generator, examples=loader, layer_collection=lc
        )

        with pytest.warns(UserWarning, match=r"call \.update_diag"):
            assert torch.norm(M_ekfac.to_torch() - M_blockdiag.to_torch()) > torch.norm(
                M_one_iter_kpsvd.to_torch() - M_blockdiag.to_torch()
            )

        M_ekfac.update_diag(loader)
        M_one_iter_kpsvd.update_diag(loader)

        assert torch.norm(M_ekfac.to_torch() - M_blockdiag.to_torch()) > torch.norm(
            M_one_iter_kpsvd.to_torch() - M_blockdiag.to_torch()
        )
