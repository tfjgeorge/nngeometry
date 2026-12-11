import pytest
import torch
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
from nngeometry.object.map import PFMapDense
from nngeometry.object.pspace import PMatBlockDiag, PMatEKFAC, PMatKFAC
from nngeometry.object.pspace.pblocks import PBlockEKFAC
from nngeometry.object.vector import random_pvector


@pytest.fixture(autouse=True)
def make_test_deterministic():
    torch.manual_seed(1234)
    yield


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


def test_ekfac_uses_block_representation():
    loader, lc, _, model, function = get_linear_3d_task()
    generator = TorchHooksJacobianBackend(model=model, function=function)
    matrix = PMatEKFAC(generator=generator, examples=loader, layer_collection=lc)
    assert isinstance(matrix, PMatBlockDiag)
    assert all(isinstance(block, PBlockEKFAC) for block in matrix.data.values())
    for layer_id, layer in lc.layers.items():
        torch.testing.assert_close(
            matrix.data[layer_id].to_torch(layer),
            matrix.get_block_torch(layer_id, layer),
        )


def test_ekfac_block_power_modes():
    evecs = (torch.eye(2), torch.eye(2))
    diag = torch.tensor([[0.0, 0.5], [1.0, 2.0]])
    block = PBlockEKFAC(evecs, diag)

    default = block.pow(2, regul=0.1)
    torch.testing.assert_close(default.diag, (diag + 0.1) ** 2)

    lstsq = block.pow(-1, regul=0.5, impl="lstsq")
    torch.testing.assert_close(lstsq.diag, torch.where(diag <= 0.5, 0, diag**-1))

    with pytest.raises(NotImplementedError):
        block.pow(2, impl="unsupported")


@pytest.mark.parametrize("solve", ["default", "lstsq"])
def test_ekfac_block_solve_pfmap(solve):
    _, layer_collection, _, _, _ = get_linear_3d_task()
    layer = next(iter(layer_collection.layers.values()))
    evecs = (torch.eye(5, dtype=torch.double), torch.eye(3, dtype=torch.double))
    diag = torch.tensor(
        [
            [0.0, 0.5, 1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [2.0, 3.0, 4.0, 5.0, 6.0],
        ],
        dtype=torch.double,
    )
    block = PBlockEKFAC(evecs, diag)
    values = (torch.randn(2, 4, *layer.weight.size, dtype=torch.double),)
    if layer.has_bias():
        values += (torch.randn(2, 4, *layer.bias.size, dtype=torch.double),)

    result = block.solvePFMap(values, layer, regul=0.1, solve=solve)
    dense = block.to_torch(layer)
    rhs = torch.cat([part.reshape(2, 4, -1) for part in values], dim=-1).reshape(
        -1, dense.size(0)
    )
    if solve == "default":
        expected = torch.linalg.solve(dense + 0.1 * torch.eye(dense.size(0)), rhs.t()).t()
    else:
        expected = torch.linalg.pinv(dense, atol=0.1) @ rhs.t()
        expected = expected.t()
    actual = torch.cat([part.reshape(2, 4, -1) for part in result], dim=-1).reshape(
        -1, dense.size(0)
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.filterwarnings("ignore:It is required")
def test_pspace_ekfac_vs_direct():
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

        M_ekfac = PMatEKFAC(generator=generator, examples=loader, layer_collection=lc)
        assert isinstance(M_ekfac, PMatBlockDiag)
        assert all(isinstance(block, PBlockEKFAC) for block in M_ekfac.data.values())
        v = random_pvector(lc, device=device, dtype=torch.double)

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
            for ord in ["fro", 2, -2]:
                norm_direct = torch.linalg.norm(M_ekfac_torch, ord=ord)
                norm_ekfac = M_ekfac.norm(ord=ord)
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


def test_ekfac_kfac_vs_one_iter_kpsvd():
    """
    Check that EKFAC using KPSVD matrix Kronecker blocks is closer than using KFAC blocks
    to the BlockDiag one in the sense of the Frobenius norm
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

        M_kfac = PMatEKFAC(generator=generator, examples=loader, layer_collection=lc)
        M_one_iter_kpsvd = PMatEKFAC(
            generator=generator,
            examples=loader,
            layer_collection=lc,
            strategy="one_iter_kpsvd",
        )
        M_blockdiag = PMatBlockDiag(
            generator=generator, examples=loader, layer_collection=lc
        )

        assert torch.norm(M_kfac.to_torch() - M_blockdiag.to_torch()) > torch.norm(
            M_one_iter_kpsvd.to_torch() - M_blockdiag.to_torch()
        )
