import warnings

import pytest
import torch
from tasks import device, get_conv_bn_task
from torch.utils.data import DataLoader

from nngeometry.backend import TorchHooksJacobianBackend
from nngeometry.layercollection import (
    BatchNorm1dLayer,
    BatchNorm2dLayer,
    Conv2dLayer,
    LayerCollection,
    LinearLayer,
)
from nngeometry.metrics import FIM
from nngeometry.object.map import PFMapDense, random_pfmap
from nngeometry.object.pspace import PMatBlockDiag, PMatEKFAC
from nngeometry.object.pspace.pblocks import PBlockDense, PBlockEKFAC
from nngeometry.object.vector import random_pvector


class CountingDataLoader(DataLoader):
    def __iter__(self):
        self.iterations = getattr(self, "iterations", 0) + 1
        return super().__iter__()


def test_pmatmixed_ekfac_uses_single_loader_pass():
    loader, lc, _, model, function = get_conv_bn_task()
    counting_loader = CountingDataLoader(loader.dataset, batch_size=loader.batch_size)
    generator = TorchHooksJacobianBackend(model=model, function=function)

    matrix = PMatEKFAC(
        layer_collection=lc,
        generator=generator,
        examples=counting_loader,
        unsupported_layer_representation=PBlockDense,
    )

    assert counting_loader.iterations == 1
    assert any(isinstance(block, PBlockEKFAC) for block in matrix.data.values())
    assert any(isinstance(block, PBlockDense) for block in matrix.data.values())
    assert set(matrix.evecs) == {
        layer_id
        for layer_id, block in matrix.data.items()
        if isinstance(block, PBlockEKFAC)
    }
    assert set(matrix.diags) == set(matrix.evecs)


def test_pmatmixed_ekfac_operation_hook_checks_diag_update():
    loader, lc, _, model, function = get_conv_bn_task()
    generator = TorchHooksJacobianBackend(model=model, function=function)
    matrix = PMatEKFAC(
        layer_collection=lc,
        generator=generator,
        examples=loader,
        unsupported_layer_representation=PBlockDense,
    )
    assert callable(matrix.update_diag)

    with pytest.warns(UserWarning, match=r"call \.update_diag"):
        matrix.trace()

    matrix.update_diag(loader)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        matrix.trace()


def test_blockdiag_without_ekfac_has_no_update_diag():
    loader, lc, _, model, function = get_conv_bn_task()
    generator = TorchHooksJacobianBackend(model=model, function=function)
    matrix = PMatBlockDiag(layer_collection=lc, generator=generator, examples=loader)

    assert not hasattr(matrix, "update_diag")


def test_pmat_ekfac_requires_fallback_for_unsupported_layers():
    loader, lc, _, model, function = get_conv_bn_task()
    generator = TorchHooksJacobianBackend(model=model, function=function)

    message = r"does not support EKFAC.*unsupported_layer_representation"
    with pytest.raises(ValueError, match=message):
        PMatEKFAC(layer_collection=lc, generator=generator, examples=loader)


def test_pmatmixed_ekfac():
    for get_task in [get_conv_bn_task]:
        for i in range(2):
            loader, lc, parameters, model, function = get_task()

            pmat_mixed = FIM(
                model=model,
                loader=loader,
                representation=PMatEKFAC,
                unsupported_layer_representation=PBlockDense,
            )
            assert isinstance(pmat_mixed, PMatBlockDiag)
            assert any(
                isinstance(block, PBlockEKFAC) for block in pmat_mixed.data.values()
            )
            assert any(
                isinstance(block, PBlockDense) for block in pmat_mixed.data.values()
            )

            dense_torch = pmat_mixed.to_torch()

            torch.testing.assert_close(torch.trace(dense_torch), pmat_mixed.trace())

            # Test norm
            for norm_order in ["fro", 2, -2]:
                norm_direct = torch.linalg.norm(dense_torch, ord=norm_order)
                norm_mixed = pmat_mixed.norm(ord=norm_order)
                torch.testing.assert_close(norm_mixed, norm_direct)

            x = 2
            torch.testing.assert_close((x * pmat_mixed).to_torch(), x * dense_torch)

            v = random_pvector(lc)
            mv_torch = torch.mv(dense_torch, v.to_torch())
            mv_nng = pmat_mixed.mv(v)
            torch.testing.assert_close(mv_torch, mv_nng.to_torch())
            torch.testing.assert_close(
                torch.dot(v.to_torch(), torch.mv(dense_torch, v.to_torch())),
                pmat_mixed.vTMv(v),
            )

            regul = 1e-7
            v_back = pmat_mixed.solve(mv_nng + regul * v, regul=regul)
            torch.testing.assert_close(v.to_torch(), v_back.to_torch())

            # Test inverse
            pmat_mixed_inv = pmat_mixed.inv(regul=regul)
            v_back = pmat_mixed_inv.mv(mv_nng + regul * v)
            torch.testing.assert_close(v.to_torch(), v_back.to_torch())

            # Test solve with jacobian
            c = 1.678
            stacked_mv = torch.stack([c**i * mv_torch for i in range(6)]).reshape(
                2, 3, -1
            )
            stacked_v = torch.stack([c**i * v.to_torch() for i in range(6)]).reshape(
                2, 3, -1
            )
            jaco = PFMapDense(
                generator=pmat_mixed.generator,
                data=stacked_mv + regul * stacked_v,
                layer_collection=lc,
            )
            J_back = pmat_mixed.solve(jaco, regul=regul)
            torch.testing.assert_close(
                stacked_v,
                J_back.to_torch(),
            )

            pfmap = random_pfmap(lc, output_size=(3, 4), device=device)

            mapTMmap_direct = torch.zeros((4,))
            pfmap_torch = pfmap.to_torch()
            for i in range(4):
                for j in range(3):
                    mapTMmap_direct[i] += torch.dot(
                        torch.mv(dense_torch, pfmap_torch[j, i]),
                        pfmap_torch[j, i],
                    )
            mapTMmap_ekfac = pmat_mixed.mapTMmap(pfmap, reduction="sum")
            torch.testing.assert_close(mapTMmap_direct, mapTMmap_ekfac)

            mapTMmap_direct = torch.zeros((3, 4))
            pfmap_torch = pfmap.to_torch()
            for i in range(4):
                for j in range(3):
                    mapTMmap_direct[j, i] += torch.dot(
                        torch.mv(dense_torch, pfmap_torch[j, i]),
                        pfmap_torch[j, i],
                    )
            mapTMmap_ekfac = pmat_mixed.mapTMmap(pfmap, reduction="diag")
            torch.testing.assert_close(mapTMmap_direct, mapTMmap_ekfac)

            # 2nd time the diag is updated
            if i == 0:
                pmat_mixed.update_diag(loader)


def test_pmatmixed_onlyekfac():
    for get_task in [get_conv_bn_task]:
        for i in range(2):
            loader, lc, parameters, model, function = get_task()

            lc_restricted = LayerCollection()
            for layer_id, layer in lc.layers.items():
                if type(layer) in [Conv2dLayer, LinearLayer]:
                    lc_restricted.add_layer_from_model(
                        model, model.get_submodule(layer_id)
                    )

            pmat_mixed = FIM(
                model=model,
                loader=loader,
                representation=PMatEKFAC,
                layer_collection=lc_restricted,
            )
            v = random_pvector(lc_restricted)

            # Test pinverse
            regul = 1e-6
            M_inv = pmat_mixed.pinv(atol=regul)
            torch.testing.assert_close(
                M_inv.mv(v).to_torch(),
                pmat_mixed.solve(v, regul=regul, solve="lstsq").to_torch(),
            )

            # 2nd time the diag is updated
            if i == 0:
                pmat_mixed.update_diag(loader)
