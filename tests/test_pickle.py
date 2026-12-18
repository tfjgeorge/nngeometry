import pickle as pkl

import pytest
import torch
from tasks import get_conv_gn_task, get_conv_task
from utils import check_tensors

from nngeometry.backend import TorchHooksJacobianBackend
from nngeometry.object.pspace import (
    PMatBlockDiag,
    PMatDense,
    PMatDiag,
    PMatEKFAC,
    PMatLowRank,
    PMatQuasiDiag,
)
from nngeometry.object.pspace.pblocks import PBlockDense
from nngeometry.object.vector import PVector, random_pvector


def test_layercollection_pkl():
    _, lc, _, _, _ = get_conv_gn_task()

    with open("/tmp/lc.pkl", "wb") as f:
        pkl.dump(lc, f)

    with open("/tmp/lc.pkl", "rb") as f:
        lc_pkl = pkl.load(f)

    assert lc == lc_pkl


def test_layercollection_eq():
    _, lc, _, _, _ = get_conv_gn_task()
    _, lc_same, _, _, _ = get_conv_gn_task()
    _, lc_different, _, _, _ = get_conv_task()

    assert lc == lc_same
    assert lc != lc_different


def test_PMat_pickle():
    loader, lc, parameters, model, function = get_conv_task()

    generator = TorchHooksJacobianBackend(
        model=model,
        function=function,
    )

    for repr in [
        PMatDense,
        PMatDiag,
        PMatBlockDiag,
        PMatLowRank,
        PMatQuasiDiag,
    ]:
        PMat = repr(generator=generator, examples=loader, layer_collection=lc)

        with open("/tmp/PMat.pkl", "wb") as f:
            pkl.dump(PMat, f)

        with open("/tmp/PMat.pkl", "rb") as f:
            PMat_pkl = pkl.load(f)

        if repr is PMatBlockDiag:
            assert not hasattr(PMat_pkl, "update_diag")
            assert not hasattr(PMat_pkl, "_kfac_coefficients")

        check_tensors(PMat.to_torch(), PMat_pkl.to_torch())


def test_PMat_pickle_EKFAC():
    loader, lc, parameters, model, function = get_conv_gn_task()

    generator = TorchHooksJacobianBackend(
        model=model,
        function=function,
    )

    v = random_pvector(lc)

    PMat = PMatEKFAC(
        generator=generator,
        examples=loader,
        layer_collection=lc,
        unsupported_layer_representation=PBlockDense,
    )
    PMat2 = PMatEKFAC(
        generator=generator,
        examples=loader,
        layer_collection=lc,
        unsupported_layer_representation=PBlockDense,
    )
    PMat2.update_diag(loader)

    with open("/tmp/PMat.pkl", "wb") as f:
        pkl.dump(PMat, f)
    with open("/tmp/PMat2.pkl", "wb") as f:
        pkl.dump(PMat2, f)

    with open("/tmp/PMat.pkl", "rb") as f:
        PMat_pkl = pkl.load(f)
    with open("/tmp/PMat2.pkl", "rb") as f:
        PMat2_pkl = pkl.load(f)

    assert callable(PMat_pkl.update_diag)
    assert callable(PMat2_pkl.update_diag)

    with pytest.raises(AttributeError):
        PMat_pkl.update_diag(loader)

    torch.testing.assert_close(PMat.to_torch(), PMat_pkl.to_torch())
    torch.testing.assert_close(PMat2.to_torch(), PMat2_pkl.to_torch())

    torch.testing.assert_close(PMat.mv(v).to_torch(), PMat_pkl.mv(v).to_torch())
    torch.testing.assert_close(PMat2.mv(v).to_torch(), PMat2_pkl.mv(v).to_torch())


def test_PVector_pickle():
    _, _, _, model, _ = get_conv_gn_task()

    vec = PVector.from_model(model)

    with open("/tmp/PVec.pkl", "wb") as f:
        pkl.dump(vec, f)

    with open("/tmp/PVec.pkl", "rb") as f:
        vec_pkl = pkl.load(f)

    check_tensors(vec.to_torch(), vec_pkl.to_torch())
