import pickle as pkl

import pytest

from tasks import get_conv_gn_task, get_conv_task
from utils import check_tensors

from nngeometry.backend import TorchHooksJacobianBackend
from nngeometry.object.pspace import (
    PMatBlockDiag,
    PMatDense,
    PMatDiag,
    PMatLowRank,
    PMatQuasiDiag,
    PMatEKFACBlockDiag,
    PMatEKFAC,
)
from nngeometry.object.vector import PVector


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


@pytest.mark.parametrize(
    "matrix_type",
    [
        PMatDense,
        PMatDiag,
        PMatBlockDiag,
        PMatLowRank,
        PMatQuasiDiag,
        PMatEKFACBlockDiag,
    ],
)
def test_PMat_pickle(matrix_type):
    loader, lc, parameters, model, function = get_conv_task()

    generator = TorchHooksJacobianBackend(
        model=model,
        function=function,
    )

    PMat = matrix_type(generator=generator, examples=loader, layer_collection=lc)

    with open("/tmp/PMat.pkl", "wb") as f:
        pkl.dump(PMat, f)

    with open("/tmp/PMat.pkl", "rb") as f:
        PMat_pkl = pkl.load(f)

    if hasattr(PMat, "update_diag"):
        # do something about dummy generator ?
        with pytest.raises(AttributeError):
            PMat_pkl.update_diag(loader)
            # PMat.update_diag(loader)

    check_tensors(PMat.to_torch(), PMat_pkl.to_torch())


def test_PVector_pickle():
    _, _, _, model, _ = get_conv_task()

    vec = PVector.from_model(model)

    with open("/tmp/PVec.pkl", "wb") as f:
        pkl.dump(vec, f)

    with open("/tmp/PVec.pkl", "rb") as f:
        vec_pkl = pkl.load(f)

    check_tensors(vec.to_torch(), vec_pkl.to_torch())
