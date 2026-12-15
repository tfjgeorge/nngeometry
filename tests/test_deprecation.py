import pytest

from nngeometry.backend.torch_hooks.torch_hooks import TorchHooksJacobianBackend
from nngeometry.object.fspace import FMatDense
from nngeometry.object.pspace import (
    PMatEKFAC,
    PMatEKFACBlockDiag,
    PMatEye,
)
from tests.tasks import get_conv_task


def test_frobenius_norm_deprecation():
    loader, lc, parameters, model, function = get_conv_task()

    pmat_eye = PMatEye(layer_collection=lc)
    generator = TorchHooksJacobianBackend(model)

    gram = FMatDense(lc, generator, examples=loader)

    with pytest.warns(DeprecationWarning):
        pmat_eye.frobenius_norm()

    with pytest.warns(DeprecationWarning):
        gram.frobenius_norm()


def test_pmat_ekfac_block_diag_deprecation():
    loader, lc, parameters, model, function = get_conv_task()
    generator = TorchHooksJacobianBackend(model)

    with pytest.warns(DeprecationWarning, match="use PMatEKFAC instead"):
        pmat = PMatEKFACBlockDiag(
            layer_collection=lc, generator=generator, examples=loader
        )

    assert isinstance(pmat, PMatEKFAC)
