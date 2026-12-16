import pytest
import torch
import torch.nn.functional as tF
from tasks import (
    device,
    get_conv_gn_task,
    get_conv_task,
    get_fullyconnect_segm_task,
    get_fullyconnect_task,
    to_device,
)
from utils import get_output_vector, update_model

from nngeometry.metrics import (
    FIM,
    FIM_MonteCarlo,
    GradientSecondMoment,
    sqrt_var_classif_binary_logits,
    sqrt_var_classif_logits,
)
from nngeometry.object.pspace import PMatDense, PMatEKFAC, PMatKFAC, PMatQuasiDiag
from nngeometry.object.vector import random_pvector

nonlinear_tasks = [get_conv_gn_task, get_fullyconnect_task, get_conv_task]


@pytest.fixture(autouse=True)
def make_test_deterministic():
    torch.manual_seed(1234)
    yield


def test_FIM_MC_vs_linearization():
    step = 1e-2

    for get_task in nonlinear_tasks:
        for variant in ["classif_logits", "classif_logsoftmax"]:
            quots = []
            for i in range(10):  # repeat to kill statistical fluctuations
                loader, lc, parameters, model, function = get_task()
                model.train()

                if variant == "classif_logits":
                    f = lambda *d: model(to_device(d[0]))
                elif variant == "classif_logsoftmax":
                    f = lambda *d: torch.log_softmax(model(to_device(d[0])), dim=1)

                F = FIM_MonteCarlo(
                    layer_collection=lc,
                    model=model,
                    loader=loader,
                    variant=variant,
                    representation=PMatDense,
                    trials=10,
                    function=f,
                )

                dw = random_pvector(lc, device=device)
                dw = step / dw.norm() * dw

                output_before = get_output_vector(loader, function)
                update_model(parameters, dw.to_torch())
                output_after = get_output_vector(loader, function)
                update_model(parameters, -dw.to_torch())

                KL = tF.kl_div(
                    tF.log_softmax(output_before, dim=1),
                    tF.log_softmax(output_after, dim=1),
                    log_target=True,
                    reduction="batchmean",
                )

                quot = (KL / F.vTMv(dw) * 2) ** 0.5

                quots.append(quot.item())

            mean_quotient = sum(quots) / len(quots)
            assert mean_quotient > 1 - 5e-2 and mean_quotient < 1 + 5e-2


def test_FIM_vs_linearization_classif_logits():
    step = 1e-3

    for get_task in nonlinear_tasks:
        quots = []
        for i in range(10):  # repeat to kill statistical fluctuations
            loader, lc, parameters, model, function = get_task()
            model.train()
            F = FIM(
                layer_collection=lc,
                model=model,
                loader=loader,
                variant="classif_logits",
                representation=PMatDense,
                function=lambda *d: model(to_device(d[0])),
            )

            dw = random_pvector(lc, device=device)
            dw = step / dw.norm() * dw

            output_before = get_output_vector(loader, function)
            update_model(parameters, dw.to_torch())
            output_after = get_output_vector(loader, function)
            update_model(parameters, -dw.to_torch())

            KL = tF.kl_div(
                tF.log_softmax(output_before, dim=1),
                tF.log_softmax(output_after, dim=1),
                log_target=True,
                reduction="batchmean",
            )

            quot = (KL / F.vTMv(dw) * 2) ** 0.5

            quots.append(quot.item())

        mean_quotient = sum(quots) / len(quots)

        assert mean_quotient > 1 - 1e-3 and mean_quotient < 1 + 1e-3


def test_FIM_vs_linearization_classif_binary_logits():
    step = 1e-3

    for get_task in nonlinear_tasks:
        loader, lc, parameters, model, function = get_task(binary=True)
        model.train()
        F = FIM(
            layer_collection=lc,
            model=model,
            loader=loader,
            variant="classif_binary_logits",
            representation=PMatDense,
            function=lambda *d: model(to_device(d[0])),
        )

        dw = random_pvector(lc, device=device)
        dw = step / dw.norm() * dw

        logits_before = get_output_vector(loader, function)
        update_model(parameters, dw.to_torch())
        logits_after = get_output_vector(loader, function)
        update_model(parameters, -dw.to_torch())

        log_prob_1_before = tF.logsigmoid(logits_before)
        log_prob_0_before = tF.logsigmoid(-logits_before)
        log_prob_1_after = tF.logsigmoid(logits_after)
        log_prob_0_after = tF.logsigmoid(-logits_after)

        KL = tF.kl_div(
            torch.cat((log_prob_1_before, log_prob_0_before), dim=1),
            torch.cat((log_prob_1_after, log_prob_0_after), dim=1),
            log_target=True,
            reduction="batchmean",
        )

        quot = (KL / F.vTMv(dw) * 2) ** 0.5

        tol = 1e-3
        assert quot > 1 - tol and quot < 1 + tol


def test_FIM_vs_linearization_regression():
    step = 1e-2

    for get_task in nonlinear_tasks:
        quots = []
        for i in range(10):  # repeat to kill statistical fluctuations
            loader, lc, parameters, model, function = get_task()
            model.train()
            F = FIM(
                layer_collection=lc,
                model=model,
                loader=loader,
                variant="regression",
                representation=PMatDense,
                function=lambda *d: model(to_device(d[0])),
            )

            dw = random_pvector(lc, device=device)
            dw = step / dw.norm() * dw

            output_before = get_output_vector(loader, function)
            update_model(parameters, dw.to_torch())
            output_after = get_output_vector(loader, function)
            update_model(parameters, -dw.to_torch())

            diff = ((output_before - output_after) ** 2).sum() / output_before.size(0)

            quot = (diff / F.vTMv(dw)) ** 0.5

            quots.append(quot.item())

        mean_quotient = sum(quots) / len(quots)
        assert mean_quotient > 1 - 5e-2 and mean_quotient < 1 + 5e-2


def test_direct_vs_MC_regression():
    for get_task in nonlinear_tasks:

        loader, lc, parameters, model, function = get_task()

        model.train()
        # get one minibatch output
        out = model(to_device(next(iter(loader))[0]))
        sigma_2 = 0.1 * out.var()

        F = FIM(
            layer_collection=lc,
            model=model,
            loader=loader,
            variant="regression",
            representation=PMatDense,
            function=lambda *d: model(to_device(d[0])),
        )

        F_MC = sigma_2**-1 * FIM_MonteCarlo(
            layer_collection=lc,
            model=model,
            loader=loader,
            variant="regression",
            representation=PMatDense,
            trials=22,
            covariance=sigma_2,
            function=lambda *d: model(to_device(d[0])),
        )

        assert ((F - F_MC).norm() / F.norm()) < 0.5


def test_FIM_MC_vs_linearization_segmentation():
    step = 1e-2
    variant = "segmentation_logits"
    for get_task in [get_fullyconnect_segm_task]:
        quots = []
        for i in range(10):  # repeat to kill statistical fluctuations
            loader, lc, parameters, model, function = get_task()
            model.train()

            f = lambda *d: model(to_device(d[0]))

            F = FIM_MonteCarlo(
                layer_collection=lc,
                model=model,
                loader=loader,
                variant=variant,
                representation=PMatDense,
                trials=10,
                function=f,
            )

            dw = random_pvector(lc, device=device)
            dw = step / dw.norm() * dw

            output_before = get_output_vector(loader, function)
            update_model(parameters, dw.to_torch())
            output_after = get_output_vector(loader, function)
            update_model(parameters, -dw.to_torch())

            KL = tF.kl_div(
                tF.log_softmax(output_before, dim=1),
                tF.log_softmax(output_after, dim=1),
                log_target=True,
                reduction="batchmean",
            )

            quot = (KL / F.vTMv(dw) * 2) ** 0.5

            quots.append(quot.item())

        mean_quotient = sum(quots) / len(quots)
        assert mean_quotient > 1 - 5e-2 and mean_quotient < 1 + 5e-2


def test_FIM_vs_GradientSecondMoment_with_sqrt_var():

    for get_task in nonlinear_tasks:
        for binary in [True, False]:
            loader, lc, parameters, model, function = get_task(binary=binary)
            model.train()
            F = FIM(
                layer_collection=lc,
                model=model,
                loader=loader,
                variant="classif_binary_logits" if binary else "classif_logits",
                representation=PMatDense,
                device=device,
            )

            if binary:
                ll_fn = lambda outputs, targets: sqrt_var_classif_binary_logits(
                    model(outputs)
                )
            else:
                ll_fn = lambda outputs, targets: sqrt_var_classif_logits(model(outputs))

            Ft = GradientSecondMoment(
                layer_collection=lc,
                model=model,
                loader=loader,
                function=ll_fn,
                representation=PMatDense,
                device=device,
            )

            torch.testing.assert_close(F.to_torch(), Ft.to_torch())

    # Test function and LayerCollection are None
    GradientSecondMoment(
        model=model,
        loader=loader,
        representation=PMatDense,
        device=device,
    )


def test_metric_scale_none_is_sum():
    loader, lc, _, model, function = get_fullyconnect_task()
    n_examples = len(loader.dataset)
    metrics = [
        (FIM, {"variant": "classif_logits"}),
        (FIM_MonteCarlo, {"variant": "classif_logits", "trials": 3}),
        (GradientSecondMoment, {}),
    ]

    for metric, kwargs in metrics:
        torch.manual_seed(1234)
        mean = metric(
            model=model,
            loader=loader,
            representation=PMatDense,
            layer_collection=lc,
            function=function,
            **kwargs,
        )
        torch.manual_seed(1234)
        total = metric(
            model=model,
            loader=loader,
            representation=PMatDense,
            layer_collection=lc,
            function=function,
            scale="none",
            **kwargs,
        )

        torch.testing.assert_close(total.to_torch(), mean.to_torch() * n_examples)


def test_FIM_invalid_scale_raises_value_error():
    loader, lc, _, model, function = get_fullyconnect_task()

    with pytest.raises(ValueError, match="scale must be either 'mean' or 'none'"):
        FIM(
            model=model,
            loader=loader,
            representation=PMatDense,
            layer_collection=lc,
            function=function,
            scale="invalid",
        )


@pytest.mark.parametrize("representation", [PMatKFAC, PMatEKFAC, PMatQuasiDiag])
def test_metric_scale_none_is_sum_other_representations(representation):
    loader, lc, _, model, function = get_fullyconnect_task()
    n_examples = len(loader.dataset)

    mean = FIM(
        model=model,
        loader=loader,
        representation=representation,
        layer_collection=lc,
        function=function,
    )
    total = FIM(
        model=model,
        loader=loader,
        representation=representation,
        layer_collection=lc,
        function=function,
        scale="none",
    )

    torch.testing.assert_close(total.to_torch(), mean.to_torch() * n_examples)
