from functools import partial

import pytest
import torch
import torch.nn as nn
from tasks import (
    get_conv1d_task,
    get_conv_task,
    get_embedding_task,
    get_fullyconnect_task,
    get_linear_3d_task,
    get_mnist1d_interpol,
    to_device_model,
)
from torch.utils.data import DataLoader
from utils import angle

from nngeometry.backend import TorchHooksJacobianBackend
from nngeometry.layercollection import LayerCollection
from nngeometry.maths import kronecker
from nngeometry.object import PBlockKFAC, PMatBlockDiag, PMatBlocks, PMatKFAC
from nngeometry.object.vector import PVector, random_pvector

if torch.cuda.is_available():
    device = "cuda"

    def to_device(tensor):
        return tensor.to(device)

else:
    device = "cpu"

    # on cpu we need to use double as otherwise ill-conditioning in sums
    # causes numerical instability
    def to_device(tensor):
        return tensor.double()


class Net(nn.Module):
    def __init__(
        self, in_size=10, out_size=10, n_hidden=2, hidden_size=25, nonlinearity=nn.ReLU
    ):
        super(Net, self).__init__()
        layers = []
        sizes = [in_size] + [hidden_size] * n_hidden + [out_size]
        for s_in, s_out in zip(sizes[:-1], sizes[1:]):
            layers.append(nn.Linear(s_in, s_out))
            layers.append(nonlinearity())
        # remove last nonlinearity
        layers.pop()
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        out = self.net(x)
        return out


def get_fullyconnect_kfac_task(bs=300):
    train_set = get_mnist1d_interpol(subset=1000, img_size=28)
    train_set = to_onexdataset(train_set, device)
    train_loader = DataLoader(dataset=train_set, batch_size=bs, shuffle=False)

    net = Net(in_size=18 * 18)
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


def to_onexdataset(dataset, device):
    # this weird dataset only uses a single input x repeated, it is only
    # designed to test kfac since in this case KFAC and regular Fisher
    # are the same
    loader = torch.utils.data.DataLoader(dataset, len(dataset))
    x, t = next(iter(loader))
    x = x[0, :, 5:-5, 5:-5].contiguous().view(1, -1).repeat(x.size(0), 1)
    return torch.utils.data.TensorDataset(x.to(device), t.to(device))


class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 4, 3, 1)

    def forward(self, x):
        x = self.conv1(x)
        return x.sum(axis=(2, 3))


def get_convnet_kfc_task(bs=5):
    train_set = torch.utils.data.TensorDataset(
        torch.ones(size=(10, 3, 5, 7)), torch.randint(0, 4, size=(10, 4))
    )
    train_loader = DataLoader(dataset=train_set, batch_size=bs, shuffle=False)
    net = ConvNet()
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


class Conv1dNet(nn.Module):
    def __init__(self):
        super(Conv1dNet, self).__init__()
        self.conv1 = nn.Conv1d(3, 4, 3, 1)

    def forward(self, x):
        x = self.conv1(x)
        return x.sum(axis=(2,))


def get_conv1dnet_kfc_task(bs=5):
    train_set = torch.utils.data.TensorDataset(
        torch.ones(size=(10, 3, 5)), torch.randint(0, 4, size=(10, 4))
    )
    train_loader = DataLoader(dataset=train_set, batch_size=bs, shuffle=False)
    net = Conv1dNet()
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


@pytest.fixture(autouse=True)
def make_test_deterministic():
    torch.manual_seed(1234)
    yield


def test_torch_hooks_kfac_vs_pblockdiag():
    """
    Compares blockdiag and kfac representation on datasets/architectures
    where they are the same
    """
    for get_task, mult in zip(
        [get_conv1dnet_kfc_task, get_convnet_kfc_task, get_fullyconnect_kfac_task],
        [3.0, 15.0, 1.0],
    ):
        loader, lc, parameters, model, function = get_task()

        generator = TorchHooksJacobianBackend(
            model=model,
            function=function,
        )
        M_kfac = PMatKFAC(generator=generator, examples=loader, layer_collection=lc)
        M_blockdiag = PMatBlockDiag(
            generator=generator, examples=loader, layer_collection=lc
        )

        G_kfac = M_kfac.to_torch(split_weight_bias=True)
        G_blockdiag = M_blockdiag.to_torch()
        torch.testing.assert_close(G_blockdiag, G_kfac * mult)


def test_one_iter_kpsvd_vs_pblockdiag():
    """
    Compares blockdiag and kfac representation on datasets/architectures
    where they are the same
    """
    for get_task, mult in zip(
        [get_conv1dnet_kfc_task, get_convnet_kfc_task, get_fullyconnect_kfac_task],
        [3.0, 15.0, 1.0],
    ):
        loader, lc, parameters, model, function = get_task()

        generator = TorchHooksJacobianBackend(
            model=model,
            function=function,
        )
        M_one_iter_kpsvd = PMatKFAC(
            generator=generator,
            examples=loader,
            layer_collection=lc,
            strategy="one_iter_kpsvd",
        )
        M_blockdiag = PMatBlockDiag(
            generator=generator, examples=loader, layer_collection=lc
        )

        G_one_iter_kpsvd = M_one_iter_kpsvd.to_torch(split_weight_bias=True)
        G_blockdiag = M_blockdiag.to_torch()
        torch.testing.assert_close(G_blockdiag, G_one_iter_kpsvd)


def test_kfac_vs_one_iter_kpsvd():
    """
    Check that the one_iter KPSVD matrix is closer than KFAC to the BlockDiag one in the
    sense of the Frobenius norm
    """
    for get_task in [
        get_fullyconnect_task,
        get_embedding_task,
        get_conv1d_task,
        get_conv_task,
        get_linear_3d_task,
    ]:
        loader, lc, parameters, model, function = get_task()
        model.train()
        generator = TorchHooksJacobianBackend(model=model, function=function)

        M_kfac = PMatKFAC(
            generator=generator,
            examples=loader,
            layer_collection=lc,
            strategy="kfac",
        )
        M_one_iter_kpsvd = PMatKFAC(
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


def test_kpsvd_update():
    """
    Check that KPSVD updates bring KFAC closer to the BlockDiag one in the
    sense of the Frobenius norm
    """
    for get_task in [
        get_fullyconnect_task,
        get_embedding_task,
        get_conv1d_task,
        get_conv_task,
        get_linear_3d_task,
    ]:
        loader, lc, parameters, model, function = get_task()
        model.train()
        generator = TorchHooksJacobianBackend(model=model, function=function)

        M_blockdiag = PMatBlockDiag(
            generator=generator, examples=loader, layer_collection=lc
        )
        for strategy in ["kfac", "one_iter_kpsvd"]:
            M_prev = PMatKFAC(
                generator=generator,
                examples=loader,
                layer_collection=lc,
                strategy=strategy,
            )
            for _ in range(4):
                norm_prev = torch.norm(M_prev.to_torch() - M_blockdiag.to_torch())
                M_prev.update_kpsvd(loader)
                norm_next = torch.norm(M_prev.to_torch() - M_blockdiag.to_torch())

                assert norm_prev > norm_next or torch.isclose(norm_prev, norm_next)


def test_kfac():
    for get_task in [
        get_embedding_task,
        get_conv1d_task,
        get_fullyconnect_task,
        get_conv_task,
        get_linear_3d_task,
        partial(get_fullyconnect_task, freeze=True),
    ]:
        loader, lc, parameters, model, function = get_task()
        generator = TorchHooksJacobianBackend(model=model, function=function)
        M_kfac = PMatKFAC(generator=generator, examples=loader, layer_collection=lc)
        G_kfac_split = M_kfac.to_torch(split_weight_bias=True)
        G_kfac = M_kfac.to_torch(split_weight_bias=False)

        # Test trace
        trace_direct = torch.trace(G_kfac_split)
        trace_kfac = M_kfac.trace()
        torch.testing.assert_close(trace_direct, trace_kfac)

        # Test norm
        for ord in ["fro", 2, -2]:
            norm_direct = torch.linalg.norm(G_kfac, ord=ord)
            norm_kfac = M_kfac.norm(ord=ord)
            torch.testing.assert_close(norm_kfac, norm_direct)

        with pytest.raises(RuntimeError):
            M_kfac.norm("prout")

        # Test get_diag
        torch.testing.assert_close(
            torch.diag(G_kfac_split), M_kfac.get_diag(split_weight_bias=True)
        )

        # sample random vector
        random_v = random_pvector(lc, device)

        # Test mv
        mv_direct = torch.mv(G_kfac_split, random_v.to_torch())
        mv_kfac = M_kfac.mv(random_v)
        torch.testing.assert_close(mv_direct, mv_kfac.to_torch())

        # Test vTMv
        mnorm_kfac = M_kfac.vTMv(random_v)
        mnorm_direct = torch.dot(mv_direct, random_v.to_torch())
        torch.testing.assert_close(mnorm_direct, mnorm_kfac)

        # Test pow
        M_pow = M_kfac**2
        torch.testing.assert_close(
            M_pow.to_torch(),
            torch.mm(M_kfac.to_torch(), M_kfac.to_torch()),
            atol=1e-3,
            rtol=1e-3,
        )

        # Test rmul
        torch.testing.assert_close((1.23 * M_kfac).to_torch(), 1.23 * M_kfac.to_torch())

        # Test inverse
        # We start from a mv vector since it kills its components projected to
        # the small eigenvalues of KFAC
        regul = 1e-7

        mv2 = M_kfac.mv(mv_kfac)
        kfac_inverse = M_kfac.inv(regul)
        mv_back = kfac_inverse.mv(mv2 + regul * mv_kfac)
        torch.testing.assert_close(
            mv_kfac.to_torch(), mv_back.to_torch(), atol=1e-3, rtol=1e-3
        )

        # Test solve
        mv_back = M_kfac.solve(mv2 + regul * mv_kfac, regul=regul)
        torch.testing.assert_close(
            mv_kfac.to_torch(), mv_back.to_torch(), atol=1e-3, rtol=1e-3
        )


def test_kfac_uses_block_representation():
    loader, lc, _, model, function = get_linear_3d_task()
    generator = TorchHooksJacobianBackend(model=model, function=function)
    matrix = PMatKFAC(generator=generator, examples=loader, layer_collection=lc)
    assert isinstance(matrix, PMatBlocks)
    assert all(isinstance(block, PBlockKFAC) for block in matrix.data.values())
    for layer_id, layer in lc.layers.items():
        torch.testing.assert_close(
            matrix.data[layer_id].to_torch(layer),
            matrix.get_block_torch(layer_id, layer),
        )


def test_kfac_mm():
    for get_task in [get_fullyconnect_task, get_conv_task]:
        loader, lc, parameters, model1, function1 = get_task()
        _, _, _, model2, function2 = get_task()

        generator1 = TorchHooksJacobianBackend(model=model1, function=function1)
        generator2 = TorchHooksJacobianBackend(model=model2, function=function2)

        M_kfac1 = PMatKFAC(generator=generator1, examples=loader, layer_collection=lc)
        M_kfac2 = PMatKFAC(generator=generator2, examples=loader, layer_collection=lc)

        prod = M_kfac1.mm(M_kfac2)

        M_kfac1_tensor = M_kfac1.to_torch(split_weight_bias=True)
        M_kfac2_tensor = M_kfac2.to_torch(split_weight_bias=True)

        prod_tensor = prod.to_torch(split_weight_bias=True)

        torch.testing.assert_close(
            torch.mm(M_kfac1_tensor, M_kfac2_tensor), prod_tensor
        )


def test_kfac_block_power_modes():
    block = PBlockKFAC(
        torch.diag(torch.tensor([1.0, 3.0])), torch.diag(torch.tensor([2.0, 4.0]))
    )
    for use_pi in [True, False]:
        if use_pi:
            pi = (
                torch.trace(block.a)
                / torch.trace(block.g)
                * block.g.size(0)
                / block.a.size(0)
            ) ** 0.5
        else:
            pi = 1
        expected_a = torch.linalg.matrix_power(
            block.a + pi * 0.1**0.5 * torch.eye(2), 2
        )
        expected_g = torch.linalg.matrix_power(
            block.g + 0.1**0.5 / pi * torch.eye(2), 2
        )
        actual = block.pow(2, regul=0.1, use_pi=use_pi)
        torch.testing.assert_close(actual.a, expected_a)
        torch.testing.assert_close(actual.g, expected_g)


def test_pspace_kfac_eigendecomposition():
    """
    Check KFAC eigendecomposition by comparing Mv products with v
    where v are the top eigenvectors. The remaining ones can be
    more erratic because of numerical precision
    """
    eps = 1e-3
    loader, lc, parameters, model, function = get_fullyconnect_task()

    generator = TorchHooksJacobianBackend(model=model, function=function)

    M_kfac = PMatKFAC(generator=generator, examples=loader, layer_collection=lc)
    M_kfac.compute_eigendecomposition()
    evals, evecs = M_kfac.get_eigendecomposition()
    # Loop through all vectors in KFE
    l_to_m = lc.get_layerid_module_map(model)
    for l_id, layer in lc.layers.items():
        for i_a in range(-3, 0):
            for i_g in range(-3, 0):
                evec_v = dict()
                for l_id2, layer2 in lc.layers.items():
                    m = l_to_m[l_id2]
                    if l_id2 == l_id:
                        v_a = evecs[l_id][0][:, i_a].unsqueeze(0)
                        v_g = evecs[l_id][1][:, i_g].unsqueeze(1)
                        evec_block = kronecker(v_g, v_a)
                        evec_tuple = (
                            evec_block[:, :-1].contiguous(),
                            evec_block[:, -1].contiguous(),
                        )
                        evec_v[l_id] = evec_tuple
                    else:
                        evec_v[l_id2] = (
                            torch.zeros_like(m.weight),
                            torch.zeros_like(m.bias),
                        )
                evec_v = PVector(lc, dict_repr=evec_v)
                Mv = M_kfac.mv(evec_v)
                angle_v_Mv = angle(Mv, evec_v)
                assert angle_v_Mv < 1 + eps and angle_v_Mv > 1 - eps
                norm_mv = torch.norm(Mv.to_torch())
                torch.testing.assert_close(
                    evals[l_id][0][i_a] * evals[l_id][1][i_g], norm_mv
                )
