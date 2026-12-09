import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as tF
from torch.nn.modules.conv import ConvTranspose2d
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from nngeometry.layercollection import LayerCollection
from nngeometry.layers import Affine1d, Cosine1d, WeightNorm1d, WeightNorm2d

if torch.cuda.is_available():
    device = "cuda"

    def to_device(tensor):
        return tensor.to(device)

    def to_device_model(model):
        model.to("cuda")

else:
    device = "cpu"

    # on cpu we need to use double as otherwise ill-conditioning in sums
    # causes numerical instability
    def to_device(tensor):
        return tensor.double()

    def to_device_model(model):
        model.double()


class FCNet(nn.Module):
    def __init__(self, in_size=12 * 12, out_size=10, normalization="none"):
        if normalization not in [
            "none",
            "batch_norm",
            "weight_norm",
            "cosine",
            "affine",
            "lazy",
        ]:
            raise NotImplementedError
        super(FCNet, self).__init__()
        layers = []
        sizes = [in_size, 10, 10, out_size]
        for i, (s_in, s_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            if normalization == "weight_norm":
                layers.append(WeightNorm1d(s_in, s_out))
            elif normalization == "cosine":
                layers.append(Cosine1d(s_in, s_out))
            elif normalization == "lazy":
                layers.append(nn.LazyLinear(s_out))
            else:
                layers.append(nn.Linear(s_in, s_out, bias=(normalization == "none")))
            if normalization == "batch_norm":
                layers.append(nn.BatchNorm1d(s_out))
            elif normalization == "affine":
                layers.append(Affine1d(s_out, bias=(i % 2 == 0)))
            layers.append(nn.ReLU())
        # remove last nonlinearity:
        layers.pop()
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)


class FCNetSegmentation(nn.Module):
    def __init__(self, out_size=10):
        super(FCNetSegmentation, self).__init__()
        layers = []
        self.out_size = out_size
        sizes = [12 * 12, 10, 10, 4 * 4 * out_size]
        for s_in, s_out in zip(sizes[:-1], sizes[1:]):
            layers.append(nn.Linear(s_in, s_out))
            layers.append(nn.ReLU())
        # remove last nonlinearity:
        layers.pop()
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x).view(-1, self.out_size, 4, 4)


class ConvNet(nn.Module):
    def __init__(self, normalization="none", binary=False):
        super(ConvNet, self).__init__()
        self.normalization = normalization
        if normalization == "weight_norm":
            self.wn1 = WeightNorm2d(1, 6, 3, 2)
        else:
            self.conv1 = nn.Conv2d(1, 6, 3, 2, bias=(normalization == "none"))
        if self.normalization == "batch_norm":
            self.bn1 = nn.BatchNorm2d(6)
        elif self.normalization == "group_norm":
            self.gn1 = nn.GroupNorm(2, 6)
        self.conv2 = nn.Conv2d(6, 5, 4, 1, bias=False)
        self.conv3 = nn.Conv2d(5, 7, 3, 1, 1)
        if self.normalization == "weight_norm":
            self.wn2 = WeightNorm1d(7, 4)
        else:
            self.fc1 = nn.Linear(7, 4)
        if self.normalization == "batch_norm":
            self.bn2 = nn.BatchNorm1d(4)
        if binary:
            self.fc2 = nn.Linear(4, 1)
        else:
            self.fc2 = nn.Linear(4, 3)

    def forward(self, x):
        if self.normalization == "batch_norm":
            x = tF.relu(self.bn1(self.conv1(x)))
        elif self.normalization == "group_norm":
            x = tF.relu(self.gn1(self.conv1(x)))
        elif self.normalization == "weight_norm":
            x = tF.relu(self.wn1(x))
        else:
            x = tF.relu(self.conv1(x))
        x = tF.avg_pool2d(x, 2, 2)
        x = tF.relu(self.conv2(x))
        x = tF.avg_pool2d(x, 2, 2)
        x = tF.relu(self.conv3(x), inplace=True)
        x = x.view(-1, 7)
        if self.normalization == "batch_norm":
            x = self.bn2(self.fc1(x))
        elif self.normalization == "weight_norm":
            x = self.wn2(x)
        else:
            x = self.fc1(x)

        x = self.fc2(tF.relu(x))
        return x


class SmallConvNet(nn.Module):
    def __init__(self, normalization="none", binary=False):
        super(SmallConvNet, self).__init__()

        if binary:
            n_output = 1
        else:
            n_output = 3
        self.normalization = normalization
        if normalization == "weight_norm":
            self.l1 = WeightNorm2d(1, 6, 3, 2)
            self.l2 = WeightNorm2d(6, n_output, 2, 3)
        elif normalization == "transpose":
            self.l1 = ConvTranspose2d(1, 6, (3, 2), 2)
            self.l2 = ConvTranspose2d(6, n_output, (2, 3), 3, bias=False)
        else:
            raise NotImplementedError

    def forward(self, x):
        x = x[:, :, 5:-5, 5:-5]
        x = tF.relu(self.l1(x))
        x = tF.relu(self.l2(x))
        return x.sum(dim=(2, 3))


class LinearFCNet(nn.Module):
    def __init__(self):
        super(LinearFCNet, self).__init__()
        self.fc1 = nn.Linear(12 * 12, 3)
        self.fc2 = nn.Linear(12 * 12, 7, bias=False)

    def forward(self, x):
        fc1_out = self.fc1(x.view(x.size(0), -1))
        fc2_out = self.fc2(x.view(x.size(0), -1))
        output = torch.stack([fc1_out.sum(dim=(1)), fc2_out.sum(dim=(1))], dim=1)
        return output


def get_linear_fc_task():
    train_set = get_mnist1d_interpol(n_classes=2, subset=70)
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    net = LinearFCNet()
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


class EmbeddingNet(nn.Module):
    def __init__(self):
        super(EmbeddingNet, self).__init__()
        self.embedding_layer = nn.Embedding(10, 3)

    def forward(self, x):
        output = self.embedding_layer(x)
        return output.sum(axis=1)


class TiedWeightsNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding_layer = nn.Embedding(10, 3)
        self.head_layer = nn.Linear(3, 10, bias=False)
        self.head_layer.weight = self.embedding_layer.weight

    def forward(self, x):
        return self.head_layer(self.embedding_layer(x)).sum(dim=1)


def get_embedding_task(freeze=False):
    train_set = TensorDataset(
        torch.randint(0, 5, size=(12, 4)), torch.randint(0, 3, size=(12,))
    )
    train_loader = DataLoader(dataset=train_set, batch_size=2, shuffle=False)
    net = EmbeddingNet()
    to_device_model(net)
    net.eval()

    if freeze:
        net.embedding_layer.requires_grad_(False)

    def output_fn(input, target):
        return net(input)

    layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


def get_tied_weights_task(single=False):
    train_set = TensorDataset(
        torch.randint(0, 5, size=(12, 4)), torch.randint(0, 3, size=(12,))
    )
    train_loader = DataLoader(dataset=train_set, batch_size=2, shuffle=False)
    net = TiedWeightsNet()
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(input)

    if single:
        layer_collection = LayerCollection()
        layer_collection.add_layer_from_model(net, net.head_layer)
    else:
        layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


class LinearConvNet(nn.Module):
    def __init__(self):
        super(LinearConvNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 5, 3, 1)
        self.conv2 = nn.Conv2d(1, 3, 2, 1, bias=False)

    def forward(self, x):
        conv1_out = self.conv1(x)
        conv2_out = self.conv2(x)
        output = torch.stack(
            [conv1_out.sum(dim=(1, 2, 3)), conv2_out.sum(dim=(1, 2, 3))], dim=1
        )
        return output


def get_linear_conv_task():
    train_set = get_mnist1d_interpol(n_classes=2, subset=70)
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    net = LinearConvNet()
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


class BatchNormFCLinearNet(nn.Module):
    def __init__(self):
        super(BatchNormFCLinearNet, self).__init__()
        self.fc0 = nn.Linear(12 * 12, 100)
        self.bn1 = nn.BatchNorm1d(100)
        self.bn2 = nn.BatchNorm1d(100)

    def forward(self, x):
        x = self.fc0(x.view(x.size(0), -1))
        bn1_out = self.bn1(x)
        bn2_out = self.bn2(-x)
        output = torch.stack([bn1_out.sum(dim=(1)), bn2_out.sum(dim=(1))], dim=1)
        return output


def get_batchnorm_fc_linear_task():
    train_set = get_mnist1d_interpol(subset=70)
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    net = BatchNormFCLinearNet()
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    lc_full = LayerCollection.from_model(net)
    layer_collection = LayerCollection()
    # only keep fc1 and fc2
    layer_collection.add_layer(*lc_full.layers.popitem())
    layer_collection.add_layer(*lc_full.layers.popitem())
    parameters = list(net.bn2.parameters()) + list(net.bn1.parameters())

    return (train_loader, layer_collection, parameters, net, output_fn)


class BatchNormConvLinearNet(nn.Module):
    def __init__(self):
        super(BatchNormConvLinearNet, self).__init__()
        self.conv0 = nn.Conv2d(1, 5, 3, 3)
        self.conv1 = nn.BatchNorm2d(5)
        self.conv2 = nn.BatchNorm2d(5)

    def forward(self, x):
        conv0_out = self.conv0(x)
        conv1_out = self.conv1(conv0_out)
        conv2_out = self.conv2(-conv0_out)
        output = torch.stack(
            [conv1_out.sum(dim=(1, 2, 3)), conv2_out.sum(dim=(1, 2, 3))], dim=1
        )
        return output


def get_batchnorm_conv_linear_task():
    train_set = get_mnist1d_interpol(subset=70)
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    net = BatchNormConvLinearNet()
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    lc_full = LayerCollection.from_model(net)
    layer_collection = LayerCollection()
    # only keep fc1 and fc2
    layer_collection.add_layer(*lc_full.layers.popitem())
    layer_collection.add_layer(*lc_full.layers.popitem())
    parameters = list(net.conv2.parameters()) + list(net.conv1.parameters())

    return (train_loader, layer_collection, parameters, net, output_fn)


class BatchNormConv1dLinearNet(nn.Module):
    def __init__(self):
        super(BatchNormConv1dLinearNet, self).__init__()
        self.conv0 = nn.Conv1d(1, 5, 3, 3)
        self.bn1 = nn.BatchNorm1d(5)
        self.bn2 = nn.BatchNorm1d(5)

    def forward(self, x):
        conv0_out = self.conv0(x.view(x.size(0), 1, -1))
        bn1_out = self.bn1(conv0_out)
        bn2_out = self.bn2(-conv0_out)
        output = torch.stack([bn1_out.sum(dim=(1, 2)), bn2_out.sum(dim=(1, 2))], dim=1)
        return output


def get_batchnorm_conv1d_linear_task():
    train_set = get_mnist1d_interpol(subset=70)
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    net = BatchNormConv1dLinearNet()
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    lc_full = LayerCollection.from_model(net)
    layer_collection = LayerCollection()
    # only keep fc1 and fc2
    layer_collection.add_layer(*lc_full.layers.popitem())
    layer_collection.add_layer(*lc_full.layers.popitem())
    parameters = list(net.bn2.parameters()) + list(net.bn1.parameters())

    return (train_loader, layer_collection, parameters, net, output_fn)


class BatchNormNonLinearNet(nn.Module):
    """
    BN Layer followed by a Linear Layer
    This is used to test jacobians against
    there linerization since this network does not
    suffer from the nonlinearity incurred by stacking
    a Linear Layer then a BN Layer
    """

    def __init__(self):
        super(BatchNormNonLinearNet, self).__init__()
        self.bnconv = nn.BatchNorm2d(2)
        self.bnfc = nn.BatchNorm1d(12 * 12)
        self.fc = nn.Linear(2352, 5)

    def forward(self, x):
        # artificially create a dataset with 2 channels by appending
        # transposed images as channel 2
        bs = x.size(0)
        two_channels = torch.cat([x, x.permute(0, 1, 3, 2)], dim=1)
        bnconv_out = self.bnconv(two_channels)
        bnfc_out = self.bnfc(x.view(bs, -1))
        stacked = torch.cat([bnconv_out.view(bs, -1), bnfc_out], dim=1)
        output = self.fc(stacked)
        return output


def get_batchnorm_nonlinear_task():
    train_set = get_mnist1d_interpol(subset=70)
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    net = BatchNormNonLinearNet()
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


def get_mnist1d_interpol(n_classes=None, subset=55, img_size=12):
    from mnist1d.data import get_dataset_args, make_dataset

    args = get_dataset_args()
    args.num_samples = subset * 2
    args.train_split = 1
    args.padding = [2, 3]
    args.max_translation = 3
    args.final_seq_length = img_size
    data = make_dataset(args)

    # interpolate between each digit and the next one to get 2d images
    data["x"] = data["x"].reshape(subset, 2, -1)
    lspace = np.linspace(0, 1, img_size)
    x_interpolated = (
        lspace[None, None, :] * data["x"][:, 0, :, None]
        + (1 - lspace[None, None, :]) * data["x"][:, 1, :, None]
    )[:, None, :, :]
    y_interpolated_random = data["y"].reshape(subset, 2)[
        np.arange(subset), np.random.randint(2, size=subset)
    ]

    X, y = (
        torch.from_numpy(x_interpolated),
        torch.tensor(y_interpolated_random),
    )

    if n_classes is not None:
        y = y % n_classes
    return TensorDataset(to_device(X), y.to(device))


def get_fullyconnect_task(normalization="none", binary=False, freeze=False):
    train_set = get_mnist1d_interpol(subset=70, n_classes=3)
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    if binary:
        net = FCNet(out_size=1, normalization=normalization)
    else:
        net = FCNet(out_size=3, normalization=normalization)
    to_device_model(net)
    net.eval()

    if freeze:
        net.net[0].requires_grad_(False)

    def output_fn(input, target):
        return net(to_device(input))

    layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


def get_lazy_fullyconnect_task():
    train_set = get_mnist1d_interpol(subset=70, n_classes=3)
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    net = FCNet(out_size=3, normalization="lazy")
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    return (train_loader, None, net.parameters(), net, output_fn)


def get_fullyconnect_bn_task():
    return get_fullyconnect_task(normalization="batch_norm")


def get_fullyconnect_wn_task():
    return get_fullyconnect_task(normalization="weight_norm")


def get_fullyconnect_cosine_task():
    return get_fullyconnect_task(normalization="cosine")


def get_fullyconnect_affine_task():
    return get_fullyconnect_task(normalization="affine")


def get_conv_bn_task():
    return get_conv_task(normalization="batch_norm")


def get_conv_gn_task(binary=False):
    return get_conv_task(normalization="group_norm", binary=binary)


def get_conv_wn_task():
    return get_conv_task(normalization="weight_norm")


def get_conv_cosine_task():
    return get_conv_task(normalization="cosine")


def get_conv_task(normalization="none", small=False, binary=False):
    train_set = get_mnist1d_interpol(
        subset=70, n_classes=2 if binary else 3, img_size=16 if small else 28
    )
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    if small:
        net = SmallConvNet(normalization=normalization, binary=binary)
    else:
        net = ConvNet(normalization=normalization, binary=binary)
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


def get_small_conv_wn_task():
    return get_conv_task(normalization="weight_norm", small=True)


def get_small_conv_transpose_task():
    return get_conv_task(normalization="transpose", small=True)


def get_fullyconnect_onlylast_task():
    train_loader, lc_full, _, net, output_fn = get_fullyconnect_task()
    layer_collection = LayerCollection()
    # only keep last layer parameters
    layer_collection.add_layer(*lc_full.layers.popitem())
    parameters = net.net[-1].parameters()

    return train_loader, layer_collection, parameters, net, output_fn


def get_fullyconnect_segm_task():
    train_set = get_mnist1d_interpol(subset=70)
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    net = FCNetSegmentation(out_size=3)
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


class ConvNetWithSkipConnection(nn.Module):
    def __init__(self):
        super(ConvNetWithSkipConnection, self).__init__()
        self.conv1 = nn.Conv2d(1, 2, 3, 1, 1)
        self.conv2 = nn.Conv2d(2, 2, 3, 1, 1)
        self.conv3 = nn.Conv2d(2, 2, 3, 1, 1)
        self.conv4 = nn.Conv2d(2, 3, 3, 1, 1)

    def forward(self, x):
        x_before_skip = tF.relu(self.conv1(x))
        x_block = tF.relu(self.conv2(x_before_skip))
        x_after_skip = tF.relu(self.conv3(x_block))
        x = tF.relu(self.conv4(x_after_skip + x_before_skip))
        x = x.sum(axis=(2, 3))
        return x


def get_conv_skip_task():
    train_set = get_mnist1d_interpol(subset=70)
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    net = ConvNetWithSkipConnection()
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


class Conv1dNet(nn.Module):
    def __init__(self, normalization="none"):
        super(Conv1dNet, self).__init__()
        if normalization != "none":
            raise NotImplementedError
        self.normalization = normalization
        self.conv1 = nn.Conv1d(1, 6, 3, 3)
        self.conv2 = nn.Conv1d(6, 5, 4, 8, bias=False)
        self.conv3 = nn.Conv1d(5, 2, 4, 4)
        self.fc1 = nn.Linear(16, 4)

    def forward(self, x):
        x = x.reshape(x.size(0), x.size(1), -1)
        x = tF.relu(self.conv1(x))
        x = tF.relu(self.conv2(x))
        x = tF.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        return x


def get_conv1d_task(normalization="none"):
    train_set = get_mnist1d_interpol(subset=70, img_size=28)
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    net = Conv1dNet(normalization=normalization)
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


class LayerNormNet(nn.Module):
    def __init__(self, out_size, bias, rms_norm):
        super(LayerNormNet, self).__init__()

        self.linear1 = nn.Linear(12 * 12, out_size)
        if rms_norm:
            assert bias is False
            self.layer_norm1 = nn.RMSNorm((out_size,))
        else:
            self.layer_norm1 = nn.LayerNorm((out_size,), bias=bias)

        self.net = nn.Sequential(self.linear1, self.layer_norm1)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)


def get_layernorm_task(bias=True, rms_norm=False):
    train_set = get_mnist1d_interpol(subset=70)
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    net = LayerNormNet(out_size=3, bias=bias, rms_norm=rms_norm)
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


class LayerNormConvNet(nn.Module):
    def __init__(self, bias, rms_norm):
        super(LayerNormConvNet, self).__init__()
        self.layer = nn.Conv2d(1, 3, (3, 2), 2)
        if rms_norm:
            assert bias is False
            self.layer_norm = nn.RMSNorm((3, 8, 9))
        else:
            self.layer_norm = nn.LayerNorm((3, 8, 9), bias=bias)

    def forward(self, x):
        x = x[:, :, 5:-5, 5:-5]
        x = self.layer(x)
        x = self.layer_norm(x)
        return x.sum(dim=(2, 3))


def get_layernorm_conv_task(bias=True, rms_norm=False):
    train_set = get_mnist1d_interpol(subset=70, img_size=28)
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    net = LayerNormConvNet(bias=bias, rms_norm=rms_norm)
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    layer_collection = LayerCollection.from_model(net)
    return (train_loader, layer_collection, net.parameters(), net, output_fn)


class Attention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, q, k, v):
        q, k, v = self.q_proj(q), self.k_proj(k), self.v_proj(v)
        attn_weights = tF.softmax(
            q @ k.transpose(1, 2) / (self.hidden_size**0.5), dim=-1
        )
        return self.out_proj(attn_weights @ v), attn_weights


class Simplified_ViT(nn.Module):
    def __init__(
        self,
        image_size=32,
        patch_size=4,
        in_channels=1,
        hidden_size=8,
        outputs=10,
        torch_attention=False,
    ):
        super().__init__()
        self.hidden_size = hidden_size

        self.patch_embed = nn.Conv2d(
            in_channels, hidden_size, kernel_size=patch_size, stride=patch_size
        )
        if torch_attention:
            self.attn = nn.MultiheadAttention(
                embed_dim=hidden_size, num_heads=1, batch_first=True, bias=False
            )
        else:
            self.attn = Attention(hidden_size=hidden_size)
        self.head = nn.Linear(hidden_size, outputs)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        attn_out, _ = self.attn(x, x, x)
        x = x + attn_out
        return self.head(x.mean(dim=1))  # global pooling instead of usual cls token


def get_vit_task(torch_attention=False, ignore_unsupported_layers=True):
    train_set = get_mnist1d_interpol(subset=70, img_size=12)
    train_loader = DataLoader(dataset=train_set, batch_size=30, shuffle=False)
    net = Simplified_ViT(image_size=12, torch_attention=torch_attention, outputs=10)
    to_device_model(net)
    net.eval()

    def output_fn(input, target):
        return net(to_device(input))

    layer_collection = LayerCollection.from_model(
        net, ignore_unsupported_layers=ignore_unsupported_layers
    )

    return (train_loader, layer_collection, net.parameters(), net, output_fn)


class Linear3D(nn.Module):
    def __init__(self):
        super(Linear3D, self).__init__()
        self.layer = nn.Linear(4, 3)

    def forward(self, x):
        x = self.layer(x)
        return x.sum(dim=1)


def get_linear_3d_task():
    train_set = TensorDataset(
        torch.rand(size=(12, 5, 4)), torch.randint(high=3, size=(12,))
    )
    train_loader = DataLoader(dataset=train_set, batch_size=7, shuffle=False)
    model = Linear3D()
    to_device_model(model)

    def output_fn(input, target):
        return model(to_device(input))

    layer_collection = LayerCollection.from_model(model)
    return (train_loader, layer_collection, model.parameters(), model, output_fn)


class LayerNorm3D(nn.Module):
    def __init__(self, bias, rms_norm):
        super(LayerNorm3D, self).__init__()
        if rms_norm:
            assert bias is False
            self.layer = nn.RMSNorm(4)
        else:
            self.layer = nn.LayerNorm(4, bias=bias)

    def forward(self, x):
        x = self.layer(x)
        return x.sum(dim=1)


def get_layernorm_3d_task(bias=True, rms_norm=False):
    train_set = TensorDataset(
        torch.rand(size=(12, 5, 4)), torch.randint(high=3, size=(12,))
    )
    train_loader = DataLoader(dataset=train_set, batch_size=7, shuffle=False)
    model = LayerNorm3D(bias=bias, rms_norm=rms_norm)

    def output_fn(input, target):
        return model(to_device(input))

    layer_collection = LayerCollection.from_model(model)
    return (train_loader, layer_collection, model.parameters(), model, output_fn)
