# %%
import argparse
import json
import pprint
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from nngeometry.backend import torch_hooks
from nngeometry.layercollection import LayerCollection
from nngeometry.metrics import FIM_MonteCarlo
from nngeometry.object import PMatDiag, PMatEKFAC, PMatImplicit, PMatKFAC, PMatQuasiDiag
from nngeometry.object.map import random_pfmap
from nngeometry.object.vector import random_pvector

# # ResNet50 on CIFAR10

device = "cpu"
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
seed = args.seed

# %%
transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ]
)

trainset = datasets.CIFAR10(
    root="~/data", train=True, download=True, transform=transform
)
traindata = next(
    iter(
        DataLoader(
            trainset,
            batch_size=100,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
    )
)

# if device == "cpu":
#     traindata = (traindata[0].float(), traindata[1])

trainloader = DataLoader(TensorDataset(*traindata), shuffle=False)

# %%
from resnet import ResNet50

torch.manual_seed(seed)
resnet = ResNet50()

if device == "cuda":
    resnet = resnet.cuda()

layer_collection = LayerCollection.from_model(resnet)
v = random_pvector(
    layer_collection, device=device, dtype=next(resnet.parameters()).dtype
)
pfmap = random_pfmap(
    layer_collection,
    output_size=(10, 3),
    device=device,
    dtype=next(resnet.parameters()).dtype,
)

print(f"{layer_collection.numel()} parameters")

# %%
# compute timings and display FIMs


def perform_timing():
    timings = {}

    for repr in [PMatImplicit, PMatDiag, PMatEKFAC, PMatKFAC, PMatQuasiDiag]:

        print("Timing representation:")
        pprint.pprint(repr)

        timings[repr.__name__] = {}

        time_start = time.time()
        F = FIM_MonteCarlo(
            model=resnet, loader=trainloader, representation=repr, device=device
        )
        time_end = time.time()
        timings[repr.__name__]["init"] = time_end - time_start

        if repr == PMatEKFAC:
            time_start = time.time()
            F.update_diag(examples=trainloader)
            time_end = time.time()
            timings[repr.__name__]["update_diag"] = time_end - time_start

        time_start = time.time()
        F.mv(v)
        time_end = time.time()
        timings[repr.__name__]["Mv"] = time_end - time_start

        time_start = time.time()
        F.mapTMmap(pfmap)
        time_end = time.time()
        timings[repr.__name__]["mapTMmap"] = time_end - time_start

        time_start = time.time()
        F.vTMv(v)
        time_end = time.time()
        timings[repr.__name__]["vTMv"] = time_end - time_start

        time_start = time.time()
        F.trace()
        time_end = time.time()
        timings[repr.__name__]["tr"] = time_end - time_start

        try:
            time_start = time.time()
            F.norm()
            time_end = time.time()
            timings[repr.__name__]["frob"] = time_end - time_start
        except NotImplementedError:
            pass

        try:
            time_start = time.time()
            F.solve(v)
            time_end = time.time()
            timings[repr.__name__]["solve"] = time_end - time_start
        except:
            pass

        del F

    pprint.pprint(timings)
    return timings


# %%

with torch_hooks.use_unfold_impl_for_convs():
    unfold_timings = perform_timing()

with torch_hooks.use_conv_impl_for_convs():
    conv_timings = perform_timing()

if args.output is not None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "seed": seed,
                "timings": {
                    "unfold_convs": unfold_timings,
                    "conv_impl": conv_timings,
                },
            },
            indent=2,
        )
        + "\n"
    )
