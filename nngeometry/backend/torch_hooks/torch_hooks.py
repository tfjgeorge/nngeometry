from contextlib import contextmanager
from functools import partial

import torch

from nngeometry.object.vector import FVector, PVector

from .._backend import AbstractBackend
from .grads import FactoryMap


def instance_buffer_handles(func):
    def _cleanup(self):
        del self._buffer
        for h in self._handles:
            h.remove()
        del self._handles

    def _decorator(self, *args, **kwargs):
        try:
            self._buffer = dict()
            self._handles = []
            return func(self, *args, **kwargs)
        finally:
            _cleanup(self)

    return _decorator


class TorchHooksJacobianBackend(AbstractBackend):
    r"""
    Computes jacobians
    :math:`\mathbf{J}_{ijk}=\\frac{\partial f\left(x_{j}\\right)_{i}}{\delta\mathbf{w}_{k}}`,
    FIM matrices :math:`\mathbf{F}_{k,k'}=\\frac{1}{n}\sum_{i,j}\mathbf{J}_{ijk}\mathbf{J}_{ijk'}`
    and NTK matrices :math:`\mathbf{K}_{iji'j'}=\sum_{k}\mathbf{J}_{ijk}\mathbf{J}_{ijk'}`.

    This generator is written in pure PyTorch and exploits some tricks in order to make
    computations more efficient.

    :param layer_collection:
    :type layer_collection: :class:`.layercollection.LayerCollection`
    :param model:
    :type model: Pytorch `nn.Module`
    :param function: A function :math:`f\left(X,Y,Z\\right)` where :math:`X,Y,Z` are
        minibatchs returned by the dataloader (Note that in some cases :math:`Y,Z` are
        not required). If None, it defaults to `function = lambda *x: model(x[0])`
    :type function: python function

    """

    def __init__(
        self, model, function=None, centering=False, verbose=False, scale="mean"
    ):
        if scale not in ("mean", "none"):
            raise ValueError("scale must be either 'mean' or 'none'")
        self.model = model
        self.centering = centering
        self.verbose = verbose
        self.scale = scale

        # this contains functions that require knowledge of number of
        # outputs, not known before first minibatch
        self.delayed_for_n_output = []

        if function is None:

            def function(*x):
                return model(x[0])

        self.function = function

    def _normalization(self, n_examples):
        return n_examples if self.scale == "mean" else 1

    @instance_buffer_handles
    def get_covariance_matrix(self, examples, layer_collection):
        layerid_to_mod = layer_collection.get_layerid_module_map(self.model)

        self._handles += self._add_hooks(
            self._hook_savex,
            self._hook_compute_flat_grad,
            layerid_to_mod,
            layer_collection,
        )
        forward = partial(self._forward, layerid_to_mod.values())

        device = self._check_same_device(layerid_to_mod.values())
        dtype = self._check_same_dtype(layerid_to_mod.values())
        loader = self._get_dataloader(examples)
        n_examples = len(loader.sampler)
        n_parameters = layer_collection.numel()
        bs = loader.batch_size
        G = torch.zeros((n_parameters, n_parameters), device=device, dtype=dtype)
        self._buffer["grads"] = torch.zeros(
            (1, bs, n_parameters), device=device, dtype=dtype
        )
        if self.centering:

            def _f(n_output):
                self._buffer["grad_mean"] = torch.zeros(
                    (n_output, n_parameters), device=device, dtype=dtype
                )

            self.delayed_for_n_output.append(_f)

        self._buffer["start"] = 0
        self._buffer["i_output"] = 0
        for d in self._get_iter_loader(loader):
            self._buffer["xs"] = dict()
            output, backward = forward(*d)
            output = output.sum(dim=0)
            n_output = output.size(-1)
            self._exec_delayed_n_output(n_output)
            for i in range(n_output):
                self._buffer["grads"].zero_()
                backward(
                    output[i],
                    retain_graph=i < n_output - 1,
                )
                G += torch.mm(self._buffer["grads"][0].t(), self._buffer["grads"][0])
                if self.centering:
                    self._buffer["grad_mean"][i].add_(
                        self._buffer["grads"][0].sum(dim=0)
                    )
        if self.centering:
            G -= (
                torch.mm(self._buffer["grad_mean"].t(), self._buffer["grad_mean"])
                / n_examples
            )

        return G / self._normalization(n_examples)

    @instance_buffer_handles
    def get_covariance_diag(self, examples, layer_collection):
        if self.centering:
            raise NotImplementedError
        layerid_to_mod = layer_collection.get_layerid_module_map(self.model)

        self._handles += self._add_hooks(
            self._hook_savex,
            self._hook_compute_diag,
            layerid_to_mod,
            layer_collection,
        )
        forward = partial(self._forward, layerid_to_mod.values())

        device = self._check_same_device(layerid_to_mod.values())
        dtype = self._check_same_dtype(layerid_to_mod.values())
        loader = self._get_dataloader(examples)
        n_examples = len(loader.sampler)
        n_parameters = layer_collection.numel()
        self._buffer["diag_m"] = torch.zeros(
            (n_parameters,), device=device, dtype=dtype
        )
        self._buffer["start"] = 0
        for d in self._get_iter_loader(loader):
            self._buffer["xs"] = dict()
            output, backward = forward(*d)
            output = output.sum(dim=0)
            n_output = output.size(-1)

            for i in range(n_output):
                backward(
                    output[i],
                    retain_graph=i < n_output - 1,
                )
        diag_m = self._buffer["diag_m"] / self._normalization(n_examples)

        return diag_m

    @instance_buffer_handles
    def get_covariance_blocks(
        self, examples, layer_collection, representations, strategy="kfac"
    ):
        """Accumulate different block representations in one data pass.

        ``representations`` maps each layer id to ``dense``, ``quasidiag``, or
        ``kfac``. The latter also supports the ``one_iter_kpsvd`` initializer.
        """
        if self.centering:
            raise NotImplementedError
        if strategy not in ("kfac", "one_iter_kpsvd"):
            raise NotImplementedError
        valid_representations = {"dense", "quasidiag", "kfac"}
        if any(rep not in valid_representations for rep in representations.values()):
            raise ValueError(f"representations must be one of {valid_representations}")
        if set(representations) != set(layer_collection.layers):
            raise ValueError("representations must specify every layer exactly once")

        layerid_to_mod = layer_collection.get_layerid_module_map(self.model)
        self._handles += self._add_hooks(
            self._hook_savex,
            self._hook_compute_block,
            layerid_to_mod,
            layer_collection,
        )
        forward = partial(self._forward, layerid_to_mod.values())

        device = self._check_same_device(layerid_to_mod.values())
        dtype = self._check_same_dtype(layerid_to_mod.values())

        loader = self._get_dataloader(examples)
        n_examples = len(loader.sampler)
        self._buffer["representations"] = representations
        self._buffer["strategy"] = strategy
        self._buffer["blocks"] = dict()
        for layer_id, layer in layer_collection.layers.items():
            representation = representations[layer_id]
            if representation == "dense":
                self._buffer["blocks"][layer_id] = torch.zeros(
                    (layer.numel(), layer.numel()), device=device, dtype=dtype
                )
            elif representation == "quasidiag":
                diagonal = torch.zeros((layer.numel(),), device=device, dtype=dtype)
                cross = (
                    torch.zeros(layer.weight.size, device=device, dtype=dtype)
                    if layer.has_bias()
                    else None
                )
                self._buffer["blocks"][layer_id] = (diagonal, cross)
            else:
                if strategy == "one_iter_kpsvd" and layer.__class__.__name__ not in (
                    "LinearLayer",
                    "Conv2dLayer",
                    "Conv1dLayer",
                    "EmbeddingLayer",
                ):
                    raise NotImplementedError
                s_g, s_a = self._kfac_block_sizes(layer)
                self._buffer["blocks"][layer_id] = (
                    torch.zeros((s_a, s_a), device=device, dtype=dtype),
                    torch.zeros((s_g, s_g), device=device, dtype=dtype),
                )

        for d in self._get_iter_loader(loader):
            self._buffer["xs"] = dict()
            output, backward = forward(*d)
            output = output.sum(dim=0)
            n_output = output.size(-1)
            for self._buffer["i_output"] in range(n_output):
                backward(
                    output[self._buffer["i_output"]],
                    retain_graph=self._buffer["i_output"] < n_output - 1,
                )
        blocks = {}
        for layer_id, representation in representations.items():
            block = self._buffer["blocks"][layer_id]
            if representation == "dense":
                block.div_(self._normalization(n_examples))
            elif representation == "quasidiag":
                for part in block:
                    if part is not None:
                        part.div_(self._normalization(n_examples))
            else:
                block[0].div_(n_examples)
                block[1].div_(n_examples)
                if strategy == "kfac":
                    block[0].mul_(n_output**0.5)
                    block[1].div_(n_output**0.5)
                else:
                    # 3.1.2 in https://arxiv.org/pdf/2406.17748v1
                    trace = torch.trace(block[1])
                    block[0].div_(trace**0.5)
                    block[1].div_(trace**0.5)
                if self.scale == "none":
                    block[0].mul_(n_examples**0.5)
                    block[1].mul_(n_examples**0.5)
            blocks[layer_id] = block
        return blocks

    @staticmethod
    def _kfac_block_sizes(layer):
        layer_class = layer.__class__.__name__
        if layer_class == "LinearLayer":
            s_g, s_a = layer.out_features, layer.in_features
        elif layer_class == "Conv2dLayer":
            s_g = layer.out_channels
            s_a = layer.in_channels * layer.kernel_size[0] * layer.kernel_size[1]
        elif layer_class == "Conv1dLayer":
            s_g = layer.out_channels
            s_a = layer.in_channels * layer.kernel_size[0]
        elif layer_class == "EmbeddingLayer":
            s_g, s_a = layer.embedding_dim, layer.num_embeddings
        else:
            raise NotImplementedError
        if layer.has_bias():
            s_a += 1
        return s_g, s_a

    def _hook_compute_block(self, mod, gy, layer_id, layer_collection):
        representation = self._buffer["representations"][layer_id]
        if representation == "dense":
            return self._hook_compute_layer_blocks(mod, gy, layer_id, layer_collection)
        if representation == "quasidiag":
            return self._hook_compute_quasidiag(mod, gy, layer_id, layer_collection)
        if self._buffer["strategy"] == "one_iter_kpsvd":
            return self._hook_init_kpsvd_blocks(mod, gy, layer_id, layer_collection)
        return self._hook_compute_kfac_blocks(mod, gy, layer_id, layer_collection)

    @instance_buffer_handles
    def get_one_iter_kpsvd(self, blocks, examples, layer_collection):
        layerid_to_mod = layer_collection.get_layerid_module_map(self.model)
        self._handles += self._add_hooks(
            self._hook_savex,
            self._hook_update_kpsvd_blocks,
            layerid_to_mod,
            layer_collection,
        )
        forward = partial(self._forward, layerid_to_mod.values())

        loader = self._get_dataloader(examples)
        n_examples = len(loader.sampler)

        self._buffer["prev_blocks"] = dict()
        self._buffer["blocks"] = dict()
        for layer_id, _ in layer_collection.layers.items():
            self._buffer["prev_blocks"][layer_id] = (
                None,
                blocks[layer_id][1] / torch.linalg.matrix_norm(blocks[layer_id][1]),
            )
            self._buffer["blocks"][layer_id] = (
                torch.zeros_like(blocks[layer_id][0]),
                None,
            )

        self._buffer["kpsvd_update"] = "xx"
        for d in self._get_iter_loader(loader):
            self._buffer["xs"] = dict()
            output, backward = forward(*d)
            output = output.sum(dim=0)
            n_output = output.size(-1)
            for self._buffer["i_output"] in range(n_output):
                backward(
                    output[self._buffer["i_output"]],
                    retain_graph=self._buffer["i_output"] < n_output - 1,
                )

        for layer_id, _ in layer_collection.layers.items():
            self._buffer["blocks"][layer_id][0].div_(n_examples)
            self._buffer["prev_blocks"][layer_id] = (
                self._buffer["blocks"][layer_id][0]
                / torch.linalg.matrix_norm(self._buffer["blocks"][layer_id][0]),
                None,
            )
            self._buffer["blocks"][layer_id] = (
                None,
                torch.zeros_like(blocks[layer_id][1]),
            )

        self._buffer["kpsvd_update"] = "gg"
        for d in self._get_iter_loader(loader):
            self._buffer["xs"] = dict()
            output, backward = forward(*d)
            output = output.sum(dim=0)
            n_output = output.size(-1)
            for self._buffer["i_output"] in range(n_output):
                backward(
                    output[self._buffer["i_output"]],
                    retain_graph=self._buffer["i_output"] < n_output - 1,
                )
        for layer_id in layer_collection.layers.keys():
            self._buffer["blocks"][layer_id][1].div_(n_examples)
            self._buffer["blocks"][layer_id] = (
                self._buffer["prev_blocks"][layer_id][0],
                self._buffer["blocks"][layer_id][1],
            )

            norm = torch.linalg.matrix_norm(self._buffer["blocks"][layer_id][1])
            self._buffer["blocks"][layer_id][0].mul_(norm**0.5)
            self._buffer["blocks"][layer_id][1].div_(norm**0.5)

        return self._buffer["blocks"]

    @instance_buffer_handles
    def get_jacobian(self, examples, layer_collection):
        layerid_to_mod = layer_collection.get_layerid_module_map(self.model)

        self._handles += self._add_hooks(
            self._hook_savex,
            self._hook_compute_flat_grad,
            layerid_to_mod,
            layer_collection,
        )
        forward = partial(self._forward, layerid_to_mod.values())

        device = self._check_same_device(layerid_to_mod.values())
        dtype = self._check_same_dtype(layerid_to_mod.values())
        loader = self._get_dataloader(examples)
        n_examples = len(loader.sampler)
        n_parameters = layer_collection.numel()

        def _f(n_output):
            self._buffer["grads"] = torch.zeros(
                (n_output, n_examples, n_parameters), device=device, dtype=dtype
            )

        self.delayed_for_n_output.append(_f)

        self._buffer["start"] = 0
        for d in self._get_iter_loader(loader):
            self._buffer["xs"] = dict()
            output, backward = forward(*d)
            output = output.sum(dim=0)
            n_output = output.size(-1)
            self._exec_delayed_n_output(n_output)
            for self._buffer["i_output"] in range(n_output):
                backward(
                    output[self._buffer["i_output"]],
                    retain_graph=self._buffer["i_output"] < n_output - 1,
                )
            self._buffer["start"] += d[0].size(0)
        grads = self._buffer["grads"]
        if self.centering:
            grads -= grads.mean(dim=1, keepdim=True)

        return grads

    @instance_buffer_handles
    def get_jacobian_factored(self, examples, layer_collection):
        """Store layer activations and output derivatives without forming Jacobians."""
        if self.centering:
            raise NotImplementedError(
                "PFMapBlocks does not support centered Jacobians"
            )

        layerid_to_mod = layer_collection.get_layerid_module_map(self.model)

        self._handles += self._add_hooks(
            self._hook_savex,
            self._hook_compute_factored_grad,
            layerid_to_mod,
            layer_collection,
        )
        forward = partial(self._forward, layerid_to_mod.values())
        loader = self._get_dataloader(examples)
        n_examples = len(loader.sampler)
        self._buffer["blocks"] = {}
        self._buffer["n_examples"] = n_examples
        self._buffer["start"] = 0
        self._buffer["i_output"] = 0
        self._buffer["n_output"] = None

        for batch in self._get_iter_loader(loader):
            self._buffer["xs"] = {}
            output, backward = forward(*batch)
            output = output.sum(dim=0)
            if self._buffer["n_output"] is None:
                self._buffer["n_output"] = output.size(-1)
            elif self._buffer["n_output"] != output.size(-1):
                raise ValueError("Output dimension changed between minibatches")
            for self._buffer["i_output"] in range(output.size(-1)):
                backward(
                    output[self._buffer["i_output"]],
                    retain_graph=self._buffer["i_output"] < output.size(-1) - 1,
                )
            self._buffer["start"] += batch[0].size(0)
        return self._buffer["blocks"]

    @instance_buffer_handles
    def get_gram_matrix(self, examples, layer_collection):
        layerid_to_mod = layer_collection.get_layerid_module_map(self.model)

        self._handles += self._add_hooks(
            self._hook_savex_io,
            self._hook_kxy,
            layerid_to_mod,
            layer_collection,
        )
        forward = partial(self._forward, layerid_to_mod.values())

        device = self._check_same_device(layerid_to_mod.values())
        dtype = self._check_same_dtype(layerid_to_mod.values())
        loader = self._get_dataloader(examples)
        n_examples = len(loader.sampler)

        def _f(n_output):
            self._buffer["G"] = torch.zeros(
                (n_output, n_examples, n_output, n_examples),
                device=device,
                dtype=dtype,
            )

        self.delayed_for_n_output.append(_f)

        self._buffer["gy_outer"] = dict()
        self._buffer["e_outer"] = 0
        for i_outer, d in enumerate(self._get_iter_loader(loader)):
            self._buffer["x_outer"] = dict()
            # used in hooks to switch between store/compute
            self.outerloop_switch = True
            bs_outer = d[0].size(0)
            output_outer, backward_outer = forward(*d)
            output_outer = output_outer.sum(dim=0)
            n_output = output_outer.size(-1)
            self._exec_delayed_n_output(n_output)

            for self._buffer["i_output_outer"] in range(n_output):
                self.outerloop_switch = True
                backward_outer(
                    output_outer[self._buffer["i_output_outer"]],
                    retain_graph=self._buffer["i_output_outer"] < n_output - 1,
                )
                self.outerloop_switch = False

                self._buffer["e_inner"] = 0
                for i_inner, d in enumerate(loader):
                    self._buffer["x_inner"] = dict()
                    if i_inner > i_outer:
                        break
                    bs_inner = d[0].size(0)
                    output_inner, backward_inner = forward(*d)
                    output_inner = output_inner.sum(dim=0)
                    for self._buffer["i_output_inner"] in range(n_output):
                        backward_inner(
                            output_inner[self._buffer["i_output_inner"]],
                            retain_graph=self._buffer["i_output_inner"] < n_output - 1,
                        )

                    # since self._buffer['G'] is a symmetric matrix we only need to
                    # compute the upper or lower triangle
                    # => copy block and exclude diagonal
                    if (
                        i_inner < i_outer
                        and self._buffer["i_output_outer"] == n_output - 1
                    ):
                        self._buffer["G"][
                            :,
                            self._buffer["e_outer"] : self._buffer["e_outer"]
                            + bs_outer,
                            :,
                            self._buffer["e_inner"] : self._buffer["e_inner"]
                            + bs_inner,
                        ] += self._buffer["G"][
                            :,
                            self._buffer["e_inner"] : self._buffer["e_inner"]
                            + bs_inner,
                            :,
                            self._buffer["e_outer"] : self._buffer["e_outer"]
                            + bs_outer,
                        ].permute(
                            2, 3, 0, 1
                        )
                    self._buffer["e_inner"] += bs_inner

            self._buffer["e_outer"] += bs_outer
        G = self._buffer["G"]
        if self.centering:
            C = (
                torch.eye(n_examples, device=G.device)
                - torch.ones((n_examples, n_examples), device=G.device) / n_examples
            )
            sG = G.size()
            G = torch.mm(G.view(-1, n_examples), C)
            G = (
                torch.mm(
                    C,
                    G.view(sG[0], sG[1], -1)
                    .permute(1, 0, 2)
                    .contiguous()
                    .view(n_examples, -1),
                )
                .view(sG[1], sG[0], -1)
                .permute(1, 0, 2)
                .contiguous()
                .view(*sG)
            )

        return G

    @instance_buffer_handles
    def get_kfe_diag(self, kfe, examples, layer_collection):
        layerid_to_mod = layer_collection.get_layerid_module_map(self.model)

        self._handles += self._add_hooks(
            self._hook_savex,
            self._hook_compute_kfe_diag,
            layerid_to_mod,
            layer_collection,
        )
        forward = partial(self._forward, layerid_to_mod.values())

        device = self._check_same_device(layerid_to_mod.values())
        dtype = self._check_same_dtype(layerid_to_mod.values())

        loader = self._get_dataloader(examples)
        n_examples = len(loader.sampler)
        self._buffer["diags"] = dict()
        self._buffer["kfe"] = kfe
        for layer_id, layer in layer_collection.layers.items():
            layer_class = layer.__class__.__name__
            if layer_class == "LinearLayer":
                sG = layer.out_features
                sA = layer.in_features
            elif layer_class == "Conv2dLayer":
                sG = layer.out_channels
                sA = layer.in_channels * layer.kernel_size[0] * layer.kernel_size[1]
            elif layer_class == "Conv1dLayer":
                sG = layer.out_channels
                sA = layer.in_channels * layer.kernel_size[0]
            elif layer_class == "EmbeddingLayer":
                sG = layer.embedding_dim
                sA = layer.num_embeddings
            if layer.has_bias():
                sA += 1
            self._buffer["diags"][layer_id] = torch.zeros(
                (sG * sA), device=device, dtype=dtype
            )

        for d in self._get_iter_loader(loader):
            self._buffer["xs"] = dict()
            output, backward = forward(*d)
            output = output.sum(dim=0)
            n_output = output.size(-1)
            for self._buffer["i_output"] in range(n_output):
                backward(
                    output[self._buffer["i_output"]],
                    retain_graph=self._buffer["i_output"] < n_output - 1,
                )
        diags = {
            l_id: self._buffer["diags"][l_id] / self._normalization(n_examples)
            for l_id in layer_collection.layers.keys()
        }

        return diags

    @instance_buffer_handles
    def implicit_mv(self, v, examples, layer_collection):
        layerid_to_mod = layer_collection.get_layerid_module_map(self.model)

        self._handles += self._add_hooks(
            self._hook_savex,
            self._hook_compute_Jv,
            layerid_to_mod,
            layer_collection,
        )
        forward = partial(self._forward, layerid_to_mod.values())

        self._buffer["v"] = v.to_dict()
        parameters = []
        mv = dict()
        for layer_id, layer in layer_collection.layers.items():
            mod = layer_collection.get_layerid_module_map(self.model)[layer_id]
            mod_class = mod.__class__.__name__
            if mod_class in ["BatchNorm1d", "BatchNorm2d"]:
                raise NotImplementedError
            parameters.append(mod.weight)
            mv[mod.weight] = torch.zeros_like(mod.weight)
            if layer.has_bias():
                parameters.append(mod.bias)
                mv[mod.bias] = torch.zeros_like(mod.bias)

        device = self._check_same_device(layerid_to_mod.values())
        dtype = self._check_same_dtype(layerid_to_mod.values())
        loader = self._get_dataloader(examples)
        n_examples = len(loader.sampler)

        self._buffer["i_output"] = 0
        self._buffer["start"] = 0
        for d in self._get_iter_loader(loader):
            self._buffer["xs"] = dict()
            output, backward = forward(*d)
            n_output = output.size(-1)
            pseudo_loss = 0
            for i in range(n_output):
                # TODO reuse instead of reallocating memory
                self._buffer["Jv"] = torch.zeros(
                    (1, d[0].size(0)), device=device, dtype=dtype
                )
                self._buffer["compute_switch"] = True
                backward(output[:, i].sum(dim=0), retain_graph=True)
                pseudo_loss += torch.dot(self._buffer["Jv"][0, :], output[:, i])

            self._buffer["compute_switch"] = False
            with self._unfreeze(parameters):
                grads = torch.autograd.grad(pseudo_loss, parameters, only_inputs=True)
                for i_p, p in enumerate(parameters):
                    mv[p].add_(grads[i_p])

        output_dict = dict()
        for layer_id, layer in layer_collection.layers.items():
            mod = layer_collection.get_layerid_module_map(self.model)[layer_id]
            if layer.has_bias():
                output_dict[layer_id] = (
                    mv[mod.weight] / self._normalization(n_examples),
                    mv[mod.bias] / self._normalization(n_examples),
                )
            else:
                output_dict[layer_id] = (
                    mv[mod.weight] / self._normalization(n_examples),
                )

        return PVector(layer_collection=layer_collection, dict_repr=output_dict)

    @instance_buffer_handles
    def implicit_vTMv(self, v, examples, layer_collection):
        layerid_to_mod = layer_collection.get_layerid_module_map(self.model)

        self._handles += self._add_hooks(
            self._hook_savex,
            self._hook_compute_Jv,
            layerid_to_mod,
            layer_collection,
        )
        forward = partial(self._forward, layerid_to_mod.values())

        self._buffer["v"] = v.to_dict()

        device = self._check_same_device(layerid_to_mod.values())
        dtype = self._check_same_dtype(layerid_to_mod.values())
        loader = self._get_dataloader(examples)
        n_examples = len(loader.sampler)

        for layer_id, layer in layer_collection.layers.items():
            mod = layer_collection.get_layerid_module_map(self.model)[layer_id]
            mod_class = mod.__class__.__name__
            if mod_class in ["BatchNorm1d", "BatchNorm2d"]:
                raise NotImplementedError

        self._buffer["i_output"] = 0
        self._buffer["start"] = 0
        norm2 = 0
        self._buffer["compute_switch"] = True
        for d in self._get_iter_loader(loader):
            self._buffer["xs"] = dict()
            output, backward = forward(*d)
            output = output.sum(dim=0)
            n_output = output.size(-1)
            for i in range(n_output):
                # TODO reuse instead of reallocating memory
                self._buffer["Jv"] = torch.zeros(
                    (1, d[0].size(0)), device=device, dtype=dtype
                )
                backward(
                    output[i],
                    retain_graph=i < n_output - 1,
                )
                norm2 += (self._buffer["Jv"] ** 2).sum()
        norm = norm2 / self._normalization(n_examples)

        return norm

    @instance_buffer_handles
    def implicit_trace(self, examples, layer_collection):
        layerid_to_mod = layer_collection.get_layerid_module_map(self.model)

        self._handles += self._add_hooks(
            self._hook_savex,
            self._hook_compute_trace,
            layerid_to_mod,
            layer_collection,
        )
        forward = partial(self._forward, layerid_to_mod.values())

        device = next(self.model.parameters()).device
        loader = self._get_dataloader(examples)
        n_examples = len(loader.sampler)

        self._buffer["trace"] = torch.tensor(0.0, device=device)
        for d in self._get_iter_loader(loader):
            self._buffer["xs"] = dict()
            output, backward = forward(*d)
            output = output.sum(dim=0)
            n_output = output.size(-1)
            for i in range(n_output):
                backward(
                    output[i],
                    retain_graph=i < n_output - 1,
                )
        trace = self._buffer["trace"] / self._normalization(n_examples)

        return trace

    @instance_buffer_handles
    def implicit_Jv(self, v, examples, layer_collection):
        layerid_to_mod = layer_collection.get_layerid_module_map(self.model)

        self._handles += self._add_hooks(
            self._hook_savex,
            self._hook_compute_Jv,
            layerid_to_mod,
            layer_collection,
        )
        forward = partial(self._forward, layerid_to_mod.values())

        self._buffer["v"] = v.to_dict()

        device = self._check_same_device(layerid_to_mod.values())
        dtype = self._check_same_dtype(layerid_to_mod.values())
        loader = self._get_dataloader(examples)
        n_examples = len(loader.sampler)

        def _f(n_output):
            self._buffer["Jv"] = torch.zeros(
                (n_output, n_examples), device=device, dtype=dtype
            )

        self.delayed_for_n_output.append(_f)

        self._buffer["start"] = 0
        self._buffer["compute_switch"] = True
        for d in self._get_iter_loader(loader):
            self._buffer["xs"] = dict()
            output, backward = forward(*d)
            output = output.sum(dim=0)
            n_output = output.size(-1)
            self._exec_delayed_n_output(n_output)
            for self._buffer["i_output"] in range(n_output):
                backward(
                    output[self._buffer["i_output"]],
                    retain_graph=self._buffer["i_output"] < n_output - 1,
                )
            self._buffer["start"] += d[0].size(0)

        return FVector(vector_repr=self._buffer["Jv"])

    def _add_hooks(self, hook_x, hook_gy, layerid_to_mod, layer_collection):
        handles = []

        def _hook_x(mod, i, o, layer_id):
            hook_x(mod, i)
            o.register_hook(
                lambda g_o: hook_gy(
                    mod, g_o, layer_id=layer_id, layer_collection=layer_collection
                )
            )

        for l_id, mod in layerid_to_mod.items():
            handles.append(mod.register_forward_hook(partial(_hook_x, layer_id=l_id)))
            handles.append(
                mod.register_forward_hook(
                    partial(self._hook_check_module_usage, layer_id=l_id)
                )
            )

        return handles

    def _hook_check_module_usage(self, mod, *args, layer_id):
        if layer_id in self._buffer["seen_layer_ids"]:
            raise NotImplementedError(
                "Passing through module "
                f"{layer_id!r} more than once is not currently implemented "
                "with TorchHooks backend"
            )
        self._buffer["seen_layer_ids"].add(layer_id)
        for _, parameter in mod.named_parameters(recurse=False, remove_duplicate=False):
            previous_layer = self._buffer["parameter_to_layer"].get(id(parameter))
            if previous_layer is not None and previous_layer != layer_id:
                raise NotImplementedError(
                    "TorchHooks backend does not support shared parameters "
                    f"between modules {previous_layer!r} and {layer_id!r}"
                )
            self._buffer["parameter_to_layer"][id(parameter)] = layer_id

    @staticmethod
    @contextmanager
    def _unfreeze(parameters):
        frozen_parameters = []
        try:
            for p in parameters:
                if not p.requires_grad:
                    p.requires_grad_(True)
                    frozen_parameters.append(p)
            yield
        finally:
            for p in frozen_parameters:
                p.requires_grad_(False)

    @staticmethod
    @contextmanager
    def _collect_grad_wrt(modules):
        grad_wrt = []
        handles = []

        def _hook_collect_grad_wrt(mod, i, o):
            grad_wrt.append(torch.autograd.graph.get_gradient_edge(o))

        try:
            for mod in modules:
                handles.append(mod.register_forward_hook(_hook_collect_grad_wrt))
            yield grad_wrt
        finally:
            for handle in handles:
                handle.remove()

    def _forward(self, modules, *d):
        self._buffer["seen_layer_ids"] = set()
        self._buffer["parameter_to_layer"] = {}
        parameters = (p for mod in modules for p in mod.parameters())

        with (
            self._unfreeze(parameters),
            self._collect_grad_wrt(modules) as grad_wrt,
        ):
            output = self.function(*d).view(d[0].size(0), -1)

        if not grad_wrt:
            raise RuntimeError(
                "None of the layers in layer_collection were passed through during "
                "the forward pass."
            )

        backward = partial(torch.autograd.backward, inputs=grad_wrt)

        return output, backward

    def _hook_savex(self, mod, i):
        self._buffer["xs"][mod] = i[0]

    def _hook_savex_io(self, mod, i):
        if self.outerloop_switch:
            self._buffer["x_outer"][mod] = i[0]
        else:
            self._buffer["x_inner"][mod] = i[0]

    def _hook_compute_flat_grad(self, mod, gy, layer_id, layer_collection):
        x = self._buffer["xs"][mod]
        bs = x.size(0)
        layer = layer_collection[layer_id]
        start_p = layer_collection.p_pos[layer_id]
        FactoryMap[layer.__class__].flat_grad(
            self._buffer["grads"][
                self._buffer["i_output"],
                self._buffer["start"] : self._buffer["start"] + bs,
                start_p : start_p + layer.numel(),
            ],
            mod,
            layer,
            x,
            gy,
        )

    def _hook_compute_factored_grad(self, mod, gy, layer_id, layer_collection):
        layer = layer_collection[layer_id]
        factory = FactoryMap[layer.__class__]
        x = self._buffer["xs"][mod]
        batch_size = x.size(0)
        if not hasattr(factory, "activations") or not hasattr(
            factory, "output_derivatives"
        ):
            if layer_id not in self._buffer["blocks"]:
                self._buffer["blocks"][layer_id] = torch.zeros(
                    self._buffer["n_output"],
                    self._buffer["n_examples"],
                    layer.numel(),
                    dtype=gy.dtype,
                    device=gy.device,
                )
            start = self._buffer["start"]
            factory.flat_grad(
                self._buffer["blocks"][layer_id][
                    self._buffer["i_output"], start : start + batch_size
                ],
                mod,
                layer,
                x,
                gy,
            )
            return

        output_gradients = factory.output_derivatives(mod, layer, gy)
        if self._buffer["i_output"] == 0:
            activations = factory.activations(mod, layer, x)
            if activations.size(1) != output_gradients.size(1):
                raise RuntimeError(
                    "Misaligned activations and output gradients for "
                    f"layer {layer_id!r}"
                )
            if layer_id not in self._buffer["blocks"]:
                self._buffer["blocks"][layer_id] = (
                    torch.empty(
                        self._buffer["n_examples"],
                        *activations.shape[1:],
                        dtype=activations.dtype,
                        device=activations.device,
                    ),
                    torch.empty(
                        self._buffer["n_output"],
                        self._buffer["n_examples"],
                        *output_gradients.shape[1:],
                        dtype=output_gradients.dtype,
                        device=output_gradients.device,
                    ),
                )
            self._buffer["blocks"][layer_id][0][
                self._buffer["start"] : self._buffer["start"] + batch_size
            ].copy_(activations)
        elif layer_id not in self._buffer["blocks"]:
            raise RuntimeError(f"Missing first output gradient for layer {layer_id!r}")

        gradients = self._buffer["blocks"][layer_id][1]
        if output_gradients.shape[1:] != gradients.shape[2:]:
            raise RuntimeError(
                f"Output-gradient shape changed for layer {layer_id!r}"
            )
        gradients[
            self._buffer["i_output"],
            self._buffer["start"] : self._buffer["start"] + batch_size,
        ].copy_(output_gradients)

    def _hook_compute_diag(self, mod, gy, layer_id, layer_collection):
        x = self._buffer["xs"][mod]
        layer = layer_collection[layer_id]
        start_p = layer_collection.p_pos[layer_id]
        FactoryMap[layer.__class__].diag(
            self._buffer["diag_m"][start_p : start_p + layer.numel()], mod, layer, x, gy
        )

    def _hook_compute_quasidiag(self, mod, gy, layer_id, layer_collection):
        x = self._buffer["xs"][mod]
        layer = layer_collection[layer_id]
        diag, cross = self._buffer["blocks"][layer_id]
        FactoryMap[layer.__class__].quasidiag(diag, cross, mod, layer, x, gy)

    def _hook_compute_layer_blocks(self, mod, gy, layer_id, layer_collection):
        x = self._buffer["xs"][mod]
        layer = layer_collection[layer_id]
        block = self._buffer["blocks"][layer_id]
        FactoryMap[layer.__class__].layer_block(block, mod, layer, x, gy)

    def _hook_init_kpsvd_blocks(self, mod, gy, layer_id, layer_collection):
        mod_class = mod.__class__.__name__
        x = self._buffer["xs"][mod]
        layer = layer_collection[layer_id]
        block = self._buffer["blocks"][layer_id]
        if mod_class in ["Linear", "Conv2d", "Conv1d", "Embedding"]:
            FactoryMap[layer.__class__].init_kpsvd(
                block[0], block[1], mod, layer, x, gy
            )
        else:
            raise NotImplementedError

    def _hook_update_kpsvd_blocks(self, mod, gy, layer_id, layer_collection):
        mod_class = mod.__class__.__name__
        x = self._buffer["xs"][mod]
        layer = layer_collection[layer_id]
        if mod_class not in ["Linear", "Conv2d", "Conv1d", "Embedding"]:
            raise NotImplementedError

        factory = FactoryMap[layer.__class__]
        if self._buffer["kpsvd_update"] == "gg":
            block_a = self._buffer["prev_blocks"][layer_id][0]
            buffer_g = self._buffer["blocks"][layer_id][1]
            factory.kpsvd_update_gg(buffer_g, mod, layer, x, gy, block_a)
        else:
            block_g = self._buffer["prev_blocks"][layer_id][1]
            buffer_a = self._buffer["blocks"][layer_id][0]
            factory.kpsvd_update_xx(buffer_a, mod, layer, x, gy, block_g)

    def _hook_compute_kfac_blocks(self, mod, gy, layer_id, layer_collection):
        mod_class = mod.__class__.__name__
        x = self._buffer["xs"][mod]
        layer = layer_collection[layer_id]
        block = self._buffer["blocks"][layer_id]
        if mod_class in ["Linear", "Conv2d", "Conv1d", "Embedding"]:
            FactoryMap[layer.__class__].kfac_gg(block[1], mod, layer, x, gy)
            if self._buffer["i_output"] == 0:
                # do this only once if n_output > 1
                FactoryMap[layer.__class__].kfac_xx(block[0], mod, layer, x, gy)
        else:
            raise NotImplementedError

    def _hook_compute_kfe_diag(self, mod, gy, layer_id, layer_collection):
        mod_class = mod.__class__.__name__
        layer = layer_collection[layer_id]
        x = self._buffer["xs"][mod]
        evecs_a, evecs_g = self._buffer["kfe"][layer_id]
        if mod_class in ["Linear", "Conv2d", "Conv1d", "Embedding"]:
            FactoryMap[layer.__class__].kfe_diag(
                self._buffer["diags"][layer_id], mod, layer, x, gy, evecs_a, evecs_g
            )
        else:
            raise NotImplementedError

    def _hook_kxy(self, mod, gy, layer_id, layer_collection):
        if self.outerloop_switch:
            self._buffer["gy_outer"][mod] = gy
        else:
            layer = layer_collection[layer_id]
            gy_inner = gy
            gy_outer = self._buffer["gy_outer"][mod]
            x_outer = self._buffer["x_outer"][mod]
            x_inner = self._buffer["x_inner"][mod]
            bs_inner = x_inner.size(0)
            bs_outer = x_outer.size(0)
            FactoryMap[layer.__class__].kxy(
                self._buffer["G"][
                    self._buffer["i_output_inner"],
                    self._buffer["e_inner"] : self._buffer["e_inner"] + bs_inner,
                    self._buffer["i_output_outer"],
                    self._buffer["e_outer"] : self._buffer["e_outer"] + bs_outer,
                ],
                mod,
                layer,
                x_inner,
                gy_inner,
                x_outer,
                gy_outer,
            )

    def _hook_compute_Jv(self, mod, gy, layer_id, layer_collection):
        if self._buffer["compute_switch"]:
            x = self._buffer["xs"][mod]
            bs = x.size(0)
            layer = layer_collection.layers[layer_id]
            v_block = self._buffer["v"][layer_id]
            FactoryMap[layer.__class__].Jv(
                self._buffer["Jv"][
                    self._buffer["i_output"],
                    self._buffer["start"] : self._buffer["start"] + bs,
                ],
                mod,
                layer,
                x,
                gy,
                v_block.weight,
                v_block.bias,
            )

    def _hook_compute_trace(self, mod, gy, layer_id, layer_collection):
        x = self._buffer["xs"][mod]
        layer = layer_collection.layers[layer_id]
        FactoryMap[layer.__class__].trace(self._buffer["trace"], mod, layer, x, gy)

    def _exec_delayed_n_output(self, n_output):
        while len(self.delayed_for_n_output) > 0:
            self.delayed_for_n_output.pop()(n_output)
