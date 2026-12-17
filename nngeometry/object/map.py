from abc import ABC, abstractmethod

import torch

from nngeometry.backend.dummy import DummyGenerator
from nngeometry.layercollection import AbstractLayer
from nngeometry.object.vector import FVector, PVector, PVectorBlock, random_pvector


class PFMap(ABC):
    # PFMaps are objects that link the parameter space
    # to the function space, i.e. PullBack or PushForward
    # (practically speaking, jacobian matrices)

    def __matmul__(self, other):
        if isinstance(other, PVector):
            return self.jvp(other)
        elif isinstance(other, PFMapAdjoint):
            return self.batched_jvp(other.adjoint())
        else:
            return NotImplemented

    def __rmatmul__(self, other):
        if isinstance(self, AdjointMixin):
            return self.adjoint() @ other
        else:
            return NotImplemented

    @abstractmethod
    def jvp(self, v):
        pass

    @abstractmethod
    def batched_jvp(self, pfmap):
        pass


class AdjointMixin:
    @abstractmethod
    def vjp(self, v):
        pass

    @abstractmethod
    def batched_vjp(self, pfmap):
        pass

    def adjoint(self):
        return PFMapAdjoint(self)


class PFMapAdjoint:
    def __init__(self, pfmap):
        self.pfmap = pfmap

    def __matmul__(self, other):
        if isinstance(other, FVector):
            return self.pfmap.vjp(other)
        elif isinstance(other, PFMap):
            return self.pfmap.batched_vjp(other)
        else:
            return NotImplemented

    def __rmatmul__(self, other):
        return self.adjoint() @ other

    def adjoint(self):
        return self.pfmap


class PFMapBlockDense:
    """A PFMap block containing one layer's weight and bias components."""

    def __init__(self, data, layer):
        if not isinstance(layer, AbstractLayer):
            raise TypeError("layer must be an AbstractLayer instance")
        self.layer = layer

        expected_parts = 2 if layer.has_bias() else 1
        if len(data) != expected_parts:
            raise ValueError(f"Expected {expected_parts} layer map components")
        self.weight = self._reshape_component(data[0], layer.weight.size)
        self.bias = (
            self._reshape_component(data[1], layer.bias.size)
            if layer.has_bias()
            else None
        )

    @staticmethod
    def _reshape_component(data, parameter_shape):
        """Match a component to its parameter shape, preserving leading dims.

        Already-shaped data is returned unchanged; flattened data is reshaped
        when its last dimension has the right number of elements.
        """
        if data.shape[-len(parameter_shape) :] == parameter_shape:
            return data
        if data.shape[-1] != torch.Size(parameter_shape).numel():
            raise ValueError("Layer map component shape does not match parameters")
        leading_shape = data.shape[:-1]
        return data.reshape(*leading_shape, *parameter_shape)

    @classmethod
    def from_tensor(cls, data, layer, start=0):
        if not isinstance(layer, AbstractLayer):
            raise TypeError("layer must be an AbstractLayer instance")
        if not isinstance(data, torch.Tensor):
            raise TypeError("data must be a tensor")
        weight_size = layer.weight.numel()
        block_size = weight_size + (layer.bias.numel() if layer.has_bias() else 0)
        block_data = data[..., start : start + block_size]
        if block_data.shape[-1] != block_size:
            raise ValueError("Dense tensor does not contain a complete layer block")
        weight = block_data[..., :weight_size]
        components = (weight,)
        if layer.has_bias():
            components += (block_data[..., weight_size:],)
        return cls(components, layer=layer)

    @classmethod
    def from_tensor_homogeneous(cls, data, layer):
        """Construct from the homogeneous layout used by KFAC operations."""
        if not isinstance(layer, AbstractLayer):
            raise TypeError("layer must be an AbstractLayer instance")
        if not isinstance(data, torch.Tensor):
            raise TypeError("data must be a tensor")
        weight_shape = layer.weight.size
        row_size = layer.weight.numel() // weight_shape[0]
        expected_width = row_size + (1 if layer.has_bias() else 0)
        if data.ndim < 2 or data.shape[-2:] != (weight_shape[0], expected_width):
            raise ValueError("Homogeneous tensor shape does not match layer parameters")

        leading_shape = data.shape[:-2]
        if layer.has_bias():
            weight = data[..., :-1].reshape(*leading_shape, *weight_shape)
            bias = data[..., -1].reshape(*leading_shape, *layer.bias.size)
            return cls((weight, bias), layer=layer)
        weight = data.reshape(*leading_shape, *weight_shape)
        return cls((weight,), layer=layer)

    def to_tuple(self):
        return (self.weight, self.bias) if self.layer.has_bias() else (self.weight,)

    def to_torch(self):
        weight = self.weight.reshape(
            *self.weight.shape[: -len(self.layer.weight.size)], -1
        )
        if not self.layer.has_bias():
            return weight
        bias = self.bias.reshape(*self.bias.shape[: -len(self.layer.bias.size)], -1)
        return torch.cat([weight, bias], dim=-1)

    def to_torch_homogeneous(self):
        """Return homogeneous layout used by KFAC operations."""
        weight_shape = self.layer.weight.size
        weight = self.weight.reshape(
            *self.weight.shape[: -len(weight_shape)], weight_shape[0], -1
        )
        return (
            torch.cat([weight, self.bias.unsqueeze(-1)], dim=-1)
            if self.layer.has_bias()
            else weight
        )

    def __len__(self):
        return 2 if self.layer.has_bias() else 1

    def jvp(self, vector_block):
        """Apply this dense Jacobian block to a parameter-vector block."""
        return torch.einsum(
            "onp,p->on", self.to_torch(), vector_block.to_torch()
        )

    def vjp(self, vector):
        """Apply the transpose of this dense Jacobian block."""
        grad = torch.einsum("on,onp->p", vector.to_torch(), self.to_torch())
        return PVectorBlock.from_tensor(grad, self.layer)


class PFMapBlockFactored:
    """Layer Jacobian block stored as aligned activations and output gradients.

    Backend-created blocks retain raw module inputs ``x`` and output gradients
    ``gy``. Layer factories expand these to aligned activations of shape
    ``(examples, locations, input_features)`` and output gradients of shape
    ``(outputs, examples, locations, output_features)`` only when an operation
    needs the factored layout. Biased layers append a homogeneous column of ones
    during expansion. Convolution locations use the row-major order of ``unfold``
    and match the flattened spatial dimensions of output gradients. Embeddings
    retain integer token indices rather than one-hot activations; their parameter
    matrix is transposed relative to the other supported layer types.

    ``_raw`` distinguishes backend-stored ``(x, gy)`` from blocks that already
    contain expanded activations and output gradients; transformations can
    produce the latter representation.
    """

    def __init__(self, data, layer, mod=None, raw=False):
        if not isinstance(layer, AbstractLayer):
            raise TypeError("layer must be an AbstractLayer instance")
        if len(data) != 2:
            raise ValueError("Factored layer map requires activations and gradients")
        self.layer = layer
        self.mod = mod
        self._raw = raw
        if raw:
            self.x, self.gy = data
        else:
            self._activations, self._output_gradients = data

    @property
    def _factory(self):
        from nngeometry.backend.torch_hooks.grads import FactoryMap

        return FactoryMap[self.layer.__class__]

    @property
    def _supports_factored_operations(self):
        return not self._raw or (
            self.mod is not None
            and self._factory._supports_factored_operations
        )

    @property
    def activations(self):
        if self._raw:
            if not self._supports_factored_operations:
                raise NotImplementedError(
                    "This layer does not support factored operations"
                )
            if self.layer.__class__.__name__ == "EmbeddingLayer":
                from nngeometry.backend.torch_hooks.grads import (
                    check_embedding_arguments,
                )

                check_embedding_arguments(self.mod)
                if self.x.dtype not in (torch.int32, torch.int64):
                    raise TypeError("Embedding indices must have an integer dtype")
                return self.x.reshape(self.x.size(0), -1)
            return self._factory.expand_x(self.mod, self.layer, self.x)
        return self._activations

    @property
    def output_gradients(self):
        if self._raw:
            if not self._supports_factored_operations:
                raise NotImplementedError(
                    "This layer does not support factored operations"
                )
            return torch.stack(
                [
                    self._factory.expand_gy(self.mod, self.layer, gradients)
                    for gradients in self.gy
                ]
            )
        return self._output_gradients

    def _dense_block(self):
        if not self._raw:
            return PFMapBlockDense(self.to_tuple(), layer=self.layer)
        if self.mod is None:
            raise RuntimeError(
                "The module is required to materialize raw Jacobian data"
            )
        from nngeometry.backend.torch_hooks.grads import FactoryMap

        batch_size = self.x.size(0)
        dense = self.gy.new_zeros((self.gy.size(0), batch_size, self.layer.numel()))
        factory = FactoryMap[self.layer.__class__]
        for output_index in range(self.gy.size(0)):
            factory.flat_grad(
                dense[output_index], self.mod, self.layer, self.x, self.gy[output_index]
            )
        return PFMapBlockDense.from_tensor(dense, layer=self.layer)

    @classmethod
    def from_dense(cls, data, layer):
        outputs, examples = data.shape[:2]
        dtype, device = data.dtype, data.device
        if layer.__class__.__name__ == "EmbeddingLayer":
            vocab_size, embedding_size = layer.weight.size
            dense = data.reshape(outputs, examples, vocab_size, embedding_size)
            activations = torch.eye(vocab_size, dtype=dtype, device=device)
            activations = activations.unsqueeze(0).expand(examples, -1, -1)
            activations = activations.repeat_interleave(embedding_size, dim=1)
            basis = torch.eye(embedding_size, dtype=dtype, device=device)
            gradients = (
                dense.unsqueeze(-1)
                * basis.view(1, 1, 1, embedding_size, embedding_size)
            ).reshape(outputs, examples, vocab_size * embedding_size, embedding_size)
            return cls((activations, gradients), layer=layer)

        n_rows = layer.weight.size[0]
        n_features = layer.weight.numel() // n_rows
        homogeneous = data.new_zeros(
            outputs, examples, n_rows, n_features + int(layer.has_bias())
        )
        homogeneous[..., :n_features] = data[..., : layer.weight.numel()].reshape(
            outputs, examples, n_rows, n_features
        )
        if layer.has_bias():
            homogeneous[..., -1] = data[..., layer.weight.numel() :].reshape(
                outputs, examples, n_rows
            )
        activations = torch.eye(
            homogeneous.size(-1), dtype=dtype, device=device
        ).repeat(n_rows, 1)
        activations = activations.expand(examples, -1, -1)
        row_basis = torch.eye(n_rows, dtype=dtype, device=device)
        gradients = (
            homogeneous.unsqueeze(-1)
            * row_basis.view(1, 1, n_rows, 1, n_rows)
        ).reshape(outputs, examples, -1, n_rows)
        return cls((activations, gradients), layer=layer)

    @property
    def weight(self):
        if self._raw and not self._supports_factored_operations:
            return self._dense_block().weight
        if self.layer.__class__.__name__ == "EmbeddingLayer":
            if self._raw:
                from nngeometry.backend.torch_hooks.grads import FactoryMap

                grad = self.gy.new_zeros(
                    (*self.gy.shape[:2], self.layer.numel())
                )
                factory = FactoryMap[self.layer.__class__]
                for output_index in range(self.gy.size(0)):
                    factory.flat_grad(
                        grad[output_index],
                        self.mod,
                        self.layer,
                        self.x,
                        self.gy[output_index],
                    )
                grad = grad.reshape(*grad.shape[:2], *self.layer.weight.size)
            else:
                grad = torch.einsum(
                    "onsc,nsv->onvc", self.output_gradients, self.activations
                )
        else:
            activations = (
                self.activations[..., :-1]
                if self.layer.has_bias()
                else self.activations
            )
            grad = torch.einsum("onsc,nsa->onca", self.output_gradients, activations)
        return grad.reshape(*grad.shape[:2], *self.layer.weight.size)

    @property
    def bias(self):
        if not self.layer.has_bias():
            return None
        if self._raw and not self._supports_factored_operations:
            return self._dense_block().bias
        grad = torch.einsum(
            "onsc,ns->onc", self.output_gradients, self.activations[..., -1]
        )
        return grad.reshape(*grad.shape[:2], *self.layer.bias.size)

    def to_torch(self):
        if self._raw and not self._supports_factored_operations:
            return self._dense_block().to_torch()
        weight = self.weight
        weight = weight.reshape(*weight.shape[:2], -1)
        if not self.layer.has_bias():
            return weight
        bias = self.bias
        bias = bias.reshape(*bias.shape[:2], -1)
        return torch.cat([weight, bias], dim=-1)

    def to_tuple(self):
        if self._raw and not self._supports_factored_operations:
            return self._dense_block().to_tuple()
        return (self.weight, self.bias) if self.layer.has_bias() else (self.weight,)

    def jvp(self, vector_block):
        """Apply this factored Jacobian block to a parameter-vector block."""
        if self._raw and not self._supports_factored_operations:
            return self._dense_block().jvp(vector_block)
        if self.layer.__class__.__name__ == "EmbeddingLayer":
            if self.activations.ndim == 3:
                projected = torch.einsum(
                    "nsv,ve->nse", self.activations, vector_block.weight
                )
            else:
                projected = torch.nn.functional.embedding(
                    self.activations, vector_block.weight
                )
        else:
            weight = vector_block.weight.reshape(self.layer.weight.size[0], -1)
            if self.layer.has_bias():
                weight = torch.cat([weight, vector_block.bias.reshape(-1, 1)], dim=1)
            projected = torch.einsum("nsa,ca->nsc", self.activations, weight)
        return torch.einsum("onsc,nsc->on", self.output_gradients, projected)

    def vjp(self, vector):
        """Apply the transpose of this factored Jacobian block."""
        if self._raw and not self._supports_factored_operations:
            return self._dense_block().vjp(vector)
        weighted = torch.einsum(
            "on,onsc->nsc", vector.to_torch(), self.output_gradients
        )
        if self.layer.__class__.__name__ == "EmbeddingLayer":
            if self._raw:
                from nngeometry.backend.torch_hooks.grads import FactoryMap

                grad = weighted.new_zeros((self.x.size(0), self.layer.numel()))
                FactoryMap[self.layer.__class__].flat_grad(
                    grad, self.mod, self.layer, self.x, weighted
                )
                grad = grad.reshape(self.x.size(0), *self.layer.weight.size)
            else:
                grad = torch.einsum("nsc,nsv->nvc", weighted, self.activations)
            values = (grad.sum(dim=0).reshape(*self.layer.weight.size),)
        else:
            grad = torch.einsum("nsc,nsa->ca", weighted, self.activations)
            if self.layer.has_bias():
                values = (
                    grad[..., :-1].reshape(*self.layer.weight.size),
                    grad[..., -1].reshape(*self.layer.bias.size),
                )
            else:
                values = (grad.reshape(*self.layer.weight.size),)
        return PVectorBlock(values, self.layer)


class PFMapBlocks(PFMap, AdjointMixin):
    """Jacobian map stored as per-layer dense or factored blocks.

    Each layer may independently use a :class:`PFMapBlockDense` or
    :class:`PFMapBlockFactored` representation.
    """

    def __init__(self, layer_collection, data=None, generator=None, examples=None):
        self.generator = generator
        self.layer_collection = layer_collection
        if data is None:
            if generator is None:
                raise ValueError("One of generator or data must be provided")
            factors = generator.get_jacobian_factored(examples, layer_collection)
            module_map = (
                layer_collection.get_layerid_module_map(generator.model)
                if hasattr(generator, "model")
                else {}
            )
            data = {
                layer_id: (
                    PFMapBlockDense.from_tensor(factors[layer_id], layer)
                    if isinstance(factors[layer_id], torch.Tensor)
                    else self._make_factored_block(
                        factors[layer_id], layer, module_map.get(layer_id)
                    )
                )
                for layer_id, layer in layer_collection.layers.items()
            }
        else:
            data = {
                layer_id: (
                    block
                    if isinstance(block, (PFMapBlockDense, PFMapBlockFactored))
                    else PFMapBlockDense(block, layer_collection.layers[layer_id])
                )
                for layer_id, block in data.items()
            }
        if set(data) != set(layer_collection.layers):
            raise ValueError("Map blocks must contain every layer exactly once")
        if any(
            not isinstance(block, (PFMapBlockDense, PFMapBlockFactored))
            for block in data.values()
        ):
            raise TypeError("PFMapBlocks data must contain dense or factored blocks")
        self.data = data
        if data:
            first = next(iter(data.values()))
            if isinstance(first, PFMapBlockFactored) and first._raw:
                self._output_size, self._example_size = (
                    first.gy.size(0),
                    first.x.size(0),
                )
            else:
                self._output_size, self._example_size = first.to_torch().shape[:2]
        else:
            self._output_size = self._example_size = 0

    @staticmethod
    def _make_factored_block(factors, layer, mod):
        block = PFMapBlockFactored(factors, layer, mod=mod, raw=mod is not None)
        if block._raw and not block._supports_factored_operations:
            return block._dense_block()
        return block

    def size(self, dim=None):
        shape = torch.Size(
            (self._output_size, self._example_size, self.layer_collection.numel())
        )
        return shape if dim is None else shape[dim]

    def to_torch_layer(self, layer_id):
        return self.data[layer_id].to_tuple()

    def to_layer_block(self, layer_id):
        return self.data[layer_id]

    def iter_by_layer(self):
        for layer_id, layer in self.layer_collection.layers.items():
            yield layer_id, layer, self.to_layer_block(layer_id)

    def to_torch(self):
        if not self.data:
            return torch.empty(self.size(), device="cpu")
        parts = []
        for layer_id in self.layer_collection.layers:
            block = self.data[layer_id]
            parts.append(block.to_torch())
        return torch.cat(parts, dim=-1)

    def jvp(self, vector):
        result = None
        v_blocks = vector.to_dict()
        for layer_id, block in self.data.items():
            contribution = block.jvp(v_blocks[layer_id])
            result = contribution if result is None else result + contribution
        return FVector(vector_repr=result)

    def vjp(self, vector):
        result = {}
        for layer_id, block in self.data.items():
            result[layer_id] = block.vjp(vector)
        return PVector(self.layer_collection, dict_repr=result)

    def batched_jvp(self, pfmap):
        vectors = pfmap.to_torch().reshape(-1, pfmap.size(-1))
        results = [
            self.jvp(PVector(self.layer_collection, vector_repr=row)).to_torch()
            for row in vectors
        ]
        from nngeometry.object.fspace import FMatDense

        result = torch.stack(results, dim=-1).reshape(
            self.size(0), self.size(1), pfmap.size(0), pfmap.size(1)
        )
        return FMatDense(
            self.layer_collection, DummyGenerator(result.device), data=result
        )

    def batched_vjp(self, pfmap):
        other = pfmap.to_torch()
        if other.shape[:2] != self.size()[:2]:
            raise ValueError("PFMap leading dimensions must match the Jacobian")
        other = other.reshape(self.size(0) * self.size(1), -1)
        result = torch.stack(
            [
                self.vjp(
                    FVector(other[:, index].reshape(self.size(0), self.size(1)))
                ).to_torch()
                for index in range(other.size(1))
            ],
            dim=1,
        )
        from nngeometry.object.pspace import PMatDense

        return PMatDense(
            self.layer_collection, DummyGenerator(result.device), data=result
        )

    def __rmul__(self, scalar):
        return PFMapBlocks(
            self.layer_collection,
            generator=self.generator,
            data={
                layer_id: (
                    PFMapBlockFactored(
                        (
                            block.x,
                            scalar * block.gy,
                        )
                        if block._raw
                        else (block.activations, scalar * block.output_gradients),
                        block.layer,
                        mod=block.mod,
                        raw=block._raw,
                    )
                    if isinstance(block, PFMapBlockFactored)
                    else PFMapBlockDense(
                        tuple(scalar * part for part in block.to_tuple()), block.layer
                    )
                )
                for layer_id, block in self.data.items()
            },
        )

    def __mul__(self, scalar):
        return scalar * self

    def __truediv__(self, scalar):
        return (1.0 / scalar) * self

    def to(self, **kwargs):
        return PFMapBlocks(
            self.layer_collection,
            generator=self.generator,
            data={
                layer_id: (
                    PFMapBlockFactored(
                        (
                            block.x.to(device=kwargs["device"])
                            if block._raw and block.x.dtype
                            in (torch.int32, torch.int64)
                            and "device" in kwargs
                            else (
                                block.x
                                if block._raw
                                and block.x.dtype in (torch.int32, torch.int64)
                                else block.x.to(**kwargs)
                            )
                            if block._raw
                            else (
                                block.activations.to(device=kwargs["device"])
                                if block.layer.__class__.__name__ == "EmbeddingLayer"
                                and "device" in kwargs
                                else block.activations.to(**kwargs)
                            ),
                            block.gy.to(**kwargs)
                            if block._raw
                            else block.output_gradients.to(**kwargs),
                        ),
                        block.layer,
                        mod=block.mod,
                        raw=block._raw,
                    )
                    if isinstance(block, PFMapBlockFactored)
                    else PFMapBlockDense(
                        tuple(part.to(**kwargs) for part in block.to_tuple()),
                        block.layer,
                    )
                )
                for layer_id, block in self.data.items()
            },
        )

    @staticmethod
    def from_dict(layer_collection, generator, data_dict):
        return PFMapBlocks(layer_collection, generator=generator, data=data_dict)


class PFMapDense(PFMap, AdjointMixin):
    def __init__(self, layer_collection, generator=None, data=None, examples=None):
        self.generator = generator
        self.layer_collection = layer_collection
        if data is not None:
            self.data = data
        elif generator is None:
            raise Exception("One of generator or data should be not None")
        else:
            self.data = generator.get_jacobian(examples, layer_collection)

    def to_torch(self):
        return self.data

    def size(self, dim=None):
        if dim is None:
            return self.data.size()
        else:
            return self.data.size(dim)

    def jvp(self, v):
        v_flat = torch.mv(self.data.view(-1, self.data.size(-1)), v.to_torch())
        v_flat = v_flat.view(self.data.size(0), self.data.size(1))
        return FVector(vector_repr=v_flat)

    def vjp(self, v):
        v_flat = torch.mv(
            self.data.view(-1, self.data.size(-1)).t(),
            v.to_torch().view(-1),
        )
        return PVector(self.layer_collection, vector_repr=v_flat)

    def batched_jvp(self, pfmap):
        from nngeometry.object.fspace import FMatDense

        pfmap = pfmap.to_torch()
        gram = torch.mm(
            self.data.view(-1, self.data.size(-1)),
            pfmap.view(-1, pfmap.size(-1)).t(),
        )
        gram = gram.view(
            self.data.size(0), self.data.size(1), pfmap.size(0), pfmap.size(1)
        )
        return FMatDense(
            self.layer_collection,
            DummyGenerator(self.data.device),
            data=gram,
        )

    def batched_vjp(self, pfmap):
        from nngeometry.object.pspace import PMatDense

        pfmap = pfmap.to_torch()
        cov = torch.mm(
            self.data.view(-1, self.data.size(-1)).t(),
            pfmap.view(-1, pfmap.size(-1)),
        )
        return PMatDense(
            self.layer_collection,
            DummyGenerator(self.data.device),
            data=cov,
        )

    def __add__(self, other):
        return PFMapDense(
            layer_collection=self.layer_collection,
            generator=self.generator,
            data=self.data + other.data,
        )

    def __sub__(self, other):
        return PFMapDense(
            layer_collection=self.layer_collection,
            generator=self.generator,
            data=self.data - other.data,
        )

    def __rmul__(self, x):
        return PFMapDense(
            layer_collection=self.layer_collection,
            generator=self.generator,
            data=x * self.data,
        )

    def iter_by_layer(self):
        layer_collection = self.layer_collection
        for layer_id, layer in layer_collection.layers.items():
            yield layer_id, layer, self.to_layer_block(layer_id)

    def to_layer_block(self, layer_id):
        start = self.layer_collection.p_pos[layer_id]
        layer = self.layer_collection.layers[layer_id]
        return PFMapBlockDense.from_tensor(self.data, layer=layer, start=start)

    def to_torch_layer(self, layer_id):
        return self.to_layer_block(layer_id).to_tuple()

    def to_flat_dict(self):
        flat_dict = {}
        for layer_id, layer, block in self.iter_by_layer():
            flat_dict[layer_id + ".weight"] = block.weight.reshape(
                -1, *layer.weight.size
            )
            if layer.has_bias():
                flat_dict[layer_id + ".bias"] = block.bias.reshape(-1, *layer.bias.size)
        return flat_dict

    def to(self, **kwargs):
        return PFMapDense(
            layer_collection=self.layer_collection,
            generator=self.generator,
            data=self.data.to(**kwargs),
        )

    @staticmethod
    def from_dict(layer_collection, generator, data_dict):
        parts = []
        for layer_id in layer_collection.layers:
            block = data_dict[layer_id]
            if not isinstance(block, PFMapBlockDense):
                block = PFMapBlockDense(block, layer_collection.layers[layer_id])
            parts.append(block.to_torch())
        return PFMapDense(
            layer_collection,
            generator=generator,
            data=torch.cat(parts, dim=2),
        )


class PFMapImplicit(PFMap):
    def __init__(self, layer_collection, generator, data=None, examples=None):
        self.layer_collection = layer_collection
        self.generator = generator
        self.examples = examples
        assert data is None

    def jvp(self, v):
        return self.generator.implicit_Jv(v, self.examples, self.layer_collection)

    def batched_jvp(self, pfmap):
        raise NotImplementedError()


def random_pfmap(layer_collection, output_size, device=None, dtype=torch.float64):
    """
    Returns a random :class:`nngeometry.object.PFMapDense` object using
    the structure defined by the `layer_collection` parameter, with
    each components drawn from a normal distribution with mean 0 and standard
    deviation 1.

    :param layer_collection: The :class:`nngeometry.layercollection.LayerCollection`
    describing the structure of the random pvector
    :param output_size: a tuple (output_dim, n_examples)
    """

    vs = []
    for i in range(output_size[0] * output_size[1]):
        v = random_pvector(
            layer_collection=layer_collection, device=device, dtype=dtype
        )
        vs.append(v.to_torch())
    return PFMapDense(
        data=torch.stack(vs).view(
            output_size[0], output_size[1], layer_collection.numel()
        ),
        layer_collection=layer_collection,
    )
