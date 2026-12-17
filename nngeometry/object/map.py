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


class PFMapDenseBlock:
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


# Kept as an alias for callers that used the original per-layer dense block name.
PFMapBlock = PFMapDenseBlock


class PFMapFactoredBlock:
    """Layer Jacobian block stored as aligned activations and output gradients.

    ``activations`` has shape ``(examples, locations, input_features)`` and
    ``output_gradients`` has shape ``(outputs, examples, locations,
    output_features)``. Biased layers append a homogeneous column of ones to
    activations. Convolution locations use the row-major order of ``unfold``
    and match the flattened spatial dimensions of output gradients. Embeddings
    use one-hot activations over vocabulary entries; their parameter matrix is
    transposed relative to the other supported layer types.
    """

    def __init__(self, data, layer):
        if not isinstance(layer, AbstractLayer):
            raise TypeError("layer must be an AbstractLayer instance")
        if len(data) != 2:
            raise ValueError("Factored layer map requires activations and gradients")
        self.layer = layer
        self.activations, self.output_gradients = data
        if self.activations.ndim != 3 or self.output_gradients.ndim != 4:
            raise ValueError("Factored data must have shapes (N,S,A) and (O,N,S,C)")
        if self.output_gradients.shape[1:3] != self.activations.shape[:2]:
            raise ValueError("Activations and output gradients are not aligned")
        if self.layer.__class__.__name__ == "EmbeddingLayer":
            expected_activation_features = layer.num_embeddings
            expected_output_features = layer.embedding_dim
        else:
            expected_activation_features = layer.weight.numel() // layer.weight.size[0]
            expected_activation_features += int(layer.has_bias())
            expected_output_features = layer.weight.size[0]
        if self.activations.size(-1) != expected_activation_features:
            raise ValueError("Activation feature dimension does not match the layer")
        if self.output_gradients.size(-1) != expected_output_features:
            raise ValueError(
                "Output-gradient feature dimension does not match the layer"
            )

    def to_torch(self):
        grad = torch.einsum(
            "onsc,nsa->onca", self.output_gradients, self.activations
        )
        if self.layer.__class__.__name__ == "EmbeddingLayer":
            grad = grad.permute(0, 1, 3, 2)
            return grad.reshape(*grad.shape[:2], -1)
        if self.layer.has_bias():
            weight = grad[..., :-1].reshape(*grad.shape[:2], -1)
            bias = grad[..., -1].reshape(*grad.shape[:2], -1)
            return torch.cat([weight, bias], dim=-1)
        return grad.reshape(*grad.shape[:2], -1)

    def to_tuple(self):
        flat = self.to_torch()
        return PFMapDenseBlock.from_tensor(flat, self.layer).to_tuple()

    @property
    def weight(self):
        return self.to_tuple()[0]

    @property
    def bias(self):
        return self.to_tuple()[1] if self.layer.has_bias() else None

    def mapTMmap(self, pblock, reduction="sum"):
        outputs, examples = self.output_gradients.shape[:2]
        quadratic = []
        for output_index in range(outputs):
            per_example = []
            for example_index in range(examples):
                grad = torch.einsum(
                    "sc,sa->ca",
                    self.output_gradients[output_index, example_index],
                    self.activations[example_index],
                )
                if self.layer.__class__.__name__ == "EmbeddingLayer":
                    values = (
                        grad.transpose(0, 1).reshape(*self.layer.weight.size),
                    )
                elif self.layer.has_bias():
                    values = (
                        grad[..., :-1].reshape(*self.layer.weight.size),
                        grad[..., -1].reshape(*self.layer.bias.size),
                    )
                else:
                    values = (grad.reshape(*self.layer.weight.size),)
                per_example.append(
                    pblock.vTMv(PVectorBlock(values, layer=self.layer))
                )
            quadratic.append(torch.stack(per_example))
        quadratic = torch.stack(quadratic)
        if reduction == "sum":
            return quadratic.sum(dim=0)
        if reduction == "diag":
            return quadratic
        raise NotImplementedError

    def mv_map(self, pblock):
        outputs, examples = self.output_gradients.shape[:2]
        if self.layer.__class__.__name__ == "EmbeddingLayer":
            dense_block = self.to_torch().reshape(outputs * examples, -1)
            transformed = []
            for output_index in range(outputs):
                rows = []
                for example_index in range(examples):
                    vector = PVectorBlock(
                        (
                            dense_block[
                                output_index * examples + example_index
                            ].reshape(*self.layer.weight.size),
                        ),
                        self.layer,
                    )
                    rows.append(pblock.mv(vector).to_torch())
                transformed.append(torch.stack(rows))
            return PFMapDenseBlock.from_tensor(
                torch.stack(transformed), self.layer
            )

        # Multiplication by a parameter block generally destroys the separable
        # activation-gradient form; materialize only this layer's block.
        dense_block = self.to_torch().reshape(outputs * examples, -1)
        transformed = torch.stack(
            [
                pblock.mv(PVectorBlock.from_tensor(row, self.layer)).to_torch()
                for row in dense_block
            ]
        ).reshape(outputs, examples, -1)
        return PFMapDenseBlock.from_tensor(transformed, self.layer)


class PFMapBlocks(PFMap, AdjointMixin):
    """A per-layer collection of dense or factored PFMap blocks."""

    def __init__(self, layer_collection, data):
        self.layer_collection = layer_collection
        if set(data) != set(layer_collection.layers):
            raise ValueError("Map blocks must contain every layer exactly once")
        self.data = {
            layer_id: (
                block
                if isinstance(block, (PFMapDenseBlock, PFMapFactoredBlock))
                else PFMapDenseBlock(block, layer=layer_collection.layers[layer_id])
            )
            for layer_id, block in data.items()
        }

    def to_torch(self):
        parts = []
        for layer_id in self.layer_collection.layers:
            block = self.data[layer_id]
            parts.append(block.to_torch())
        return torch.cat(parts, dim=-1)

    def size(self, dim=None):
        size = self.to_torch().size()
        return size if dim is None else size[dim]

    def iter_by_layer(self):
        for layer_id, layer in self.layer_collection.layers.items():
            yield layer_id, layer, self.data[layer_id]

    def to_layer_block(self, layer_id):
        return self.data[layer_id]

    def to_torch_layer(self, layer_id):
        return self.data[layer_id].to_tuple()

    def jvp(self, vector):
        result = None
        v_blocks = vector.to_dict()
        for layer_id, block in self.data.items():
            if isinstance(block, PFMapFactoredBlock):
                projected = PFMapFactored._project_factor(block, v_blocks[layer_id])
                contribution = torch.einsum(
                    "onsc,nsc->on", block.output_gradients, projected
                )
            else:
                dense = block.to_torch()
                contribution = torch.mv(
                    dense.reshape(-1, dense.size(-1)),
                    v_blocks[layer_id].to_torch().reshape(-1),
                ).reshape(self.size(0), self.size(1))
            result = contribution if result is None else result + contribution
        return FVector(vector_repr=result)

    def vjp(self, vector):
        result = {}
        for layer_id, layer, block in self.iter_by_layer():
            if isinstance(block, PFMapFactoredBlock):
                weighted = torch.einsum(
                    "on,onsc->nsc", vector.to_torch(), block.output_gradients
                )
                grad = torch.einsum("nsc,nsa->ca", weighted, block.activations)
                if layer.__class__.__name__ == "EmbeddingLayer":
                    values = (grad.transpose(0, 1).reshape(*layer.weight.size),)
                elif layer.has_bias():
                    values = (
                        grad[..., :-1].reshape(*layer.weight.size),
                        grad[..., -1].reshape(*layer.bias.size),
                    )
                else:
                    values = (grad.reshape(*layer.weight.size),)
                result[layer_id] = PVectorBlock(values, layer)
            else:
                dense = block.to_torch()
                flat = torch.mv(
                    dense.reshape(-1, dense.size(-1)).t(),
                    vector.to_torch().reshape(-1),
                )
                result[layer_id] = PVectorBlock.from_tensor(flat, layer)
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
        maps = pfmap.to_torch().reshape(-1, pfmap.size(-1))
        result = torch.stack(
            [
                self.vjp(FVector(row.reshape(self.size(0), self.size(1)))).to_torch()
                for row in maps
            ],
            dim=1,
        )
        from nngeometry.object.pspace import PMatDense

        return PMatDense(
            self.layer_collection, DummyGenerator(result.device), data=result
        )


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
        return PFMapDenseBlock.from_tensor(self.data, layer=layer, start=start)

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
            if not isinstance(block, PFMapDenseBlock):
                block = PFMapDenseBlock(block, layer_collection.layers[layer_id])
            parts.append(block.to_torch())
        return PFMapDense(
            layer_collection,
            generator=generator,
            data=torch.cat(parts, dim=2),
        )


class PFMapFactored(PFMap, AdjointMixin):
    """Jacobian map stored as per-layer activation/output-gradient factors."""

    def __init__(self, layer_collection, generator=None, data=None, examples=None):
        self.generator = generator
        self.layer_collection = layer_collection
        if data is not None:
            self.data = {
                layer_id: (
                    block
                    if isinstance(block, PFMapFactoredBlock)
                    else PFMapFactoredBlock(block, layer_collection.layers[layer_id])
                )
                for layer_id, block in data.items()
            }
        elif generator is None:
            raise ValueError("One of generator or data must be provided")
        else:
            factors = generator.get_jacobian_factored(examples, layer_collection)
            self.data = {
                layer_id: PFMapFactoredBlock(factors[layer_id], layer)
                for layer_id, layer in layer_collection.layers.items()
            }
        if set(self.data) != set(layer_collection.layers):
            raise ValueError("Factored map data must contain every layer exactly once")
        if self.data and any(
            not isinstance(block, PFMapFactoredBlock) for block in self.data.values()
        ):
            raise TypeError("PFMapFactored data must contain PFMapFactoredBlock values")
        if self.data:
            first = next(iter(self.data.values()))
            self._output_size = first.output_gradients.size(0)
            self._example_size = first.output_gradients.size(1)
        else:
            self._output_size = self._example_size = 0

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

    def to_flat_dict(self):
        flat = {}
        for layer_id, layer, _ in self.iter_by_layer():
            dense_block = self.to_layer_block(layer_id)
            flat[layer_id + ".weight"] = dense_block.weight.reshape(
                -1, *layer.weight.size
            )
            if layer.has_bias():
                flat[layer_id + ".bias"] = dense_block.bias.reshape(
                    -1, *layer.bias.size
                )
        return flat

    def to_torch(self):
        if not self.data:
            return torch.empty(self.size(), device="cpu")
        parts = []
        for layer_id in self.layer_collection.layers:
            block = self.data[layer_id]
            parts.append(block.to_torch())
        return torch.cat(parts, dim=-1)

    @staticmethod
    def _project_factor(block, vector_block):
        layer = block.layer
        activations = block.activations
        if layer.__class__.__name__ == "EmbeddingLayer":
            return torch.einsum("nsv,ve->nse", activations, vector_block.weight)
        weight = vector_block.weight.reshape(layer.weight.size[0], -1)
        if layer.has_bias():
            weight = torch.cat([weight, vector_block.bias.reshape(-1, 1)], dim=1)
        return torch.einsum("nsa,ca->nsc", activations, weight)

    def jvp(self, v):
        result = None
        v_blocks = v.to_dict()
        for layer_id, block in self.data.items():
            projected = self._project_factor(block, v_blocks[layer_id])
            contribution = torch.einsum(
                "onsc,nsc->on", block.output_gradients, projected
            )
            result = contribution if result is None else result + contribution
        if result is None:
            result = torch.zeros(self.size()[:2])
        return FVector(vector_repr=result)

    def vjp(self, v):
        output_values = v.to_torch()
        result = {}
        for layer_id, block in self.data.items():
            weighted_gradients = torch.einsum(
                "on,onsc->nsc", output_values, block.output_gradients
            )
            parameter_matrix = torch.einsum(
                "nsc,nsa->ca", weighted_gradients, block.activations
            )
            layer = block.layer
            if layer.__class__.__name__ == "EmbeddingLayer":
                weight = parameter_matrix.transpose(0, 1).reshape(*layer.weight.size)
                result[layer_id] = (weight,)
                continue
            if layer.has_bias():
                weight = parameter_matrix[:, :-1].reshape(*layer.weight.size)
                bias = parameter_matrix[:, -1].reshape(*layer.bias.size)
                result[layer_id] = (weight, bias)
            else:
                result[layer_id] = (parameter_matrix.reshape(*layer.weight.size),)
        return PVector(self.layer_collection, dict_repr=result)

    def batched_jvp(self, pfmap):
        vectors = []
        for i in range(pfmap.size(0)):
            for j in range(pfmap.size(1)):
                blocks = {}
                for layer_id, layer in self.layer_collection.layers.items():
                    map_block = pfmap.to_layer_block(layer_id)
                    blocks[layer_id] = PVectorBlock(
                        tuple(part[i, j] for part in map_block.to_tuple()), layer
                    )
                vectors.append(PVector(self.layer_collection, dict_repr=blocks))
        result = torch.stack(
            [
                self.jvp(vector).to_torch() for vector in vectors
            ],
            dim=-1,
        ).reshape(self.size(0), self.size(1), pfmap.size(0), pfmap.size(1))
        from nngeometry.object.fspace import FMatDense

        device = (
            next(iter(self.data.values())).activations.device
            if self.data
            else result.device
        )
        return FMatDense(self.layer_collection, DummyGenerator(device), data=result)

    def batched_vjp(self, pfmap):
        from nngeometry.object.pspace import PMatDense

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
        return PMatDense(
            self.layer_collection, DummyGenerator(other.device), data=result
        )

    def __rmul__(self, scalar):
        return PFMapFactored(
            self.layer_collection,
            generator=self.generator,
            data={
                layer_id: PFMapFactoredBlock(
                    (
                        block.activations,
                        scalar * block.output_gradients,
                    ),
                    block.layer,
                )
                for layer_id, block in self.data.items()
            },
        )

    def __mul__(self, scalar):
        return scalar * self

    def __truediv__(self, scalar):
        return (1.0 / scalar) * self

    def __add__(self, other):
        if isinstance(other, PFMapFactored):
            if self.size()[:2] != other.size()[:2]:
                raise ValueError("Factored maps must have matching output dimensions")
            if self.layer_collection is not other.layer_collection:
                raise ValueError("Factored maps must share a layer collection")
            blocks = {}
            for layer_id, block in self.data.items():
                other_block = other.data[layer_id]
                if torch.equal(block.activations, other_block.activations):
                    blocks[layer_id] = PFMapFactoredBlock(
                        (
                            block.activations,
                            block.output_gradients + other_block.output_gradients,
                        ),
                        block.layer,
                    )
                else:
                    blocks[layer_id] = PFMapDenseBlock.from_tensor(
                        block.to_torch() + other_block.to_torch(), block.layer
                    )
            return PFMapBlocks(self.layer_collection, blocks)
        if isinstance(other, PFMap):
            return PFMapDense(
                self.layer_collection,
                generator=self.generator,
                data=self.to_torch() + other.to_torch(),
            )
        return PFMapDense(
            self.layer_collection,
            generator=self.generator,
            data=self.to_torch() + other.to_torch(),
        )

    def __radd__(self, other):
        if isinstance(other, (int, float)) and other == 0:
            return self
        return self + other

    def __sub__(self, other):
        if isinstance(other, PFMapFactored):
            if self.size()[:2] != other.size()[:2]:
                raise ValueError("Factored maps must have matching output dimensions")
            if self.layer_collection is not other.layer_collection:
                raise ValueError("Factored maps must share a layer collection")
            blocks = {
                layer_id: PFMapDenseBlock.from_tensor(
                    block.to_torch() - other.data[layer_id].to_torch(), block.layer
                )
                for layer_id, block in self.data.items()
            }
            return PFMapBlocks(self.layer_collection, blocks)
        return PFMapDense(
            self.layer_collection,
            generator=self.generator,
            data=self.to_torch() - other.to_torch(),
        )

    def to(self, **kwargs):
        return PFMapFactored(
            self.layer_collection,
            self.generator,
            {
                layer_id: PFMapFactoredBlock(
                    (
                        block.activations.to(**kwargs),
                        block.output_gradients.to(**kwargs),
                    ),
                    block.layer,
                )
                for layer_id, block in self.data.items()
            },
        )

    @staticmethod
    def from_dict(layer_collection, generator, data_dict):
        return PFMapFactored(layer_collection, generator=generator, data=data_dict)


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
