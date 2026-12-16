from abc import ABC, abstractmethod

import torch

from nngeometry.backend.dummy import DummyGenerator
from nngeometry.layercollection import AbstractLayer
from nngeometry.object.vector import FVector, PVector, random_pvector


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


class PFMapBlock:
    """A PFMap block containing one layer's weight and bias components."""

    def __init__(self, data, layer):
        if not isinstance(layer, AbstractLayer):
            raise TypeError("layer must be an AbstractLayer instance")
        self.layer = layer

        if isinstance(data, PFMapBlock):
            self.weight = data.weight
            self.bias = data.bias
        elif isinstance(data, torch.Tensor):
            weight_size = layer.weight.numel()
            block_size = weight_size + (layer.bias.numel() if layer.has_bias() else 0)
            if data.shape[-1] != block_size:
                raise ValueError("Dense tensor width does not match layer parameters")
            leading_shape = data.shape[:-1]
            self.weight = data[..., :weight_size].reshape(
                *leading_shape, *layer.weight.size
            )
            self.bias = (
                data[..., weight_size:block_size].reshape(
                    *leading_shape, *layer.bias.size
                )
                if layer.has_bias()
                else None
            )
        elif isinstance(data, (tuple, list)):
            expected_parts = 2 if layer.has_bias() else 1
            if len(data) != expected_parts:
                raise ValueError(f"Expected {expected_parts} layer map components")
            self.weight = self._reshape_component(data[0], layer.weight.size)
            self.bias = (
                self._reshape_component(data[1], layer.bias.size)
                if layer.has_bias()
                else None
            )
        else:
            raise TypeError("data must be a tuple, list, tensor, or PFMapBlock")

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
        return cls(block_data, layer=layer)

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
        return PFMapBlock.from_tensor(self.data, layer=layer, start=start)

    def to_flat_dict(self):
        flat_dict = {}
        for layer_id, layer, block in self.iter_by_layer():
            flat_dict[layer_id + ".weight"] = block.weight.reshape(
                -1, *layer.weight.size
            )
            if layer.has_bias():
                flat_dict[layer_id + ".bias"] = block.bias.reshape(-1, *layer.bias.size)
        return flat_dict

    def from_dict(layer_collection, generator, data_dict):
        parts = []
        for k in layer_collection.layers.keys():
            d = data_dict[k]
            if not isinstance(d, PFMapBlock):
                d = PFMapBlock(d, layer=layer_collection.layers[k])
            parts.append(d.to_torch())

        dense_jacobian = torch.cat(parts, dim=2)
        return PFMapDense(
            generator=generator, data=dense_jacobian, layer_collection=layer_collection
        )

    def to(self, **kwargs):
        return PFMapDense(
            layer_collection=self.layer_collection,
            generator=self.generator,
            data=self.data.to(**kwargs),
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
