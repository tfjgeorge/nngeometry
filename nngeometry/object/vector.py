import torch

from ..layercollection import AbstractLayer, LayerCollection


def random_pvector_dict(layer_collection, device=None, dtype=None):
    """
    Returns a random :class:`nngeometry.object.PVector` object using
    the structure defined by the `layer_collection` parameter, with
    each components drawn from a normal distribution with mean 0 and standard
    deviation 1.

    The returned `PVector` will internally use a dict representation.

    :param layer_collection: The :class:`nngeometry.layercollection.LayerCollection`
    describing the structure of the random pvector
    """
    v_dict = dict()
    for layer_id, layer in layer_collection.layers.items():
        if layer.has_bias():
            v_dict[layer_id] = (
                torch.normal(0, 1, layer.weight.size, device=device, dtype=dtype),
                torch.normal(0, 1, layer.bias.size, device=device, dtype=dtype),
            )
        else:
            v_dict[layer_id] = (
                torch.normal(0, 1, layer.weight.size, device=device, dtype=dtype),
            )
    return PVector(layer_collection, dict_repr=v_dict)


def random_pvector(layer_collection, device=None, dtype=torch.float64):
    """
    Returns a random :class:`nngeometry.object.PVector` object using
    the structure defined by the `layer_collection` parameter, with
    each components drawn from a normal distribution with mean 0 and standard
    deviation 1.

    The returned `PVector` will internally use a flat representation.

    :param layer_collection: The :class:`nngeometry.layercollection.LayerCollection`
    describing the structure of the random pvector
    """
    n_parameters = layer_collection.numel()
    random_v_flat = torch.normal(0, 1, (n_parameters,), device=device, dtype=dtype)
    return PVector(layer_collection=layer_collection, vector_repr=random_v_flat)


class PVectorBlock:
    """A vector block containing the parameters associated with one layer."""

    def __init__(self, data, layer=None):
        if not isinstance(layer, AbstractLayer):
            raise TypeError("layer must be an AbstractLayer instance")
        self.layer = layer

        if isinstance(data, PVectorBlock):
            self.weight = data.weight
            self.bias = data.bias
        elif isinstance(data, (tuple, list)):
            expected_parts = 2 if layer.has_bias() else 1
            if len(data) != expected_parts:
                raise ValueError(f"Expected {expected_parts} layer vector components")
            self.weight = data[0]
            self.bias = data[1] if layer.has_bias() else None
        else:
            raise TypeError("data must be a tuple or PVectorBlock")

    @classmethod
    def from_tensor(cls, data, layer, start=0):
        if not isinstance(layer, AbstractLayer):
            raise TypeError("layer must be an AbstractLayer instance")
        if not isinstance(data, torch.Tensor):
            raise TypeError("data must be a tensor")
        weight_size = layer.weight.numel()
        block_size = weight_size + (layer.bias.numel() if layer.has_bias() else 0)

        leading_shape = data.shape[:-1]
        block_tuple = (
            data[..., start : start + weight_size].reshape(
                *leading_shape, *layer.weight.size
            ),
        )
        if layer.has_bias():
            block_tuple = (
                block_tuple[0],
                data[..., start + weight_size : start + block_size].reshape(
                    *leading_shape, *layer.bias.size
                ),
            )
        return PVectorBlock(block_tuple, layer=layer)

    @classmethod
    def from_tensor_homogeneous(cls, data, layer):
        """Construct from homogeneous layout used by KFAC operations."""
        if not isinstance(layer, AbstractLayer):
            raise TypeError("layer must be an AbstractLayer instance")
        if not isinstance(data, torch.Tensor):
            raise TypeError("data must be a tensor")
        weight_shape = layer.weight.size
        row_size = layer.weight.numel() // weight_shape[0]
        expected_width = row_size + (1 if layer.has_bias() else 0)
        if data.ndim != 2 or data.shape != (weight_shape[0], expected_width):
            raise ValueError("Homogeneous tensor shape does not match layer parameters")
        if layer.has_bias():
            block_tuple = (
                data[:, :-1].reshape(*layer.weight.size),
                data[:, -1].reshape(*layer.bias.size),
            )
        else:
            block_tuple = (data.reshape(*layer.weight.size),)
        return PVectorBlock(block_tuple, layer=layer)

    def to_tuple(self):
        return (self.weight, self.bias) if self.layer.has_bias() else (self.weight,)

    def to_torch(self):
        weight_shape = self.layer.weight.size
        parts = [self.weight.reshape(*self.weight.shape[: -len(weight_shape)], -1)]
        if self.layer.has_bias():
            bias_shape = self.layer.bias.size
            parts.append(self.bias.reshape(*self.bias.shape[: -len(bias_shape)], -1))
        return torch.cat(parts, dim=-1)

    def to_torch_homogeneous(self):
        """Return homogeneous layout used by KFAC operations."""
        weight = self.weight.reshape(self.weight.shape[0], -1)
        return (
            torch.cat([weight, self.bias.unsqueeze(1)], dim=1)
            if self.layer.has_bias()
            else weight
        )

    def nelement(self):
        return self.weight.numel() + (
            self.bias.numel() if self.layer.has_bias() else 0
        )

    def __len__(self):
        return 2 if self.layer.has_bias() else 1

    def __add__(self, other):
        weight = self.weight + other.weight
        if self.layer.has_bias():
            return PVectorBlock((weight, self.bias + other.bias), layer=self.layer)
        return PVectorBlock((weight,), layer=self.layer)

    def __sub__(self, other):
        weight = self.weight - other.weight
        if self.layer.has_bias():
            return PVectorBlock((weight, self.bias - other.bias), layer=self.layer)
        return PVectorBlock((weight,), layer=self.layer)

    def __iadd__(self, other):
        self.weight += other.weight
        if self.layer.has_bias():
            self.bias += other.bias
        return self

    def __isub__(self, other):
        self.weight -= other.weight
        if self.layer.has_bias():
            self.bias -= other.bias
        return self

    def __imul__(self, value):
        self.weight *= value
        if self.layer.has_bias():
            self.bias *= value
        return self

    def __rmul__(self, value):
        weight = value * self.weight
        if self.layer.has_bias():
            return PVectorBlock((weight, value * self.bias), layer=self.layer)
        return PVectorBlock((weight,), layer=self.layer)

    def __pow__(self, exponent):
        weight = self.weight**exponent
        if self.layer.has_bias():
            return PVectorBlock((weight, self.bias**exponent), layer=self.layer)
        return PVectorBlock((weight,), layer=self.layer)


def random_fvector(n_samples, n_output=1, device=None):
    random_v_flat = torch.normal(0, 1, (n_output, n_samples), device=device)
    return FVector(vector_repr=random_v_flat)


class PVector:
    """
    A vector in parameter space

    :param:
    """

    def __init__(self, layer_collection, vector_repr=None, dict_repr=None):
        self.layer_collection = layer_collection
        self.vector_repr = vector_repr
        self.dict_repr = (
            {
                layer_id: PVectorBlock(value, layer=layer_collection.layers[layer_id])
                for layer_id, value in dict_repr.items()
            }
            if dict_repr is not None
            else None
        )

    @staticmethod
    def from_model(model, layer_collection=None):
        """
        Creates a PVector using the current values of the given
        model
        """
        dict_repr = dict()
        if layer_collection is None:
            layer_collection = LayerCollection.from_model(model)
        l_to_m = layer_collection.get_layerid_module_map(model)
        for layer_id, layer in layer_collection.layers.items():
            mod = l_to_m[layer_id]
            if layer.has_bias():
                dict_repr[layer_id] = (mod.weight, mod.bias)
            else:
                dict_repr[layer_id] = (mod.weight,)
        return PVector(layer_collection, dict_repr=dict_repr)

    def copy_to_model(self, model):
        """
        Updates `model` parameter values with the current PVector

        Note. This is an inplace operation
        """
        dict_repr = self.to_dict()
        l_to_m = self.layer_collection.get_layerid_module_map(model)
        for layer_id, layer in self.layer_collection.layers.items():
            mod = l_to_m[layer_id]
            if layer.has_bias():
                mod.bias.data.copy_(dict_repr[layer_id].bias)
            mod.weight.data.copy_(dict_repr[layer_id].weight)

    def add_to_model(self, model):
        """
        Updates `model` parameter values by adding the current PVector

        Note. This is an inplace operation
        """
        dict_repr = self.to_dict()
        l_to_m = self.layer_collection.get_layerid_module_map(model)
        for layer_id, layer in self.layer_collection.layers.items():
            mod = l_to_m[layer_id]
            if layer.has_bias():
                mod.bias.data.add_(dict_repr[layer_id].bias)
            mod.weight.data.add_(dict_repr[layer_id].weight)

    @staticmethod
    def from_model_grad(model, layer_collection=None):
        """
        Creates a PVector using the current values of the `.grad`
        fields of parameters of the given model
        """
        dict_repr = dict()
        if layer_collection is None:
            layer_collection = LayerCollection.from_model(model)
        l_to_m = layer_collection.get_layerid_module_map(model)
        for layer_id, layer in layer_collection.layers.items():
            mod = l_to_m[layer_id]
            if layer.has_bias():
                dict_repr[layer_id] = (mod.weight.grad, mod.bias.grad)
            else:
                dict_repr[layer_id] = (mod.weight.grad,)
        return PVector(layer_collection, dict_repr=dict_repr)

    def clone(self):
        """
        Returns a clone of the current object
        """
        if self.dict_repr is not None:
            dict_clone = dict()
            for k, v in self.dict_repr.items():
                weight = v.weight.clone()
                data = (weight, v.bias.clone()) if v.layer.has_bias() else (weight,)
                dict_clone[k] = PVectorBlock(data, layer=v.layer)
            return PVector(self.layer_collection, dict_repr=dict_clone)
        if self.vector_repr is not None:
            return PVector(self.layer_collection, vector_repr=self.vector_repr.clone())

    def detach(self):
        """
        Detachs the current PVector from the computation graph
        """
        if self.dict_repr is not None:
            dict_detach = dict()
            for k, v in self.dict_repr.items():
                weight = v.weight.detach()
                data = (weight, v.bias.detach()) if v.layer.has_bias() else (weight,)
                dict_detach[k] = PVectorBlock(data, layer=v.layer)
            return PVector(self.layer_collection, dict_repr=dict_detach)
        if self.vector_repr is not None:
            return PVector(self.layer_collection, vector_repr=self.vector_repr.detach())

    def to_torch(self):
        """
        Returns a Pytorch 1d tensor of the flatten vector.

        .. warning::
            The ordering in which the parameters are
            flattened can seem to be arbitrary. It is in fact
            the same ordering as specified by the ``layercollection.LayerCollection``
            object.

        :return: a Pytorch Tensor
        """
        if self.vector_repr is not None:
            return self.vector_repr
        elif self.dict_repr is not None:
            return self._dict_to_flat()
        else:
            return NotImplementedError

    def to_dict(self):
        if self.dict_repr is not None:
            return self.dict_repr
        elif self.vector_repr is not None:
            return self._flat_to_dict()
        else:
            raise NotImplementedError

    def to_flat_dict(self):
        flat_dict = {}
        for layer_id, block in self.to_dict().items():
            flat_dict[layer_id + ".weight"] = block.weight
            if block.layer.has_bias():
                flat_dict[layer_id + ".bias"] = block.bias
        return flat_dict

    def _dict_to_flat(self):
        parts = []
        for layer_id, layer in self.layer_collection.layers.items():
            parts.append(self.dict_repr[layer_id].to_torch().view(-1))
        return torch.cat(parts)

    def _flat_to_dict(self):
        dict_repr = dict()
        for layer_id, layer in self.layer_collection.layers.items():
            start = self.layer_collection.p_pos[layer_id]
            w = self.vector_repr[start : start + layer.weight.numel()].view(
                *layer.weight.size
            )
            start += layer.weight.numel()
            if layer.has_bias():
                b = self.vector_repr[start : start + layer.bias.numel()].view(
                    *layer.bias.size
                )
                start += layer.bias.numel()
                dict_repr[layer_id] = PVectorBlock((w, b), layer=layer)
            else:
                dict_repr[layer_id] = PVectorBlock((w,), layer=layer)
        return dict_repr

    def to_layer_block(self, layer_id):
        return self.to_pvectorblock_layer(layer_id).to_tuple()

    def to_pvectorblock_layer(self, layer_id):
        if self.dict_repr is not None:
            return self.dict_repr[layer_id]

        return PVectorBlock.from_tensor(
            self.vector_repr,
            self.layer_collection.layers[layer_id],
            start=self.layer_collection.p_pos[layer_id],
        )

    def norm(self, p=2):
        """
        Computes the Lp norm of the PVector
        """
        if self.dict_repr is not None:
            sum_p = 0
            for l_id, layer in self.layer_collection.layers.items():
                sum_p += (self.dict_repr[l_id].weight ** p).sum()
                if layer.has_bias():
                    sum_p += (self.dict_repr[l_id].bias ** p).sum()
            return sum_p ** (1 / p)
        else:
            return torch.norm(self.vector_repr, p=p)

    def __rmul__(self, x):
        # TODO: test
        # scalar multiplication
        if self.dict_repr is not None:
            v_dict = dict()
            for l_id, block in self.dict_repr.items():
                v_dict[l_id] = x * block
            return PVector(self.layer_collection, dict_repr=v_dict)
        else:
            return PVector(self.layer_collection, vector_repr=x * self.vector_repr)

    def __add__(self, other):
        if self.dict_repr is not None and other.dict_repr is not None:
            v_dict = dict()
            for l_id, block in self.dict_repr.items():
                v_dict[l_id] = block + other.dict_repr[l_id]
            return PVector(self.layer_collection, dict_repr=v_dict)
        elif self.vector_repr is not None and other.vector_repr is not None:
            return PVector(
                self.layer_collection, vector_repr=self.vector_repr + other.vector_repr
            )
        else:
            return PVector(
                self.layer_collection,
                vector_repr=(self.to_torch() + other.to_torch()),
            )

    def __sub__(self, other):
        if self.dict_repr is not None and other.dict_repr is not None:
            v_dict = dict()
            for l_id, block in self.dict_repr.items():
                v_dict[l_id] = block - other.dict_repr[l_id]
            return PVector(self.layer_collection, dict_repr=v_dict)
        elif self.vector_repr is not None and other.vector_repr is not None:
            return PVector(
                self.layer_collection, vector_repr=self.vector_repr - other.vector_repr
            )
        else:
            return PVector(
                self.layer_collection,
                vector_repr=(self.to_torch() - other.to_torch()),
            )

    def __iadd__(self, other):
        if self.dict_repr is not None and other.dict_repr is not None:
            for l_id, block in self.dict_repr.items():
                self.dict_repr[l_id] += other.dict_repr[l_id]
            return self
        elif self.vector_repr is not None and other.vector_repr is not None:
            self.vector_repr += other.vector_repr
            return self
        else:
            raise NotImplementedError

    def __isub__(self, other):
        if self.dict_repr is not None and other.dict_repr is not None:
            for l_id, block in self.dict_repr.items():
                self.dict_repr[l_id] -= other.dict_repr[l_id]
            return self
        elif self.vector_repr is not None and other.vector_repr is not None:
            self.vector_repr -= other.vector_repr
            return self
        else:
            raise NotImplementedError

    def __imul__(self, other):
        if self.dict_repr is not None:
            for block in self.dict_repr.values():
                block *= other
            return self
        else:
            self.vector_repr *= other
            return self

    def __pow__(self, exp):
        if self.dict_repr is not None:
            v_dict = dict()
            for l_id, block in self.dict_repr.items():
                v_dict[l_id] = block**exp
            return PVector(self.layer_collection, dict_repr=v_dict)
        else:
            return PVector(self.layer_collection, vector_repr=self.vector_repr**exp)

    def dot(self, other):
        """
        Computes the dot product between `self` and `other`

        :param other: The other `PVector`
        """
        if self.vector_repr is not None or other.vector_repr is not None:
            return torch.dot(self.to_torch(), other.to_torch())
        else:
            dot_ = 0
            for l_id, layer in self.layer_collection.layers.items():
                block = self.dict_repr[l_id]
                other_block = other.dict_repr[l_id]
                if layer.has_bias():
                    dot_ += torch.sum(block.bias * other_block.bias)
                dot_ += torch.sum(block.weight * other_block.weight)
            return dot_

    def __matmul__(self, other):
        if isinstance(other, PVector):
            return self.dot(other)
        else:
            return NotImplemented

    def size(self):
        """
        The size of the PVector, or equivalently the number of
        parameters of the layer collection
        """
        return (self.layer_collection.numel(),)

    def nelement(self):
        """Return the number of elements in the tensors storing this vector."""
        if self.vector_repr is not None:
            return self.vector_repr.numel()
        if self.dict_repr is not None:
            return sum(
                block.weight.numel()
                + (block.bias.numel() if block.layer.has_bias() else 0)
                for block in self.dict_repr.values()
            )
        return 0


class FVector:
    """
    A vector in function space
    """

    def __init__(self, vector_repr=None):
        self.vector_repr = vector_repr

    def to_torch(self):
        return self.vector_repr

    def nelement(self):
        return self.vector_repr.numel()

    def __add__(self, other):
        return FVector(self.vector_repr + other.vector_repr)

    def __sub__(self, other):
        return FVector(self.vector_repr - other.vector_repr)

    def __rmul__(self, other):
        return FVector(other * self.vector_repr)
