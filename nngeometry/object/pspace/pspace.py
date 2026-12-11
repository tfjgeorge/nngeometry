import math
import warnings
from abc import ABC, abstractmethod
from collections import OrderedDict, defaultdict

import torch

from nngeometry.backend import DummyGenerator
from nngeometry.layercollection import (
    Conv1dLayer,
    Conv2dLayer,
    EmbeddingLayer,
    LayerCollection,
    LinearLayer,
)
from nngeometry.object.map import PFMap, PFMapAdjoint, PFMapDense
from nngeometry.object.pspace.pblocks import (
    PBlock,
    PBlockDense,
    PBlockEKFAC,
    PBlockKFAC,
)
from nngeometry.object.vector import PVector
from nngeometry.solve import cg


class PMatAbstract(ABC):
    """
    A :math:`d \\times d` matrix in parameter space. This abstract class
    defines common methods used in concrete representations.

    :param generator: The generator
    :type generator: :class:`nngeometry.generator.jacobian.Jacobian`
    :param data: if None, it requires examples to be different from None, and
        it uses the generator to populate the matrix data
    :param examples: if data is None, it uses these examples to populate the
        matrix using the generator. `examples` is either a Dataloader, or a
        single mini-batch of (inputs, targets) from a Dataloader

    Note:
        Either `data` or `examples` has to be different from None, and both
        cannot be not None at the same time.
    """

    @abstractmethod
    def __init__(self, layer_collection, generator, data=None, examples=None, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def to_torch(self):
        raise NotImplementedError

    @abstractmethod
    def trace(self):
        raise NotImplementedError

    def frobenius_norm(self):
        warnings.warn(
            """Use norm(ord="fro") instead""", DeprecationWarning, stacklevel=2
        )
        return self.norm(ord="fro")

    @abstractmethod
    def norm(self, ord=None):  # noqa: A002
        raise NotImplementedError

    @abstractmethod
    def mv(self, v):
        raise NotImplementedError

    def mmap(self, pfmap):
        """
        Performs multiplication between PMat and PFMap

        :param pfmap: the PFMap to multiply
        :type pfmap: :class:`.object.map.PFMap`
        """
        J_dense = pfmap.to_torch()
        sJ = J_dense.size()
        J_dense = J_dense.view(sJ[0] * sJ[1], sJ[2])

        mvs = []
        for i in range(J_dense.size(0)):
            v = PVector(
                layer_collection=pfmap.layer_collection,
                vector_repr=J_dense[i, :],
            )
            mvs.append(self.mv(v).to_torch())
        return PFMapDense(
            generator=self.generator,
            data=torch.stack(mvs).view(*sJ),
            layer_collection=pfmap.layer_collection,
        )

    def __matmul__(self, other):
        if isinstance(other, PVector):
            return self.mv(other)
        elif isinstance(other, PFMapAdjoint):
            return self.mmap(other.adjoint()).adjoint()
        else:
            return NotImplemented

    @abstractmethod
    def get_device(self):
        raise NotImplementedError

    @abstractmethod
    def vTMv(self, v):
        """
        Computes the quadratic form defined by M in v,
        namely the product :math:`v^\\top M v`

        :param v: vector :math:`v`
        :type v: :class:`.object.vector.PVector`
        """
        raise NotImplementedError

    def mapTMmap(self, pfmap, reduction="sum"):
        """
        Performs batched vTMv for each PVector v in a PFMap

        :param pfmap: the PFMap to multiply
        :type pfmap: :class:`.object.map.PFMap`
        :param reduction: one of ["sum", "diag"]
        :type reduction: str
        """
        sJ = pfmap.size()
        J_dense = pfmap.to_torch().view(sJ[0] * sJ[1], sJ[2])

        norm2 = []
        for i in range(J_dense.size(0)):
            v = PVector(
                layer_collection=pfmap.layer_collection,
                vector_repr=J_dense[i, :],
            )
            norm2.append(self.vTMv(v))
        norm2 = torch.stack(norm2).view(*sJ[:-1])
        if reduction == "sum":
            return norm2.sum(dim=0)
        elif reduction == "diag":
            return norm2
        else:
            raise NotImplementedError

    @abstractmethod
    def solvePVec(self, x, regul, solve, **kwargs):
        raise NotImplementedError

    def solvePFMap(self, x, regul, solve, **kwargs):
        J_dense = x.to_torch()
        sJ = J_dense.size()
        J_dense = J_dense.view(sJ[0] * sJ[1], sJ[2])

        vs_solve = []
        for i in range(J_dense.size(0)):
            v = PVector(
                layer_collection=x.layer_collection,
                vector_repr=J_dense[i, :],
            )
            v_solve = self.solvePVec(v, regul=regul, solve=solve, **kwargs)
            vs_solve.append(v_solve.to_torch())
        return PFMapDense(
            generator=self.generator,
            data=torch.stack(vs_solve).view(*sJ),
            layer_collection=x.layer_collection,
        )

    def solve(self, x, regul, solve="default", **kwargs):
        """
        Solves Fx = b in x

        :param regul: regularization, depending of the type of solve (e.g. Tikhonov damping,
            or high-pass filter)
        :type regul: float
        :param b: b
        :type b: PVector or PFMap
        :param solve: solve implementation, this is dependent on the PMat representation
        """
        if isinstance(x, PVector):
            return self.solvePVec(x, regul=regul, solve=solve, **kwargs)
        elif isinstance(x, PFMap):
            return self.solvePFMap(x, regul=regul, solve=solve, **kwargs)
        else:
            raise NotImplementedError("`x` should be an instance of PVector or PFMap")

    @abstractmethod
    def get_diag(self):
        """
        Computes and returns the diagonal elements of this matrix.

        :return: a PyTorch Tensor
        """
        raise NotImplementedError

    def inverse(self, regul=1e-8):
        if hasattr(self, "inv"):
            warnings.warn("""Use inv() instead""", DeprecationWarning, stacklevel=2)
            return self.inv(regul)
        else:
            raise NotImplementedError

    def size(self, dim=None):
        """
        Size of the matrix as a tuple, regardless of the actual size in memory.

        :param dim: dimension
        :type dim: int or None

        >>> M.size()
        (1254, 1254)
        >>> M.size(0)
        1254
        """
        # TODO: test
        s = self.layer_collection.numel()
        if dim == 0 or dim == 1:
            return s
        elif dim is None:
            return (s, s)
        else:
            raise IndexError

    def _check_data_examples(self, data, examples):
        """
        Either data or examples has to be not None in order
        to populate the matrix. If both are not None, then
        it is ambiguous, then the following test will fail
        """
        assert (data is not None) ^ (examples is not None)

    def __getstate__(self):
        return {
            "layer_collection": self.layer_collection,
            "data": self.data,
            "device": self.get_device(),
        }

    def __setstate__(self, state_dict):
        self.data = state_dict["data"]
        self.layer_collection = state_dict["layer_collection"]
        self.generator = DummyGenerator(state_dict["device"])


class PMatDense(PMatAbstract):
    def __init__(self, layer_collection, generator, data=None, examples=None, **kwargs):
        self._check_data_examples(data, examples)

        self.layer_collection = layer_collection
        self.generator = generator
        if data is not None:
            self.data = data
        else:
            self.data = generator.get_covariance_matrix(
                examples, layer_collection=layer_collection
            )

    def compute_eigendecomposition(self, impl="eigh"):
        if impl == "eigh":
            self.evals, self.evecs = torch.linalg.eigh(self.data)
        elif impl == "svd":
            _, self.evals, self.evecs = torch.svd(self.data, some=False)
        else:
            raise NotImplementedError

    def solvePVec(self, x, regul=1e-8, solve="solve"):
        """
        solves v = Ax in x
        """
        # TODO: test
        if solve in ["default", "solve"]:
            # TODO: reuse LU decomposition once it is computed
            inv_v = self._solve_cached(x.to_torch().view(1, -1), regul=regul)
            return PVector(x.layer_collection, vector_repr=inv_v[0, :])
        elif solve == "eigendecomposition":
            v_eigenbasis = self.project_to_diag(x)
            inv_v_eigenbasis = v_eigenbasis / (self.evals + regul)
            return self.project_from_diag(inv_v_eigenbasis)
        else:
            raise NotImplementedError

    def solvePFMap(self, x, regul=1e-8, solve="solve"):
        """
        solves J = AX in X
        """
        if solve in ["default", "solve"]:
            J_torch = x.to_torch()
            sJ = J_torch.size()
            inv_v = self._solve_cached(J_torch.view(-1, sJ[-1]), regul=regul)
            return PFMapDense(
                generator=self.generator,
                data=inv_v.reshape(*sJ),
                layer_collection=self.layer_collection,
            )
        else:
            raise NotImplementedError

    def _solve_cached(self, x, regul):
        try:  # check for cache
            assert self._ldl_regul == regul
            LD, pivots = self._ldl_factors
        except (
            AttributeError,
            AssertionError,
        ):  # ldl decomposition is not currently cached for regul value
            LD, pivots = torch.linalg.ldl_factor(
                self.data + regul * torch.eye(self.size(0), device=self.get_device()),
            )
            self._ldl_regul = regul
            self._ldl_factors = (LD, pivots)
        return torch.linalg.ldl_solve(LD, pivots, x.t()).t()

    def inv(self, regul=1e-8):
        inv_tensor = torch.linalg.inv(
            self.data + regul * torch.eye(self.size(0), device=self.get_device())
        )
        return PMatDense(
            generator=self.generator,
            data=inv_tensor,
            layer_collection=self.layer_collection,
        )

    def get_device(self):
        return self.data.device

    def mv(self, v):
        v_flat = torch.mv(self.data, v.to_torch())
        return PVector(v.layer_collection, vector_repr=v_flat)

    def vTMv(self, v):
        v_flat = v.to_torch()
        return torch.dot(v_flat, torch.mv(self.data, v_flat))

    def norm(self, ord=None):
        return torch.linalg.norm(self.data, ord=ord)

    def project_to_diag(self, v):
        # TODO: test
        return torch.mv(self.evecs.t(), v.to_torch())

    def project_from_diag(self, v):
        # TODO: test
        return PVector(
            layer_collection=self.layer_collection,
            vector_repr=torch.mv(self.evecs, v),
        )

    def get_eigendecomposition(self):
        # TODO: test
        return self.evals, self.evecs

    def trace(self):
        return torch.trace(self.data)

    def to_torch(self):
        return self.data

    def get_diag(self):
        return torch.diag(self.data)

    def __add__(self, other):
        sum_data = self.data + other.data
        return PMatDense(
            generator=self.generator,
            data=sum_data,
            layer_collection=self.layer_collection,
        )

    def __sub__(self, other):
        sub_data = self.data - other.data
        return PMatDense(
            generator=self.generator,
            data=sub_data,
            layer_collection=self.layer_collection,
        )

    def __rmul__(self, x):
        return PMatDense(
            generator=self.generator,
            data=x * self.data,
            layer_collection=self.layer_collection,
        )

    def mm(self, other):
        """
        Matrix-matrix product where `other` is another
        instance of PMatDense

        :param other: Other FIM matrix
        :type other: :class:`nngeometry.object.PMatDense`

        :return: The matrix-matrix product
        :rtype: :class:`nngeometry.object.PMatDense`
        """
        return PMatDense(
            generator=self.generator,
            data=torch.mm(self.data, other.data),
            layer_collection=self.layer_collection,
        )


class PMatDiag(PMatAbstract):
    def __init__(self, layer_collection, generator, data=None, examples=None, **kwargs):
        self._check_data_examples(data, examples)

        self.layer_collection = layer_collection
        self.generator = generator
        if data is not None:
            self.data = data
        else:
            self.data = generator.get_covariance_diag(
                examples, layer_collection=layer_collection
            )

    def inv(self, regul=1e-8):
        inv_tensor = 1.0 / (self.data + regul)
        return PMatDiag(
            generator=self.generator,
            data=inv_tensor,
            layer_collection=self.layer_collection,
        )

    def get_device(self):
        return self.data.device

    def mv(self, v):
        v_flat = v.to_torch() * self.data
        return PVector(v.layer_collection, vector_repr=v_flat)

    def trace(self):
        return self.data.sum()

    def vTMv(self, v):
        v_flat = v.to_torch()
        return torch.dot(v_flat, self.data * v_flat)

    def norm(self, ord=None):
        if ord is None or ord == "fro":
            return torch.sum(self.data**2) ** 0.5
        elif ord == 2:
            return torch.max(torch.abs(self.data))
        elif ord == -2:
            return torch.min(torch.abs(self.data))
        else:
            raise RuntimeError(f"ord {ord} not supported")

    def to_torch(self):
        return torch.diag(self.data)

    def get_diag(self):
        return self.data

    def solvePVec(self, x, regul=1e-8, solve="default"):
        """
        solves v = Ax in x
        """
        # TODO: test
        if solve != "default":
            raise NotImplementedError
        solution = x.to_torch() / (self.data + regul)
        return PVector(layer_collection=x.layer_collection, vector_repr=solution)

    def __add__(self, other):
        sum_diags = self.data + other.data
        return PMatDiag(
            generator=self.generator,
            data=sum_diags,
            layer_collection=self.layer_collection,
        )

    def __sub__(self, other):
        sub_diags = self.data - other.data
        return PMatDiag(
            generator=self.generator,
            data=sub_diags,
            layer_collection=self.layer_collection,
        )

    def __rmul__(self, x):
        return PMatDiag(
            generator=self.generator,
            data=x * self.data,
            layer_collection=self.layer_collection,
        )

    def mm(self, other):
        """
        Matrix-matrix product where `other` is another
        instance of PMatDiag

        :param other: Other FIM matrix
        :type other: :class:`nngeometry.object.PMatDiag`

        :return: The matrix-matrix product
        :rtype: :class:`nngeometry.object.PMatDiag`
        """
        return PMatDiag(
            generator=self.generator,
            data=self.data * other.data,
            layer_collection=self.layer_collection,
        )


class PMatBlockDiag(PMatAbstract):
    def __init__(self, layer_collection, generator, data=None, examples=None, **kwargs):
        self._check_data_examples(data, examples)

        self.layer_collection = layer_collection
        self.generator = generator
        if data is not None:
            self.data = data
        else:
            self.data = generator.get_covariance_layer_blocks(
                examples, layer_collection=layer_collection
            )

    def trace(self):
        # TODO test
        return sum([torch.trace(b) for b in self.data.values()])

    def get_device(self):
        return next(iter(self.data.values())).device

    def get_block_torch(self, layer_id, layer):
        return self.data[layer_id]

    def to_torch(self):
        s = self.layer_collection.numel()
        M = torch.zeros((s, s), device=self.get_device())
        for layer_id, layer in self.layer_collection.layers.items():
            start = self.layer_collection.p_pos[layer_id]
            numel = layer.numel()
            M[start : start + numel, start : start + numel].add_(
                self.get_block_torch(layer_id, layer)
            )
        return M

    def get_diag(self):
        diag = []
        for layer_id in self.layer_collection.layers.keys():
            b = self.data[layer_id]
            diag.append(torch.diag(b))
        return torch.cat(diag)

    def mv(self, vs):
        vs_dict = vs.to_dict()
        out_dict = dict()
        lc_merged = self.layer_collection.merge(vs.layer_collection)
        for layer_id, layer in lc_merged.layers.items():
            v = vs_dict[layer_id][0].view(-1)
            if layer.has_bias():
                v = torch.cat([v, vs_dict[layer_id][1].view(-1)])
            mv = torch.mv(self.data[layer_id], v)
            mv_tuple = (mv[: layer.weight.numel()].view(*layer.weight.size),)
            if layer.has_bias():
                mv_tuple = (
                    mv_tuple[0],
                    mv[layer.weight.numel() :].view(*layer.bias.size),
                )
            out_dict[layer_id] = mv_tuple
        return PVector(layer_collection=lc_merged, dict_repr=out_dict)

    def solve_block(self, d, layer_id, regul, solve):
        if callable(solve):
            solve_fn = solve
        elif solve not in ["solve", "default"]:
            raise NotImplementedError
        else:
            solve_fn = torch.linalg.solve

        layer = self.layer_collection.layers[layer_id]
        v = d[0].view(-1, layer.weight.numel())
        if layer.has_bias():
            v = torch.cat([v, d[1].view(-1, layer.bias.numel())], dim=1)
        block = self.data[layer_id]

        inv_v = solve_fn(
            block
            + regul
            * torch.eye(block.size(0), device=self.get_device(), dtype=block.dtype),
            v.t(),
        ).t()
        inv_v_tuple = (inv_v[:, : layer.weight.numel()].view(-1, *layer.weight.size),)
        if layer.has_bias():
            inv_v_tuple = (
                inv_v_tuple[0],
                inv_v[:, layer.weight.numel() :].view(-1, *layer.bias.size),
            )

        return inv_v_tuple

    def solvePVec(self, x, regul=1e-8, solve="solve"):
        out_dict = dict()
        lc_merged = self.layer_collection.merge(x.layer_collection)
        for layer_id in lc_merged.layers.keys():
            d = x.to_torch_layer(layer_id)
            out_dict[layer_id] = tuple(
                p[0] for p in self.solve_block(d, layer_id, regul=regul, solve=solve)
            )
        return PVector(layer_collection=lc_merged, dict_repr=out_dict)

    def solvePFMap(self, x, regul=1e-8, solve="solve"):
        out_dict = dict()
        lc_merged = self.layer_collection.merge(x.layer_collection)
        for layer_id in lc_merged.layers.keys():
            d = x.to_torch_layer(layer_id)
            so, sb, *_ = d[0].size()  # out x minibatch x rest
            out_dict[layer_id] = tuple(
                p.view(so, sb, -1)
                for p in self.solve_block(d, layer_id, regul=regul, solve=solve)
            )
        return PFMapDense.from_dict(
            layer_collection=lc_merged, generator=self.generator, data_dict=out_dict
        )

    def inv(self, regul=1e-8):
        inv_data = dict()
        for layer_id, layer in self.layer_collection.layers.items():
            b = self.data[layer_id]
            inv_b = torch.linalg.inv(
                b + regul * torch.eye(b.size(0), device=self.get_device())
            )
            inv_data[layer_id] = inv_b
        return PMatBlockDiag(
            generator=self.generator,
            data=inv_data,
            layer_collection=self.layer_collection,
        )

    def norm(self, ord=None):  # noqa: A002
        norm = math.inf if ord == -2 else 0
        for block in self.data.values():
            norm_block = torch.linalg.norm(block, ord=ord)
            if ord is None or ord == "fro":
                norm += norm_block**2
            elif ord == 2:
                norm = max(norm, norm_block)
            elif ord == -2:
                norm = min(norm, norm_block)
            else:
                raise RuntimeError(f"Order {ord} not supported.")
        if ord is None or ord == "fro":
            norm **= 0.5
        return norm

    def vTMv(self, vector):
        # TODO test
        vector_dict = vector.to_dict()
        norm2 = 0
        lc_merged = self.layer_collection.merge(vector.layer_collection)
        for layer_id, layer in lc_merged.layers.items():
            v = vector_dict[layer_id][0].view(-1)
            if len(vector_dict[layer_id]) > 1:
                v = torch.cat([v, vector_dict[layer_id][1].view(-1)])
            norm2 += torch.dot(torch.mv(self.data[layer_id], v), v)
        return norm2

    def __add__(self, other):
        sum_data = {l_id: d + other.data[l_id] for l_id, d in self.data.items()}
        return PMatBlockDiag(
            generator=self.generator,
            data=sum_data,
            layer_collection=self.layer_collection,
        )

    def __sub__(self, other):
        sum_data = {l_id: d - other.data[l_id] for l_id, d in self.data.items()}
        return PMatBlockDiag(
            generator=self.generator,
            data=sum_data,
            layer_collection=self.layer_collection,
        )

    def __rmul__(self, x):
        sum_data = {l_id: x * d for l_id, d in self.data.items()}
        return PMatBlockDiag(
            generator=self.generator,
            data=sum_data,
            layer_collection=self.layer_collection,
        )

    def mm(self, other):
        """
        Matrix-matrix product where `other` is another
        instance of PMatBlockDiag

        :param other: Other FIM matrix
        :type other: :class:`nngeometry.object.PMatBlockDiag`

        :return: The matrix-matrix product
        :rtype: :class:`nngeometry.object.PMatBlockDiag`
        """
        prod = dict()
        for layer_id, block in self.data.items():
            block_other = other.data[layer_id]
            prod[layer_id] = torch.mm(block, block_other)
        return PMatBlockDiag(
            generator=self.generator, data=prod, layer_collection=self.layer_collection
        )


class PMatBlocks(PMatAbstract):
    """Block-diagonal matrix represented by one :class:`PBlockDense` per layer."""

    def __init__(self, layer_collection, generator, data=None, examples=None, **kwargs):
        self._check_data_examples(data, examples)

        self.layer_collection = layer_collection
        self.generator = generator
        if data is None:
            data = generator.get_covariance_layer_blocks(
                examples, layer_collection=layer_collection
            )
        self.data = {
            layer_id: block if isinstance(block, PBlock) else PBlockDense(block)
            for layer_id, block in data.items()
        }
        for layer_id, block in self.data.items():
            if hasattr(block, "layer"):
                block.layer = layer_collection.layers[layer_id]

    def trace(self):
        return sum(block.trace() for block in self.data.values())

    def get_device(self):
        return next(iter(self.data.values())).get_device()

    def get_block_torch(self, layer_id, layer):
        return self.data[layer_id].to_torch()

    def to_torch(self):
        size = self.layer_collection.numel()
        matrix = torch.zeros((size, size), device=self.get_device())
        for layer_id, layer in self.layer_collection.layers.items():
            start = self.layer_collection.p_pos[layer_id]
            numel = layer.numel()
            matrix[start : start + numel, start : start + numel].add_(
                self.get_block_torch(layer_id, layer)
            )
        return matrix

    def get_diag(self):
        return torch.cat(
            [
                self.data[layer_id].get_diag()
                for layer_id in self.layer_collection.layers
            ]
        )

    def mv(self, vector):
        vector_dict = vector.to_dict()
        out_dict = {}
        layer_collection = self.layer_collection.merge(vector.layer_collection)
        for layer_id, layer in layer_collection.layers.items():
            values = vector_dict[layer_id]
            flat = values[0].view(-1)
            if layer.has_bias():
                flat = torch.cat([flat, values[1].view(-1)])
            result = torch.mv(self.data[layer_id].to_torch(), flat)
            result_tuple = (result[: layer.weight.numel()].view(*layer.weight.size),)
            if layer.has_bias():
                result_tuple = (
                    result_tuple[0],
                    result[layer.weight.numel() :].view(*layer.bias.size),
                )
            out_dict[layer_id] = result_tuple
        return PVector(layer_collection=layer_collection, dict_repr=out_dict)

    def solve_block(self, d, layer_id, regul, solve):
        if callable(solve):
            solve_fn = solve
        elif solve not in ["solve", "default"]:
            raise NotImplementedError
        else:
            solve_fn = torch.linalg.solve

        layer = self.layer_collection.layers[layer_id]
        values = d[0].view(-1, layer.weight.numel())
        if layer.has_bias():
            values = torch.cat([values, d[1].view(-1, layer.bias.numel())], dim=1)
        block = self.data[layer_id].to_torch()
        solution = solve_fn(
            block
            + regul
            * torch.eye(block.size(0), device=self.get_device(), dtype=block.dtype),
            values.t(),
        ).t()
        result = (solution[:, : layer.weight.numel()].view(-1, *layer.weight.size),)
        if layer.has_bias():
            result = (
                result[0],
                solution[:, layer.weight.numel() :].view(-1, *layer.bias.size),
            )
        return result

    def solvePVec(self, x, regul=1e-8, solve="solve"):
        out_dict = {}
        layer_collection = self.layer_collection.merge(x.layer_collection)
        for layer_id in layer_collection.layers:
            values = x.to_torch_layer(layer_id)
            out_dict[layer_id] = tuple(
                part[0]
                for part in self.solve_block(values, layer_id, regul=regul, solve=solve)
            )
        return PVector(layer_collection=layer_collection, dict_repr=out_dict)

    def solvePFMap(self, x, regul=1e-8, solve="solve"):
        out_dict = {}
        layer_collection = self.layer_collection.merge(x.layer_collection)
        for layer_id in layer_collection.layers:
            values = x.to_torch_layer(layer_id)
            output_size, batch_size, *_ = values[0].size()
            out_dict[layer_id] = tuple(
                part.view(output_size, batch_size, -1)
                for part in self.solve_block(values, layer_id, regul=regul, solve=solve)
            )
        return PFMapDense.from_dict(
            layer_collection=layer_collection,
            generator=self.generator,
            data_dict=out_dict,
        )

    def inv(self, regul=1e-8):
        inverse_data = {
            layer_id: PBlockDense(
                torch.linalg.inv(
                    block.to_torch()
                    + regul
                    * torch.eye(
                        block.to_torch().size(0),
                        device=self.get_device(),
                        dtype=block.to_torch().dtype,
                    )
                )
            )
            for layer_id, block in self.data.items()
        }
        return PMatBlocks(
            generator=self.generator,
            data=inverse_data,
            layer_collection=self.layer_collection,
        )

    def norm(self, ord=None):  # noqa: A002
        norm = math.inf if ord == -2 else 0
        for block in self.data.values():
            block_norm = block.norm(ord=ord)
            if ord is None or ord == "fro":
                norm += block_norm**2
            elif ord == 2:
                norm = max(norm, block_norm)
            elif ord == -2:
                norm = min(norm, block_norm)
            else:
                raise RuntimeError(f"Order {ord} not supported.")
        if ord is None or ord == "fro":
            norm **= 0.5
        return norm

    def vTMv(self, vector):
        vector_dict = vector.to_dict()
        norm2 = 0
        layer_collection = self.layer_collection.merge(vector.layer_collection)
        for layer_id, layer in layer_collection.layers.items():
            values = vector_dict[layer_id]
            flat = values[0].view(-1)
            if len(values) > 1:
                flat = torch.cat([flat, values[1].view(-1)])
            norm2 += torch.dot(torch.mv(self.data[layer_id].to_torch(), flat), flat)
        return norm2

    def __add__(self, other):
        data = {
            layer_id: PBlockDense(block.to_torch() + other.data[layer_id].to_torch())
            for layer_id, block in self.data.items()
        }
        return PMatBlocks(
            generator=self.generator, data=data, layer_collection=self.layer_collection
        )

    def __sub__(self, other):
        data = {
            layer_id: PBlockDense(block.to_torch() - other.data[layer_id].to_torch())
            for layer_id, block in self.data.items()
        }
        return PMatBlocks(
            generator=self.generator, data=data, layer_collection=self.layer_collection
        )

    def __rmul__(self, value):
        data = {
            layer_id: PBlockDense(value * block.to_torch())
            for layer_id, block in self.data.items()
        }
        return PMatBlocks(
            generator=self.generator, data=data, layer_collection=self.layer_collection
        )

    def mm(self, other):
        data = {
            layer_id: PBlockDense(
                torch.mm(block.to_torch(), other.data[layer_id].to_torch())
            )
            for layer_id, block in self.data.items()
        }
        return PMatBlocks(
            generator=self.generator, data=data, layer_collection=self.layer_collection
        )


class PMatKFAC(PMatBlocks):
    """
    KFAC representation from

    1. Martens and Grosse, Optimizing neural networks with kronecker-factored
       approximate curvature, ICML 2015
    2. Grosse and Martens, A kronecker-factored approximate fisher matrix for
       convolution layers, ICML 2016
    3. Koroko, Anciaux-Sedrakian and Gharbia, Efficient approximations of the
       fisher matrix in neural networks using kronecker product singular value
       decomposition, ESAIM 2023

    :param strategy: How to compute Kronecker factors. "kfac" is the default
    strategy from the KFAC/KFE papers. "one_iter_kpsvd" uses one power
    iteration as described in (3).
    :type strategy: str
    """

    def __init__(
        self,
        layer_collection,
        generator,
        data=None,
        examples=None,
        strategy="kfac",
        **kwargs,
    ):
        self._check_data_examples(data, examples)
        if data is None:
            data = generator.get_kfac_blocks(
                examples, layer_collection=layer_collection, strategy=strategy
            )
        data = {
            layer_id: block if isinstance(block, PBlockKFAC) else PBlockKFAC(*block)
            for layer_id, block in data.items()
        }
        super().__init__(
            layer_collection=layer_collection,
            generator=generator,
            data=data,
        )
        for layer_id, block in self.data.items():
            block.layer = layer_collection.layers[layer_id]

    def update_kpsvd(self, examples):
        """Update the Kronecker factors by one KPSVD iteration."""
        self.data = self.generator.get_one_iter_kpsvd(
            {layer_id: tuple(block) for layer_id, block in self.data.items()},
            examples,
            layer_collection=self.layer_collection,
        )
        self.data = {
            layer_id: PBlockKFAC(*block) for layer_id, block in self.data.items()
        }
        for layer_id, block in self.data.items():
            block.layer = self.layer_collection.layers[layer_id]

    def trace(self):
        return sum(block.trace() for block in self.data.values())

    def inverse(self, regul=1e-8, use_pi=True):
        warnings.warn("""Use inv() instead""", DeprecationWarning, stacklevel=2)
        return self.inv(regul, use_pi)

    def inv(self, regul=1e-8, use_pi=True):
        inv_data = {
            layer_id: block.inv(regul, use_pi) for layer_id, block in self.data.items()
        }
        return PMatKFAC(
            generator=self.generator,
            data=inv_data,
            layer_collection=self.layer_collection,
        )

    def pow(self, pow, regul=1e-8, use_pi=True):
        pow_data = dict()
        for layer_id, layer in self.layer_collection.layers.items():
            a, g = self.data[layer_id]
            if use_pi:
                pi = (torch.trace(a) / torch.trace(g) * g.size(0) / a.size(0)) ** 0.5
            else:
                pi = 1
            pow_a = torch.linalg.matrix_power(
                a + pi * regul**0.5 * torch.eye(a.size(0), device=self.get_device()),
                pow,
            )
            pow_g = torch.linalg.matrix_power(
                g + regul**0.5 / pi * torch.eye(g.size(0), device=self.get_device()),
                pow,
            )
            pow_data[layer_id] = (pow_a, pow_g)
        return PMatKFAC(
            generator=self.generator,
            data=pow_data,
            layer_collection=self.layer_collection,
        )

    def __pow__(self, pow):
        return self.pow(pow)

    def __rmul__(self, other):
        rmul_data = dict()
        for layer_id, layer in self.layer_collection.layers.items():
            a, g = self.data[layer_id]
            rmul_data[layer_id] = (other**0.5 * a, other**0.5 * g)
        return PMatKFAC(
            generator=self.generator,
            data=rmul_data,
            layer_collection=self.layer_collection,
        )

    def solvePVec(self, x, regul=1e-8, solve="default", use_pi=True):
        if solve != "default":
            raise NotImplementedError

        vs_dict = x.to_dict()
        out_dict = dict()
        for layer_id, layer in self.layer_collection.layers.items():
            a, g = self.data[layer_id]
            if layer.transposed:
                a, g = g, a
            if use_pi:
                pi = (torch.trace(a) / torch.trace(g) * g.size(0) / a.size(0)) ** 0.5
            else:
                pi = 1
            a_reg = a + regul**0.5 * pi * torch.eye(a.size(0), device=self.get_device())
            g_reg = g + regul**0.5 / pi * torch.eye(g.size(0), device=self.get_device())

            vw = vs_dict[layer_id][0]
            sw = vw.size()
            v = vw.view(sw[0], -1)
            if layer.has_bias():
                v = torch.cat([v, vs_dict[layer_id][1].unsqueeze(1)], dim=1)
            solve_g, _, _, _ = torch.linalg.lstsq(g_reg, v)
            solve_a, _, _, _ = torch.linalg.lstsq(a_reg, solve_g.t())
            solve_a = solve_a.t()
            if layer.has_bias():
                solve_tuple = (
                    solve_a[:, :-1].contiguous().view(*sw),
                    solve_a[:, -1].contiguous(),
                )
            else:
                solve_tuple = (solve_a.view(*sw),)
            out_dict[layer_id] = solve_tuple
        return PVector(layer_collection=x.layer_collection, dict_repr=out_dict)

    def solvePFMap(self, x, regul=1e-8, solve="default", use_pi=True):
        return PMatAbstract.solvePFMap(self, x, regul=regul, solve=solve, use_pi=use_pi)

    def get_block_torch(self, layer_id, layer, split_weight_bias=True):
        return self.data[layer_id].to_torch(
            layer=layer, split_weight_bias=split_weight_bias
        )

    def to_torch(self, split_weight_bias=True):
        """
        - split_weight_bias (bool): if True then the parameters are ordered in
        the same way as in the dense or blockdiag representation, but it
        involves more operations. Otherwise the coefficients corresponding
        to the bias are mixed between coefficients of the weight matrix
        """
        s = self.layer_collection.numel()
        M = torch.zeros(
            (s, s),
            device=self.get_device(),
            dtype=next(iter(self.data.values())).a.dtype,
        )
        for layer_id, layer in self.layer_collection.layers.items():
            a, g = self.data[layer_id]
            start = self.layer_collection.p_pos[layer_id]
            sAG = a.size(0) * g.size(0)
            M[start : start + sAG, start : start + sAG].add_(
                self.get_block_torch(
                    layer_id, layer, split_weight_bias=split_weight_bias
                )
            )
        return M

    def get_device(self):
        return next(iter(self.data.values())).a.device

    def get_diag(self, split_weight_bias=True):
        """
        - split_weight_bias (bool): if True then the parameters are ordered in
        the same way as in the dense or blockdiag representation, but it
        involves more operations. Otherwise the coefficients corresponding
        to the bias are mixed between coefficients of the weight matrix
        """
        diags = []
        for layer_id, layer in self.layer_collection.layers.items():
            diags.append(
                self.data[layer_id].get_diag(
                    layer=layer, split_weight_bias=split_weight_bias
                )
            )
        return torch.cat(diags)

    def mv(self, vs):
        vs_dict = vs.to_dict()
        out_dict = dict()
        for layer_id in (
            self.layer_collection.layers.keys() & vs_dict.keys()
        ):  # common keys
            layer = self.layer_collection.layers[layer_id]
            out_dict[layer_id] = self.data[layer_id].mv(vs_dict[layer_id], layer)
        return PVector(layer_collection=vs.layer_collection, dict_repr=out_dict)

    def vTMv(self, vector):
        vector_dict = vector.to_dict()
        norm2 = 0
        lc_merged = self.layer_collection.merge(vector.layer_collection)
        for layer_id, layer in lc_merged.layers.items():
            norm2 += self.data[layer_id].vTMv(vector_dict[layer_id], layer)
        return norm2

    def norm(self, ord=None):
        norm = math.inf if ord == -2 else 0
        for block in self.data.values():
            a, g = block
            norm_a = torch.linalg.norm(a, ord=ord)
            norm_g = torch.linalg.norm(g, ord=ord)
            norm_ag = norm_a * norm_g
            if ord is None or ord == "fro":
                norm += norm_ag**2
            elif ord == 2:
                norm = max(norm, norm_ag)
            elif ord == -2:
                norm = min(norm, norm_ag)
            else:
                raise RuntimeError(f"Order {ord} not supported.")
        if ord is None or ord == "fro":
            norm **= 0.5
        return norm

    def compute_eigendecomposition(self, impl="eigh"):
        self.evals = dict()
        self.evecs = dict()
        if impl == "eigh":
            for layer_id in self.layer_collection.layers.keys():
                a, g = self.data[layer_id]
                evals_a, evecs_a = torch.linalg.eigh(a)
                evals_g, evecs_g = torch.linalg.eigh(g)
                self.evals[layer_id] = (evals_a, evals_g)
                self.evecs[layer_id] = (evecs_a, evecs_g)
        else:
            raise NotImplementedError

    def get_eigendecomposition(self):
        return self.evals, self.evecs

    def mm(self, other):
        """
        Matrix-matrix product where `other` is another
        instance of PMatKFAC

        :param other: Other FIM matrix
        :type other: :class:`nngeometry.object.PMatKFAC`

        :return: The matrix-matrix product
        :rtype: :class:`nngeometry.object.PMatKFAC`
        """
        prod = dict()
        for layer_id, block in self.data.items():
            a, g = block
            a_other, g_other = other.data[layer_id]
            prod[layer_id] = PBlockKFAC(torch.mm(a, a_other), torch.mm(g, g_other))
        return PMatKFAC(
            generator=self.generator, data=prod, layer_collection=self.layer_collection
        )


class PMatEKFAC(PMatBlocks):
    """
    EKFAC representation from

    1. George, Laurent, Bouthillier, Ballas and Vincent, Fast approximate natural
        gradient descent in a kronecker factored eigenbasis, NeurIPS 2018
    2. Koroko, Anciaux-Sedrakian and Gharbia, Efficient approximations of the
        fisher matrix in neural networks using kronecker product singular value
        decomposition, ESAIM 2023

    :param strategy: How to compute Kronecker factors. "kfac" is the default
    strategy from the KFAC/KFE papers. "one_iter_kpsvd" uses one power
    iteration as described in (3).
    :type strategy: str
    """

    def __init__(
        self,
        layer_collection,
        generator,
        data=None,
        examples=None,
        eigendecomposition=None,
        strategy="kfac",
        **kwargs,
    ):
        self._check_data_examples(data, examples)
        if eigendecomposition is None:
            eigendecomposition = lambda x: torch.linalg.eigh(x)

        if data is None:
            kfac_blocks = generator.get_kfac_blocks(
                examples, layer_collection=layer_collection, strategy=strategy
            )
            data = {}
            for layer_id, layer in layer_collection.layers.items():
                a, g = kfac_blocks[layer_id]
                evals_a, evecs_a = eigendecomposition(a)
                evals_g, evecs_g = eigendecomposition(g)
                if layer.transposed:
                    diag = evals_a[:, None] * evals_g[None, :]
                else:
                    diag = evals_g[:, None] * evals_a[None, :]
                data[layer_id] = PBlockEKFAC((evecs_a, evecs_g), diag)
            self._kfac_coefficients = True
        else:
            self._kfac_coefficients = False
            if isinstance(data, tuple) and len(data) == 2:
                evecs, diags = data
                data = {
                    layer_id: PBlockEKFAC(evecs[layer_id], diags[layer_id])
                    for layer_id in layer_collection.layers
                }
            else:
                data = {
                    layer_id: (
                        block if isinstance(block, PBlockEKFAC) else PBlockEKFAC(*block)
                    )
                    for layer_id, block in data.items()
                }
        super().__init__(
            layer_collection=layer_collection,
            generator=generator,
            data=data,
        )
        for layer_id, block in self.data.items():
            block.layer = layer_collection.layers[layer_id]

    @property
    def evecs(self):
        return {layer_id: block.evecs for layer_id, block in self.data.items()}

    @property
    def diags(self):
        return {layer_id: block.diag for layer_id, block in self.data.items()}

    def __getstate__(self):
        state = super().__getstate__()
        state["_kfac_coefficients"] = self._kfac_coefficients
        return state

    def __setstate__(self, state_dict):
        super().__setstate__(state_dict)
        self._kfac_coefficients = state_dict["_kfac_coefficients"]

    def to_torch(self, split_weight_bias=True):
        """
        - split_weight_bias (bool): if True then the parameters are ordered in
        the same way as in the dense or blockdiag representation, but it
        involves more operations. Otherwise the coefficients corresponding
        to the bias are mixed between coefficients of the weight matrix
        """
        s = self.layer_collection.numel()
        dtype = next(iter(self.data.values())).diag.dtype

        M = torch.zeros(
            (s, s),
            device=self.get_device(),
            dtype=dtype,
        )
        for layer_id, layer in self.layer_collection.layers.items():
            diag = self.data[layer_id].diag
            start = self.layer_collection.p_pos[layer_id]
            sAG = diag.numel()
            M[start : start + sAG, start : start + sAG].add_(
                self.get_block_torch(
                    layer_id, layer, split_weight_bias=split_weight_bias
                )
            )
        return M

    def get_block_torch(self, layer_id, layer, split_weight_bias=True):
        return self.data[layer_id].to_torch(layer, split_weight_bias=split_weight_bias)

    def get_KFE(self, layer_id, layer, split_weight_bias=True):
        """
        Returns a dict index by layers, of dense eigenvectors constructed from
        Kronecker-factored eigenvectors

        - split_weight_bias (bool): if True then the parameters are ordered in
        the same way as in the dense or blockdiag representation, but it
        involves more operations. Otherwise the coefficients corresponding
        to the bias are mixed between coefficients of the weight matrix
        """
        return self.data[layer_id].get_KFE(layer, split_weight_bias=split_weight_bias)

    def update_diag(self, examples):
        """
        Will update the diagonal in the KFE (aka the approximate eigenvalues)
        using current values of the model's parameters
        """
        evecs = self.evecs
        diags = self.generator.get_kfe_diag(
            evecs, examples, layer_collection=self.layer_collection
        )
        self.data = {
            layer_id: PBlockEKFAC(evecs[layer_id], diags[layer_id])
            for layer_id in self.layer_collection.layers
        }
        for layer_id, block in self.data.items():
            block.layer = self.layer_collection.layers[layer_id]
        self._kfac_coefficients = False

    def mv(self, vs):
        self._check_diag_updated()
        vs_dict = vs.to_dict()
        out_dict = dict()
        lc_merged = self.layer_collection.merge(vs.layer_collection)
        for layer_id, layer in lc_merged.layers.items():
            out_dict[layer_id] = self.data[layer_id].mv(vs_dict[layer_id], layer)
        return PVector(layer_collection=lc_merged, dict_repr=out_dict)

    def vTMv(self, vector):
        self._check_diag_updated()
        vector_dict = vector.to_dict()
        norm2 = 0
        lc_merged = self.layer_collection.merge(vector.layer_collection)
        for layer_id, layer in lc_merged.layers.items():
            result = self.data[layer_id].mv(vector_dict[layer_id], layer)
            values = torch.cat([part.reshape(-1) for part in vector_dict[layer_id]])
            values_result = torch.cat([part.reshape(-1) for part in result])
            norm2 += torch.dot(values_result, values)
        return norm2

    def mapTMmap(self, pfmap, reduction="sum"):
        self._check_diag_updated()

        norm2 = 0
        lc_merged = self.layer_collection.merge(pfmap.layer_collection)
        for layer_id, layer, vals in pfmap.iter_by_layer():
            if layer_id not in lc_merged.layers:
                continue
            norm2 += self.data[layer_id].mapTMmap(vals, layer, reduction)
        return norm2

    def trace(self):
        self._check_diag_updated()
        return sum(block.trace() for block in self.data.values())

    def norm(self, ord=None):
        self._check_diag_updated()
        norm = math.inf if ord == -2 else 0
        for block in self.data.values():
            block_norm = block.norm(ord=ord)
            if ord is None or ord == "fro":
                norm += block_norm**2
            elif ord == 2:
                norm = max(norm, block_norm)
            elif ord == -2:
                norm = min(norm, block_norm)
            else:
                raise RuntimeError(f"Order {ord} not supported.")
        if ord is None or ord == "fro":
            norm **= 0.5
        return norm

    def get_diag(self, split_weight_bias=True):
        self._check_diag_updated()
        return torch.cat(
            [
                self.data[layer_id].get_diag(layer, split_weight_bias=split_weight_bias)
                for layer_id, layer in self.layer_collection.layers.items()
            ]
        )

    def inv(self, regul=1e-8):
        self._check_diag_updated()
        return self.pow(-1, regul=regul)

    def pinv(self, atol=1e-8):
        self._check_diag_updated()
        return self.pow(-1, regul=atol, impl="lstsq")

    def pow(self, pow, regul=1e-8, impl="default"):
        self._check_diag_updated()
        if impl in ["default"]:
            data = {
                layer_id: PBlockEKFAC(block.evecs, (block.diag + regul) ** pow)
                for layer_id, block in self.data.items()
            }
        elif impl == "lstsq":
            data = {
                layer_id: PBlockEKFAC(
                    block.evecs, torch.where(block.diag <= regul, 0, block.diag**pow)
                )
                for layer_id, block in self.data.items()
            }
        return PMatEKFAC(
            generator=self.generator,
            data=data,
            layer_collection=self.layer_collection,
        )

    def __pow__(self, pow):
        self._check_diag_updated()
        return self.pow(pow)

    def solvePVec(self, x, regul=1e-8, solve="default"):
        self._check_diag_updated()
        if solve not in ["default", "lstsq"]:
            raise NotImplementedError

        vs_dict = x.to_dict()
        out_dict = dict()
        lc_merged = self.layer_collection.merge(x.layer_collection)
        for layer_id, layer in lc_merged.layers.items():
            out_dict[layer_id] = self.data[layer_id].solve(
                vs_dict[layer_id], layer, regul=regul, solve=solve
            )
        return PVector(layer_collection=lc_merged, dict_repr=out_dict)

    def solvePFMap(self, x, regul=1e-8, solve="default"):
        self._check_diag_updated()
        if solve not in ["default", "lstsq"]:
            raise NotImplementedError

        out_dict = OrderedDict()
        lc_merged = self.layer_collection.merge(x.layer_collection)
        for layer_id, layer, vals in x.iter_by_layer():
            if layer_id not in lc_merged.layers:
                continue
            block = self.data[layer_id]
            v_kfe = self._proj_to_kfe_batched(vals, block.evecs, layer)
            diag_view = block.diag.reshape(1, 1, *v_kfe.shape[-2:])
            if solve == "default":
                inv_kfe = v_kfe / (diag_view + regul)
            else:
                inv_kfe = torch.where(diag_view <= regul, 0, v_kfe / diag_view)
            out_dict[layer_id] = self._proj_from_kfe_batched(
                inv_kfe, block.evecs, layer
            )

        return PFMapDense.from_dict(
            generator=self.generator,
            data_dict=out_dict,
            layer_collection=lc_merged,
        )

    def __rmul__(self, x):
        data = {
            layer_id: PBlockEKFAC(block.evecs, x * block.diag)
            for layer_id, block in self.data.items()
        }
        return PMatEKFAC(
            generator=self.generator,
            data=data,
            layer_collection=self.layer_collection,
        )

    def _check_diag_updated(self):
        if self._kfac_coefficients:
            warnings.warn(
                UserWarning("""It is required that you call .update_diag to obtain
                          the true EKFAC matrix, otherwise the representation is equivalent
                          to using KFAC""")
            )

    def _proj_to_kfe(self, v, evecs, layer):
        evecs_a, evecs_g = evecs
        if layer.transposed:
            evecs_a, evecs_g = evecs_g, evecs_a
        vw = v[0].view(v[0].size(0), -1)
        if layer.has_bias():
            v = torch.cat([vw, v[1].unsqueeze(1)], dim=1)
        else:
            v = vw
        return torch.mm(torch.mm(evecs_g.t(), v), evecs_a)

    def _proj_to_kfe_batched(self, vs, evecs, layer):
        evecs_a, evecs_g = evecs
        if layer.transposed:
            evecs_a, evecs_g = evecs_g, evecs_a
        sw = vs[0].size()
        vw = vs[0].view(sw[0], sw[1], sw[2], -1)
        if layer.has_bias():
            v = torch.cat([vw, vs[1].unsqueeze(3)], dim=3)
        else:
            v = vw

        return torch.einsum("ijkl,ka,lb->ijab", v, evecs_g, evecs_a)

    def _proj_from_kfe(self, v, evecs, layer):
        evecs_a, evecs_g = evecs
        if layer.transposed:
            evecs_a, evecs_g = evecs_g, evecs_a
        v_back = torch.mm(torch.mm(evecs_g, v), evecs_a.t())
        if layer.has_bias():
            v_back = (
                v_back[:, :-1].contiguous().view(*layer.weight.size),
                v_back[:, -1].contiguous(),
            )
        else:
            v_back = (v_back.view(*layer.weight.size),)
        return v_back

    def _proj_from_kfe_batched(self, vs, evecs, layer):
        evecs_a, evecs_g = evecs
        if layer.transposed:
            evecs_a, evecs_g = evecs_g, evecs_a
        v_back = torch.einsum("ijkl,ak,bl->ijab", vs, evecs_g, evecs_a)
        if layer.has_bias():
            v_back = (
                v_back[:, :, :, :-1].contiguous(),
                v_back[:, :, :, -1].contiguous(),
            )
        else:
            v_back = (v_back,)
        return v_back


class PMatImplicit(PMatAbstract):
    """
    PMatImplicit is a very special representation, since
    no elements of the matrix is ever computed, but instead
    various linear algebra operations are performed implicitely
    using efficient tricks.

    The computations are done exactly, meaning that there is
    no approximation involved. This is useful for networks too big
    to fit in memory.
    """

    def __init__(self, layer_collection, generator, data=None, examples=None, **kwargs):
        self.generator = generator

        self.layer_collection = layer_collection
        assert data is None

        self.examples = examples

    def mv(self, v):
        return self.generator.implicit_mv(
            v, self.examples, layer_collection=self.layer_collection
        )

    def vTMv(self, v):
        if hasattr(self.generator, "implicit_vTMv"):
            return self.generator.implicit_vTMv(
                v, self.examples, layer_collection=self.layer_collection
            )
        else:
            return v.dot(self.mv(v))

    def trace(self):
        if hasattr(self.generator, "implicit_trace"):
            return self.generator.implicit_trace(
                self.examples, layer_collection=self.layer_collection
            )
        else:
            raise NotImplementedError

    def mmap(self, pfmap):
        if hasattr(self.generator, "implicit_mmap"):
            return self.generator.implicit_mmap(
                pfmap, self.examples, layer_collection=self.layer_collection
            )
        else:
            return super().mmap(pfmap)

    def norm(self, ord=None):
        raise NotImplementedError

    def to_torch(self):
        raise NotImplementedError

    def solvePVec(self, x, regul=1e-8, solve="cg", **kwargs):
        if solve in ["default", "cg"]:
            return cg(self, x, regul=regul, **kwargs)
        else:
            raise NotImplementedError

    def get_diag(self):
        raise NotImplementedError

    def get_device(self):
        return "none"


class PMatLowRank(PMatAbstract):
    def __init__(self, layer_collection, generator, data=None, examples=None, **kwargs):
        self._check_data_examples(data, examples)

        self.layer_collection = layer_collection
        self.generator = generator
        if data is not None:
            self.data = data
        else:
            self.data = generator.get_jacobian(
                examples, layer_collection=layer_collection
            )
            self.data /= self.data.size(1) ** 0.5

    def vTMv(self, v):
        data_mat = self.data.view(-1, self.data.size(-1))
        Av = torch.mv(data_mat, v.to_torch())
        return torch.dot(Av, Av)

    def mapTMmap(self, pfmap, reduction=None):
        data_mat = self.data.view(-1, self.data.size(-1))
        pfmap_mat = pfmap.to_torch().view(-1, self.data.size(-1))
        Amap = torch.mm(data_mat, pfmap_mat.t())
        norm2 = (Amap**2).sum(dim=0).view(pfmap.size(0), pfmap.size(1))
        if reduction == "sum":
            return norm2.sum(dim=0)
        elif reduction == "diag":
            return norm2
        else:
            raise NotImplementedError

    def to_torch(self):
        # you probably don't want to do that: you are
        # loosing the benefit of having a low rank representation
        # of your matrix but instead compute the potentially
        # much larger dense matrix
        return torch.mm(
            self.data.view(-1, self.data.size(-1)).t(),
            self.data.view(-1, self.data.size(-1)),
        )

    def mv(self, v):
        data_mat = self.data.view(-1, self.data.size(-1))
        v_flat = torch.mv(data_mat.t(), torch.mv(data_mat, v.to_torch()))
        return PVector(v.layer_collection, vector_repr=v_flat)

    def mmap(self, pfmap):
        data_mat = self.data.view(-1, self.data.size(-1))
        pfmap_mat = pfmap.to_torch().view(-1, self.data.size(-1))
        Amap = (
            torch.mm(data_mat.t(), torch.mm(data_mat, pfmap_mat.t()))
            .t()
            .view(*pfmap.size())
        )
        return PFMapDense(self.layer_collection, generator=self.generator, data=Amap)

    def compute_eigendecomposition(self, impl="svd"):
        if impl == "svd":
            _, S, Vh = torch.linalg.svd(
                self.data.view(-1, self.data.size(-1)), full_matrices=False
            )
            self.evals, self.evecs = S.flip(0) ** 2, Vh.flip(0).t()
        elif impl == "gram_eigh":
            L, Q = torch.linalg.eigh(
                torch.mm(
                    self.data.view(-1, self.data.size(-1)),
                    self.data.view(-1, self.data.size(-1)).t(),
                )
            )
            L, Q = L[L > 0], Q[:, L > 0]
            self.evals, self.evecs = (
                L,
                (self.data.view(-1, self.data.size(-1)).t() @ Q) / (L[None, :] ** 0.5),
            )
        else:
            raise NotImplementedError

    def get_eigendecomposition(self):
        return self.evals, self.evecs

    def trace(self):
        A = torch.mm(
            self.data.view(-1, self.data.size(-1)),
            self.data.view(-1, self.data.size(-1)).t(),
        )
        return torch.trace(A)

    def norm(self, ord=None):
        A = torch.mm(
            self.data.view(-1, self.data.size(-1)),
            self.data.view(-1, self.data.size(-1)).t(),
        )
        return torch.linalg.norm(A, ord=ord)

    def _gram_cholesky(self, regul=1e-8):
        try:
            assert self._cholesky_gram_regul == regul
            L = self._cholesky_gram_factor

        except (AttributeError, AssertionError):
            A = torch.mm(
                self.data.view(-1, self.data.size(-1)),
                self.data.view(-1, self.data.size(-1)).t(),
            )
            A.diagonal().add_(regul)

            L = torch.linalg.cholesky(A)

            self._cholesky_gram_regul = regul
            self._cholesky_gram_factor = L

        return L

    def solvePVec(self, v, regul=1e-8, solve="default", rcond=None):
        dw = v.to_torch()

        if solve in ["default", "solve"]:
            if rcond is not None:
                raise NotImplementedError("""rcond is not supported with default solve,
                     use solve='eigendecomposition' instead.""")
            gram_solution = torch.cholesky_solve(
                torch.mv(self.data.view(-1, self.data.size(-1)), dw).view(-1, 1),
                self._gram_cholesky(regul),
            ).view(-1)
            solution = (
                dw - torch.mv(self.data.view(-1, self.data.size(-1)).t(), gram_solution)
            ) / regul
        elif solve == "eigendecomposition":
            evals, evecs = self.get_eigendecomposition()
            if rcond is None:
                solution = (
                    dw
                    - torch.mv(
                        evecs, torch.mv(evecs.t(), dw) * (evals / (evals + regul))
                    )
                ) / regul
            else:
                mask = evals > (evals.max() * rcond**2)
                solution = torch.mv(
                    evecs[:, mask],
                    torch.mv(evecs[:, mask].t(), dw) / (evals[mask] + regul),
                )
        else:
            raise NotImplementedError()

        return PVector(layer_collection=v.layer_collection, vector_repr=solution)

    def solvePFMap(self, pfmap, regul=1e-8, solve="default", rcond=None):
        J = pfmap.to_torch().view(-1, pfmap.size(-1))

        if solve in ["default", "solve"]:
            if rcond is not None:
                raise NotImplementedError("""rcond is not supported with default solve,
                     using solve='eigendecomposition' instead.""")
            gram_solutions = torch.cholesky_solve(
                torch.mm(self.data.view(-1, self.data.size(-1)), J.t()),
                self._gram_cholesky(regul),
            )
            solutions = (
                J
                - torch.mm(
                    self.data.view(-1, self.data.size(-1)).t(), gram_solutions
                ).t()
            ) / regul
        elif solve == "eigendecomposition":
            evals, evecs = self.get_eigendecomposition()
            if rcond is None:
                solutions = (
                    J
                    - torch.mm(
                        evecs,
                        torch.mm(evecs.t(), J.t())
                        * (evals[:, None] / (evals[:, None] + regul)),
                    ).t()
                ) / regul
            else:
                mask = evals > (evals.max() * rcond**2)
                solutions = torch.mm(
                    evecs[:, mask],
                    torch.mm(evecs[:, mask].t(), J.t()) / (evals[mask, None] + regul),
                ).t()
        else:
            raise NotImplementedError()

        return PFMapDense(
            layer_collection=pfmap.layer_collection,
            generator=pfmap.generator,
            data=solutions.view(*pfmap.size()),
        )

    def get_diag(self):
        return (self.data.view(-1, self.data.size(-1)) ** 2).sum(dim=0)

    def __rmul__(self, x):
        return PMatLowRank(
            generator=self.generator,
            data=x**0.5 * self.data,
            layer_collection=self.layer_collection,
        )

    def get_device(self):
        return self.data.device


class PMatQuasiDiag(PMatAbstract):
    """
    Quasidiagonal approximation as decribed in Ollivier,
    Riemannian metrics for neural networks I: feedforward networks,
    Information and Inference: A Journal of the IMA, 2015
    """

    def __init__(self, layer_collection, generator, data=None, examples=None, **kwargs):
        self._check_data_examples(data, examples)

        self.layer_collection = layer_collection
        self.generator = generator
        if data is not None:
            self.data = data
        else:
            self.data = generator.get_covariance_quasidiag(
                examples, layer_collection=layer_collection
            )

    def get_device(self):
        return next(iter(self.data.values()))[0].device

    def to_torch(self):
        s = self.layer_collection.numel()
        M = torch.zeros((s, s), device=self.get_device())
        for layer_id in self.layer_collection.layers.keys():
            diag, cross = self.data[layer_id]
            block_s = diag.size(0)
            block = torch.diag(diag)
            if cross is not None:
                out_s = cross.size(0)
                in_s = cross.numel() // out_s

                block_bias = torch.cat(
                    (
                        cross.view(cross.size(0), -1).t().reshape(-1, 1),
                        torch.zeros((out_s * in_s, out_s), device=self.get_device()),
                    ),
                    dim=1,
                )
                block_bias = (
                    block_bias.view(in_s, out_s + 1, out_s)
                    .transpose(0, 1)
                    .reshape(-1, out_s)[: in_s * out_s, :]
                )

                block[: in_s * out_s, in_s * out_s :].copy_(block_bias)
                block[in_s * out_s :, : in_s * out_s].copy_(block_bias.t())
            start = self.layer_collection.p_pos[layer_id]
            M[start : start + block_s, start : start + block_s].add_(block)
        return M

    def norm(self, ord=None):
        if ord is None or ord == "fro":
            norm2 = 0
            for layer_id in self.layer_collection.layers.keys():
                diag, cross = self.data[layer_id]
                norm2 += torch.dot(diag, diag)
                if cross is not None:
                    norm2 += 2 * torch.dot(cross.view(-1), cross.view(-1))

            return norm2**0.5
        else:
            raise RuntimeError(f"Order {ord} not supported.")

    def get_diag(self):
        return torch.cat(
            [self.data[l_id][0] for l_id in self.layer_collection.layers.keys()]
        )

    def trace(self):
        return sum(
            [self.data[l_id][0].sum() for l_id in self.layer_collection.layers.keys()]
        )

    def vTMv(self, vs):
        vs_dict = vs.to_dict()
        out = 0
        for layer_id, layer in self.layer_collection.layers.items():
            diag, cross = self.data[layer_id]
            v_weight = vs_dict[layer_id][0]
            if layer.has_bias():
                v_bias = vs_dict[layer_id][1]
            mv_bias = None
            mv_weight = diag[: layer.weight.numel()] * v_weight.view(-1)
            if layer.has_bias():
                mv_bias = diag[layer.weight.numel() :] * v_bias.view(-1)
                mv_bias += (cross * v_weight).view(v_bias.size(0), -1).sum(dim=1)
                if len(cross.size()) == 2:
                    mv_weight += (cross * v_bias.view(-1, 1)).view(-1)
                elif len(cross.size()) == 4:
                    mv_weight += (cross * v_bias.view(-1, 1, 1, 1)).view(-1)
                else:
                    raise NotImplementedError
                out += torch.dot(mv_bias, v_bias)

            out += torch.dot(mv_weight, v_weight.view(-1))
        return out

    def mv(self, vs):
        vs_dict = vs.to_dict()
        out_dict = dict()
        for layer_id, layer in self.layer_collection.layers.items():
            diag, cross = self.data[layer_id]

            v_weight = vs_dict[layer_id][0]
            if layer.has_bias():
                v_bias = vs_dict[layer_id][1]

            mv_bias = None
            mv_weight = diag[: layer.weight.numel()].view(*v_weight.size()) * v_weight
            if layer.has_bias():
                mv_bias = diag[layer.weight.numel() :] * v_bias.view(-1)
                mv_bias += (cross * v_weight).view(v_bias.size(0), -1).sum(dim=1)
                if len(cross.size()) == 2:
                    mv_weight += cross * v_bias.view(-1, 1)
                elif len(cross.size()) == 4:
                    mv_weight += cross * v_bias.view(-1, 1, 1, 1)
                else:
                    raise NotImplementedError

            out_dict[layer_id] = (mv_weight, mv_bias)
        return PVector(layer_collection=vs.layer_collection, dict_repr=out_dict)

    def solvePVec(self, x, regul=1e-8, solve="default"):
        if solve != "default":
            raise NotImplementedError

        vs_dict = x.to_dict()
        out_dict = dict()
        for layer_id, layer in self.layer_collection.layers.items():
            diag, cross = self.data[layer_id]

            v_weight = vs_dict[layer_id][0]
            # keep original size
            s_w = v_weight.size()
            v_weight = v_weight.view(s_w[0], -1)

            d_weight = diag[: layer.weight.numel()].view(s_w[0], -1) + regul
            solve_b = None
            if layer.bias is None:
                solve_w = v_weight / d_weight
            else:
                v_bias = vs_dict[layer_id][1]
                d_bias = diag[layer.weight.numel() :] + regul

                cross = cross.view(s_w[0], -1)

                solve_b_denom = d_bias - bdot(cross / d_weight, cross)
                solve_b = (v_bias - bdot(cross / d_weight, v_weight)) / solve_b_denom

                solve_w = (v_weight - solve_b.unsqueeze(1) * cross) / d_weight

            out_dict[layer_id] = (solve_w.view(*s_w), solve_b)
        return PVector(layer_collection=x.layer_collection, dict_repr=out_dict)

    def solvePFMap(self, x, regul=1e-8, solve="default", use_pi=True):
        return PMatAbstract.solvePFMap(self, x, regul=regul, solve=solve, use_pi=use_pi)


class PMatMixed(PMatAbstract):
    def __init__(
        self, layer_collection, generator, layer_collection_each, layer_map, sub_pmats
    ):
        self.generator = generator
        self.layer_collection = layer_collection
        self.layer_collection_each = layer_collection_each
        self.layer_map = layer_map
        self.sub_pmats = sub_pmats

        # hardcoded :-(
        if PMatEKFAC in self.sub_pmats.keys():
            self.update_diag = self.sub_pmats[PMatEKFAC].update_diag

    @classmethod
    def from_mapping(
        cls,
        layer_collection,
        generator,
        default_representation,
        map_layers_to,
        data=None,
        examples=None,
        **kwargs,
    ):
        layer_collection_each = defaultdict(LayerCollection)
        layer_map = dict()

        for layer_id, layer in layer_collection.layers.items():
            layer_type = layer.__class__
            representation = default_representation
            if layer_type in map_layers_to:
                representation = map_layers_to[layer_type]
            layer_collection_each[representation].add_layer(layer_id, layer)
            layer_map[layer_id] = representation

        sub_pmats = {
            PMat_class: PMat_class(
                layer_collection=lc,
                generator=generator,
                data=data,
                examples=examples,
                **kwargs,
            )
            for PMat_class, lc in layer_collection_each.items()
        }

        return cls(
            layer_collection, generator, layer_collection_each, layer_map, sub_pmats
        )

    def norm(self, ord=None):
        norm = math.inf if ord == -2 else 0
        for pmat in self.sub_pmats.values():
            if ord is None or ord == "fro":
                norm += pmat.norm("fro") ** 2
            elif ord == 2:
                norm = max(norm, pmat.norm(2))
            elif ord == -2:
                norm = min(norm, pmat.norm(-2))
            else:
                raise RuntimeError(f"Order {ord} not supported.")
        if ord is None or ord == "fro":
            norm **= 0.5
        return norm

    def get_device(self):
        device = None
        for pmat in self.sub_pmats.values():
            if device is None:
                device = pmat.get_device()
            elif device != pmat.get_device():
                raise NotImplementedError("All blocks should be on the same device")
        return device

    def get_diag(self):
        raise NotImplementedError()

    def mv(self, v):
        out_dict = dict()
        for pmat in self.sub_pmats.values():
            out_dict |= pmat.mv(v).to_dict()
        return PVector(layer_collection=self.layer_collection, dict_repr=out_dict)

    def solvePVec(self, x, *args, **kwargs):
        out_dict = dict()
        for prepr, pmat in self.sub_pmats.items():
            if (
                "solve" in kwargs
                and type(kwargs["solve"]) is dict
                and prepr in kwargs["solve"]
            ):
                kwargs_dispatch = kwargs | {"solve": kwargs["solve"][prepr]}
            else:
                kwargs_dispatch = kwargs
            out_dict |= pmat.solvePVec(x, *args, **kwargs_dispatch).to_dict()
        return PVector(layer_collection=self.layer_collection, dict_repr=out_dict)

    def solvePFMap(self, x, *args, **kwargs):
        out_dict = dict()
        for prepr, pmat in self.sub_pmats.items():
            if (
                "solve" in kwargs
                and type(kwargs["solve"]) is dict
                and prepr in kwargs["solve"]
            ):
                kwargs_dispatch = kwargs | {"solve": kwargs["solve"][prepr]}
            else:
                kwargs_dispatch = kwargs
            out_dict |= {
                k: v
                for k, _, v in pmat.solvePFMap(
                    x, *args, **kwargs_dispatch
                ).iter_by_layer()
            }
        return PFMapDense.from_dict(
            layer_collection=self.layer_collection,
            generator=self.generator,
            data_dict=out_dict,
        )

    def trace(self):
        return sum([pmat.trace() for pmat in self.sub_pmats.values()])

    def vTMv(self, v):
        return sum([pmat.vTMv(v) for pmat in self.sub_pmats.values()])

    def mapTMmap(self, pfmap, reduction="sum"):
        return sum(
            [
                pmat.mapTMmap(pfmap, reduction=reduction)
                for pmat in self.sub_pmats.values()
            ]
        )

    def __rmul__(self, x):
        return PMatMixed(
            self.layer_collection,
            self.generator,
            self.layer_collection_each,
            self.layer_map,
            {k: x * pmat for k, pmat in self.sub_pmats.items()},
        )

    def inv(self, regul=1e-8):
        return PMatMixed(
            self.layer_collection,
            self.generator,
            self.layer_collection_each,
            self.layer_map,
            {k: pmat.inv(regul) for k, pmat in self.sub_pmats.items()},
        )

    def pinv(self, atol=1e-8):
        return PMatMixed(
            layer_collection=self.layer_collection,
            generator=self.generator,
            layer_collection_each=self.layer_collection_each,
            layer_map=self.layer_map,
            sub_pmats={k: pmat.pinv(atol=atol) for k, pmat in self.sub_pmats.items()},
        )

    def __getstate__(self):
        return {
            "layer_collection": self.layer_collection,
            "layer_collection_each": self.layer_collection_each,
            "layer_map": self.layer_map,
            "sub_pmats": self.sub_pmats,
            "device": self.get_device(),
        }

    def __setstate__(self, state_dict):
        self.layer_collection = state_dict["layer_collection"]
        self.layer_collection_each = state_dict["layer_collection_each"]
        self.layer_map = state_dict["layer_map"]
        self.sub_pmats = state_dict["sub_pmats"]
        self.generator = DummyGenerator(state_dict["device"])
        if PMatEKFAC in self.sub_pmats.keys():
            self.update_diag = self.sub_pmats[PMatEKFAC].update_diag

    def to_torch(self):
        s = self.layer_collection.numel()
        M = None
        for layer_id, layer in self.layer_collection.layers.items():
            numel = layer.numel()
            start = self.layer_collection.p_pos[layer_id]
            block = self.sub_pmats[self.layer_map[layer_id]].get_block_torch(
                layer_id, layer
            )
            if M is None:
                M = torch.zeros((s, s), device=self.get_device(), dtype=block.dtype)

            M[start : start + numel, start : start + numel].add_(block)
        return M


class PMatEKFACBlockDiag(PMatMixed):
    """A mixed representation where EKFAC-table layers use EKFAC,
    and other layers use a block-diagonal matrix"""

    def __init__(self, layer_collection, generator, data=None, examples=None, **kwargs):
        pmm = PMatMixed.from_mapping(
            layer_collection,
            generator,
            data=data,
            examples=examples,
            default_representation=PMatBlockDiag,
            map_layers_to={
                LinearLayer: PMatEKFAC,
                Conv1dLayer: PMatEKFAC,
                Conv2dLayer: PMatEKFAC,
                EmbeddingLayer: PMatEKFAC,
            },
            **kwargs,
        )
        super().__init__(
            layer_collection,
            generator,
            pmm.layer_collection_each,
            pmm.layer_map,
            pmm.sub_pmats,
        )


class PMatEye(PMatAbstract):
    def __init__(self, layer_collection, scaling=torch.tensor(1.0), **kwargs):
        self.layer_collection = layer_collection
        self.scaling = scaling
        self.generator = None

    def solvePVec(self, v, regul=1e-8, solve="default"):
        if solve != "default":
            raise NotImplementedError
        solution = v.to_torch() / (self.scaling + regul)
        return PVector(layer_collection=v.layer_collection, vector_repr=solution)

    def vTMv(self, v):
        v_flat = v.to_torch()
        return self.scaling * torch.dot(v_flat, v_flat)

    def norm(self, ord=None):
        if ord is None or ord == "fro":
            return torch.abs(self.scaling) * torch.sqrt(
                torch.tensor(self.size(0), dtype=self.scaling.dtype)
            )
        elif ord in [-2, 2]:
            return torch.abs(self.scaling)
        else:
            raise RuntimeError(f"ord {ord} not supported")

    def mv(self, v):
        v_flat = v.to_torch() * self.scaling
        return PVector(v.layer_collection, vector_repr=v_flat)

    def trace(self):
        return self.scaling * self.size(0)

    def get_device(self):
        return self.scaling.device

    def get_diag(self):
        return self.scaling * torch.ones(
            self.size(0), dtype=self.scaling.dtype, device=self.scaling.device
        )

    def to_torch(self):
        return self.scaling * torch.eye(
            self.size(0), dtype=self.scaling.dtype, device=self.scaling.device
        )

    def __rmul__(self, x):
        return PMatEye(
            layer_collection=self.layer_collection,
            scaling=x * self.scaling,
        )

    def inv(self, regul=1e-8):
        return PMatEye(
            layer_collection=self.layer_collection,
            scaling=(self.scaling + regul) ** -1,
        )

    def pinv(self, atol=1e-8):
        return PMatEye(
            layer_collection=self.layer_collection,
            scaling=self.scaling**-1 if self.scaling > atol else torch.tensor(0.0),
        )


def bdot(A, B):
    """
    batched dot product
    """
    return torch.matmul(A.unsqueeze(1), B.unsqueeze(2)).squeeze(1).squeeze(1)
