from abc import ABC, abstractmethod

import torch

from nngeometry.layercollection import LayerCollection
from nngeometry.maths import kronecker


class PBlock(ABC):
    """Abstract representation of a single parameter-space matrix block."""

    backend_init_repr = "abstract"

    @abstractmethod
    def __init__(self, data, layer):
        self.layer = layer

    @abstractmethod
    def to_torch(self):
        raise NotImplementedError

    @abstractmethod
    def trace(self):
        raise NotImplementedError

    @abstractmethod
    def get_diag(self):
        raise NotImplementedError

    @abstractmethod
    def norm(self, ord=None):  # noqa: A002
        raise NotImplementedError

    @abstractmethod
    def get_device(self):
        raise NotImplementedError

    @abstractmethod
    def mv(self, vector):
        raise NotImplementedError

    @abstractmethod
    def solvePVec(self, vector, regul=1e-8, solve="solve"):
        raise NotImplementedError

    def solvePFMap(self, values, regul=1e-8, solve="solve", **kwargs):
        weight_shape = self.layer.weight.size
        leading_shape = values[0].shape[: -len(weight_shape)]
        flattened_weight = values[0].reshape(-1, *weight_shape)
        flattened_bias = (
            values[1].reshape(-1, *self.layer.bias.size)
            if self.layer.has_bias()
            else None
        )
        solutions = [
            self.solvePVec(
                (
                    (weight_part,)
                    if flattened_bias is None
                    else (weight_part, flattened_bias[index])
                ),
                regul=regul,
                solve=solve,
                **kwargs,
            )
            for index, weight_part in enumerate(flattened_weight)
        ]
        return tuple(
            torch.stack([solution[index] for solution in solutions]).reshape(
                *leading_shape, *solutions[0][index].shape
            )
            for index in range(len(solutions[0]))
        )

    def mapTMmap(self, values, reduction="sum"):
        leading_shape = values[0].shape[:2]
        flattened_values = [value.reshape(-1, *value.shape[2:]) for value in values]
        quadratic = torch.stack(
            [
                self.vTMv(tuple(value[index] for value in flattened_values))
                for index in range(flattened_values[0].size(0))
            ]
        ).view(*leading_shape)
        if reduction == "sum":
            return quadratic.sum(dim=0)
        if reduction == "diag":
            return quadratic
        raise NotImplementedError

    def inv(self, regul=1e-8):
        raise NotImplementedError

    def mm(self, other):
        raise NotImplementedError


class PBlockDense(PBlock):
    """Dense representation of the block associated with one layer."""

    backend_init_repr = "dense"

    def __init__(self, data, layer, **kwargs):
        super().__init__(data, layer=layer)
        self.data = data.data if isinstance(data, PBlockDense) else data

    def to_torch(self, split_weight_bias=True):
        return self.data

    def trace(self):
        return torch.trace(self.data)

    def get_diag(self, split_weight_bias=True):
        return torch.diag(self.data)

    def norm(self, ord=None):  # noqa: A002
        return torch.linalg.norm(self.data, ord=ord)

    def get_device(self):
        return self.data.device

    def mv(self, vector):
        layer = self.layer
        if layer is None or not isinstance(vector, (tuple, list)):
            return torch.mv(self.data, vector)
        weight = vector[0]
        values = weight.reshape(-1)
        if layer.has_bias():
            values = torch.cat([values, vector[1].reshape(-1)])
        result = torch.mv(self.data, values)
        weight_size = layer.weight.numel()
        output = (result[:weight_size].view(*layer.weight.size),)
        if layer.has_bias():
            output += (result[weight_size:].view(*layer.bias.size),)
        return output

    def vTMv(self, vector):
        values = torch.cat([part.reshape(-1) for part in vector])
        return torch.dot(torch.mv(self.data, values), values)

    def solvePVec(self, vector, regul=1e-8, solve="solve"):
        if callable(solve):
            solve_fn = solve
        elif solve in ("solve", "default"):
            solve_fn = torch.linalg.solve
        else:
            raise NotImplementedError
        regularized = self.data + regul * torch.eye(
            self.data.size(0), device=self.data.device, dtype=self.data.dtype
        )
        if isinstance(vector, (tuple, list)):
            weight = vector[0]
            weight_shape = self.layer.weight.size
            leading_shape = weight.shape[: -len(weight_shape)]
            values = weight.reshape(-1, self.layer.weight.numel())
            if self.layer.has_bias():
                bias = vector[1]
                values = torch.cat(
                    [values, bias.reshape(-1, self.layer.bias.numel())], dim=1
                )
            solution = solve_fn(regularized, values.t()).t()
            weight_solution = solution[:, : self.layer.weight.numel()].reshape(
                *leading_shape, *weight_shape
            )
            result = (weight_solution,)
            if self.layer.has_bias():
                result += (
                    solution[:, self.layer.weight.numel() :].reshape(
                        *leading_shape, *self.layer.bias.size
                    ),
                )
            return result
        return solve_fn(regularized, vector)

    def inv(self, regul=1e-8):
        return PBlockDense(
            torch.linalg.inv(
                self.data
                + regul
                * torch.eye(
                    self.data.size(0),
                    device=self.data.device,
                    dtype=self.data.dtype,
                )
            ),
            layer=self.layer,
        )

    def mm(self, other):
        return PBlockDense(torch.mm(self.data, other.to_torch()), layer=self.layer)

    def __add__(self, other):
        return PBlockDense(self.data + other.to_torch(), layer=self.layer)

    def __sub__(self, other):
        return PBlockDense(self.data - other.to_torch(), layer=self.layer)

    def __rmul__(self, value):
        return PBlockDense(value * self.data, layer=self.layer)


class PBlockKFAC(PBlock):
    """Kronecker-factored representation of a single layer block."""

    backend_init_repr = "kfac"

    def __init__(self, data, layer, **kwargs):
        a, g = tuple(data)
        super().__init__(data, layer=layer)
        self.a = a
        self.g = g

    def to_torch(self, split_weight_bias=True):
        if split_weight_bias and self.layer.has_bias():
            return torch.cat(
                [
                    torch.cat(
                        [
                            kronecker(
                                self.g,
                                self.a[:-1, :-1],
                                transpose=self.layer.transposed,
                            ),
                            kronecker(
                                self.g,
                                self.a[:-1, -1:],
                                transpose=self.layer.transposed,
                            ),
                        ],
                        dim=1,
                    ),
                    torch.cat(
                        [
                            kronecker(
                                self.g,
                                self.a[-1:, :-1],
                                transpose=self.layer.transposed,
                            ),
                            kronecker(
                                self.g,
                                self.a[-1:, -1:],
                                transpose=self.layer.transposed,
                            ),
                        ],
                        dim=1,
                    ),
                ],
                dim=0,
            )
        return kronecker(self.g, self.a, transpose=self.layer.transposed)

    def trace(self):
        return torch.trace(self.a) * torch.trace(self.g)

    def get_diag(self, split_weight_bias=True):
        layer = self.layer
        if layer is None:
            return torch.diag(self.g).view(-1, 1) * torch.diag(self.a).view(1, -1)
        a, g = (self.g, self.a) if layer.transposed else (self.a, self.g)
        diag = torch.diag(g).view(-1, 1) * torch.diag(a).view(1, -1)
        if split_weight_bias and layer.has_bias():
            return torch.cat([diag[:, :-1].reshape(-1), diag[:, -1:].reshape(-1)])
        return diag.reshape(-1)

    def norm(self, ord=None):  # noqa: A002
        return torch.linalg.norm(self.a, ord=ord) * torch.linalg.norm(self.g, ord=ord)

    def get_device(self):
        return self.a.device

    def mv(self, vector):
        layer = self.layer
        a, g = (self.g, self.a) if layer.transposed else (self.a, self.g)
        weight = vector[0]
        shape = weight.size()
        values = weight.view(shape[0], -1)
        if layer.has_bias():
            values = torch.cat([values, vector[1].unsqueeze(1)], dim=1)
        result = torch.mm(torch.mm(g, values), a)
        if layer.has_bias():
            return result[:, :-1].contiguous().view(*shape), result[:, -1].contiguous()
        return (result.view(*shape),)

    def solvePVec(self, vector, regul=1e-8, solve="default", use_pi=True):
        layer = self.layer
        if solve not in ("default", "solve"):
            raise NotImplementedError

        a, g = (self.g, self.a) if layer.transposed else (self.a, self.g)
        if use_pi:
            pi = (torch.trace(a) / torch.trace(g) * g.size(0) / a.size(0)) ** 0.5
        else:
            pi = 1
        a_reg = a + regul**0.5 * pi * torch.eye(
            a.size(0), device=a.device, dtype=a.dtype
        )
        g_reg = g + regul**0.5 / pi * torch.eye(
            g.size(0), device=g.device, dtype=g.dtype
        )

        weight = vector[0]
        weight_shape = layer.weight.size
        values = weight.reshape(weight.shape[0], -1)
        if layer.has_bias():
            values = torch.cat([values, vector[1].unsqueeze(1)], dim=1)
        solve_g, _, _, _ = torch.linalg.lstsq(g_reg, values)
        solution, _, _, _ = torch.linalg.lstsq(a_reg, solve_g.t())
        solution = solution.t()
        weight_solution = solution[:, :-1] if layer.has_bias() else solution
        weight_solution = weight_solution.contiguous().reshape(*weight_shape)
        if layer.has_bias():
            return (
                weight_solution,
                solution[:, -1].contiguous(),
            )
        return (weight_solution,)

    def vTMv(self, vector):
        layer = self.layer
        weight = vector[0]
        values = weight.view(weight.size(0), -1)
        if layer.has_bias():
            values = torch.cat([values, vector[1].unsqueeze(1)], dim=1)
        a, g = (self.g, self.a) if layer.transposed else (self.a, self.g)
        return torch.sum(torch.mm(torch.mm(g, values), a) * values)

    def inv(self, regul=1e-8, use_pi=True):
        if use_pi:
            pi = (
                torch.trace(self.a)
                / torch.trace(self.g)
                * self.g.size(0)
                / self.a.size(0)
            ) ** 0.5
        else:
            pi = 1
        inv_a = torch.linalg.inv(
            self.a
            + pi
            * regul**0.5
            * torch.eye(self.a.size(0), device=self.a.device, dtype=self.a.dtype)
        )
        inv_g = torch.linalg.inv(
            self.g
            + regul**0.5
            / pi
            * torch.eye(self.g.size(0), device=self.g.device, dtype=self.g.dtype)
        )
        return PBlockKFAC((inv_a, inv_g), layer=self.layer)

    def pow(self, power, regul=1e-8, use_pi=True):
        if use_pi:
            pi = (
                torch.trace(self.a)
                / torch.trace(self.g)
                * self.g.size(0)
                / self.a.size(0)
            ) ** 0.5
        else:
            pi = 1
        pow_a = torch.linalg.matrix_power(
            self.a
            + pi
            * regul**0.5
            * torch.eye(self.a.size(0), device=self.a.device, dtype=self.a.dtype),
            power,
        )
        pow_g = torch.linalg.matrix_power(
            self.g
            + regul**0.5
            / pi
            * torch.eye(self.g.size(0), device=self.g.device, dtype=self.g.dtype),
            power,
        )
        return PBlockKFAC((pow_a, pow_g), layer=self.layer)

    def mm(self, other):
        return PBlockKFAC(
            (torch.mm(self.a, other.a), torch.mm(self.g, other.g)), layer=self.layer
        )

    def __add__(self, other):
        if not isinstance(other, PBlockKFAC):
            return NotImplementedError
        if torch.equal(self.a, other.a):
            return PBlockKFAC((self.a, self.g + other.g), layer=self.layer)
        if torch.equal(self.g, other.g):
            return PBlockKFAC((self.a + other.a, self.g), layer=self.layer)
        raise NotImplementedError(
            "Adding KFAC blocks requires a shared Kronecker factor"
        )

    def __sub__(self, other):
        if not isinstance(other, PBlockKFAC):
            return NotImplementedError
        if torch.equal(self.a, other.a):
            return PBlockKFAC((self.a, self.g - other.g), layer=self.layer)
        if torch.equal(self.g, other.g):
            return PBlockKFAC((self.a - other.a, self.g), layer=self.layer)
        raise NotImplementedError(
            "Subtracting KFAC blocks requires a shared Kronecker factor"
        )

    def __rmul__(self, value):
        return PBlockKFAC((value * self.a, self.g), layer=self.layer)

    def compute_eigendecomposition(self, impl="eigh"):
        if impl != "eigh":
            raise NotImplementedError
        return (
            torch.linalg.eigh(self.a),
            torch.linalg.eigh(self.g),
        )


class PBlockEKFAC(PBlock):
    """Eigenvalue-corrected Kronecker block for one layer."""

    backend_init_repr = "kfac"

    def __init__(
        self,
        data,
        layer,
        from_backend=False,
        eigendecomposition=None,
        **kwargs,
    ):
        evecs, diag = tuple(data)
        if from_backend:
            if eigendecomposition is None:
                eigendecomposition = torch.linalg.eigh
            a, g = evecs, diag
            evals_a, evecs_a = eigendecomposition(a)
            evals_g, evecs_g = eigendecomposition(g)
            diag = evals_a[:, None] * evals_g[None, :]
            diag = diag if layer.transposed else diag.t()
            evecs = (evecs_a, evecs_g)
        super().__init__((evecs, diag), layer=layer)
        self.evecs = evecs
        self.diag = diag

    def to_torch(self, split_weight_bias=True):
        kfe = self.get_KFE(split_weight_bias=split_weight_bias)
        return torch.mm(kfe, torch.mm(torch.diag(self.diag.reshape(-1)), kfe.t()))

    def get_KFE(self, split_weight_bias=True):
        layer = self.layer
        evecs_a, evecs_g = self.evecs
        if split_weight_bias and layer.has_bias():
            return torch.cat(
                [
                    kronecker(evecs_g, evecs_a[:-1, :], transpose=layer.transposed),
                    kronecker(evecs_g, evecs_a[-1:, :], transpose=layer.transposed),
                ],
                dim=0,
            )
        return kronecker(evecs_g, evecs_a, transpose=layer.transposed)

    def trace(self):
        return self.diag.sum()

    def get_device(self):
        return self.diag.device

    def get_KFE_diag(self):
        return self.diag.reshape(-1)

    @staticmethod
    def update_diag(pmatblockdiag, examples):
        """Update EKFAC blocks in the PMatBlockDiag this method is bound to."""
        layer_ids = [
            layer_id
            for layer_id, block in pmatblockdiag.data.items()
            if isinstance(block, PBlockEKFAC)
        ]
        layer_collection = LayerCollection()
        for layer_id in layer_ids:
            layer_collection.add_layer(
                layer_id, pmatblockdiag.layer_collection.layers[layer_id]
            )
        evecs = {layer_id: pmatblockdiag.data[layer_id].evecs for layer_id in layer_ids}
        diags = pmatblockdiag.generator.get_kfe_diag(
            evecs, examples, layer_collection=layer_collection
        )
        for layer_id in layer_ids:
            pmatblockdiag.data[layer_id] = PBlockEKFAC(
                (evecs[layer_id], diags[layer_id]),
                layer=pmatblockdiag.layer_collection.layers[layer_id],
            )
        pmatblockdiag._kfac_coefficients = False

    def get_diag(self, split_weight_bias=True):
        return torch.diag(self.to_torch(split_weight_bias=split_weight_bias))

    def mv(self, vector):
        layer = self.layer
        evecs_a, evecs_g = self.evecs
        if layer.transposed:
            evecs_a, evecs_g = evecs_g, evecs_a
        weight = vector[0]
        shape = weight.size()
        values = weight.view(shape[0], -1)
        if layer.has_bias():
            values = torch.cat([values, vector[1].unsqueeze(1)], dim=1)
        projected = torch.mm(torch.mm(evecs_g.t(), values), evecs_a)
        diag = self.diag.reshape(projected.size())
        result = torch.mm(torch.mm(evecs_g, projected * diag), evecs_a.t())
        if layer.has_bias():
            return (
                result[:, :-1].contiguous().view(*shape),
                result[:, -1].contiguous(),
            )
        return (result.view(*shape),)

    def vTMv(self, vector):
        layer = self.layer
        evecs_a, evecs_g = self.evecs
        if layer.transposed:
            evecs_a, evecs_g = evecs_g, evecs_a
        weight = vector[0]
        values = weight.view(weight.size(0), -1)
        if layer.has_bias():
            values = torch.cat([values, vector[1].unsqueeze(1)], dim=1)
        projected = torch.mm(torch.mm(evecs_g.t(), values), evecs_a)
        return torch.sum(projected.square() * self.diag.reshape(projected.size()))

    def solvePVec(self, vector, regul=1e-8, solve="default"):
        layer = self.layer
        if solve not in ("default", "lstsq"):
            raise NotImplementedError
        evecs_a, evecs_g = self.evecs
        if layer.transposed:
            evecs_a, evecs_g = evecs_g, evecs_a
        weight = vector[0]
        shape = weight.size()
        values = weight.view(shape[0], -1)
        if layer.has_bias():
            values = torch.cat([values, vector[1].unsqueeze(1)], dim=1)
        projected = torch.mm(torch.mm(evecs_g.t(), values), evecs_a)
        diag = self.diag.reshape(projected.size())
        if solve == "default":
            projected = projected / (diag + regul)
        else:
            projected = torch.where(diag <= regul, 0, projected / diag)
        result = torch.mm(torch.mm(evecs_g, projected), evecs_a.t())
        if layer.has_bias():
            return (
                result[:, :-1].contiguous().view(*shape),
                result[:, -1].contiguous(),
            )
        return (result.view(*shape),)

    def solvePFMap(self, values, regul=1e-8, solve="default"):
        layer = self.layer
        if solve not in ("default", "lstsq"):
            raise NotImplementedError
        evecs_a, evecs_g = self.evecs
        if layer.transposed:
            evecs_a, evecs_g = evecs_g, evecs_a
        shape = values[0].size()
        weight = values[0].view(shape[0], shape[1], shape[2], -1)
        if layer.has_bias():
            weight = torch.cat([weight, values[1].unsqueeze(3)], dim=3)
        projected = torch.einsum("ijkl,ka,lb->ijab", weight, evecs_g, evecs_a)
        diag = self.diag.reshape(1, 1, *projected.shape[-2:])
        if solve == "default":
            projected = projected / (diag + regul)
        else:
            projected = torch.where(diag <= regul, 0, projected / diag)
        result = torch.einsum("ijkl,ak,bl->ijab", projected, evecs_g, evecs_a)
        if layer.has_bias():
            return result[:, :, :, :-1].contiguous(), result[:, :, :, -1].contiguous()
        return (result,)

    def pow(self, power, regul=1e-8, impl="default"):
        if impl == "default":
            diag = (self.diag + regul) ** power
        elif impl == "lstsq":
            diag = torch.where(self.diag <= regul, 0, self.diag**power)
        else:
            raise NotImplementedError
        return PBlockEKFAC((self.evecs, diag), layer=self.layer)

    def mapTMmap(self, values, reduction="sum"):
        layer = self.layer
        evecs_a, evecs_g = self.evecs
        if layer.transposed:
            evecs_a, evecs_g = evecs_g, evecs_a
        shape = values[0].size()
        weight = values[0].view(shape[0], shape[1], shape[2], -1)
        if layer.has_bias():
            weight = torch.cat([weight, values[1].unsqueeze(3)], dim=3)
        projected = torch.einsum("ijkl,ka,lb->ijab", weight, evecs_g, evecs_a)
        projected = projected.reshape(shape[0] * shape[1], -1) ** 2
        quadratic = torch.mv(projected, self.diag.reshape(-1)).view(shape[:2])
        if reduction == "sum":
            return quadratic.sum(dim=0)
        if reduction == "diag":
            return quadratic
        raise NotImplementedError

    def norm(self, ord=None):  # noqa: A002
        values = self.diag.reshape(-1)
        if ord is None or ord == "fro":
            return torch.linalg.vector_norm(values)
        if ord == 2:
            return values.max()
        if ord == -2:
            return values.min()
        raise RuntimeError(f"Order {ord} not supported.")

    def __add__(self, other):
        if not isinstance(other, PBlockEKFAC):
            return NotImplementedError
        same_basis = all(
            torch.equal(left, right) for left, right in zip(self.evecs, other.evecs)
        )
        if not same_basis:
            raise NotImplementedError(
                "Adding EKFAC blocks requires a shared eigenbasis"
            )
        return PBlockEKFAC((self.evecs, self.diag + other.diag), layer=self.layer)

    def __sub__(self, other):
        if not isinstance(other, PBlockEKFAC):
            return NotImplementedError
        same_basis = all(
            torch.equal(left, right) for left, right in zip(self.evecs, other.evecs)
        )
        if not same_basis:
            raise NotImplementedError(
                "Subtracting EKFAC blocks requires a shared eigenbasis"
            )
        return PBlockEKFAC((self.evecs, self.diag - other.diag), layer=self.layer)

    def __rmul__(self, value):
        return PBlockEKFAC((self.evecs, value * self.diag), layer=self.layer)


class PBlockQuasiDiag(PBlock):
    """Quasi-diagonal block for one layer, including weight-bias terms."""

    backend_init_repr = "quasidiag"

    def __init__(self, data, layer, **kwargs):
        diag, cross = tuple(data)
        super().__init__(data, layer=layer)
        self.diag = diag
        self.cross = cross

    def to_torch(self, split_weight_bias=True):
        layer = self.layer
        block = torch.diag(self.diag)
        if self.cross is not None:
            weight_size = layer.weight.numel()
            output_size = layer.bias.numel()
            cross = self.cross.reshape(output_size, -1)
            block_bias = torch.zeros(
                (weight_size, output_size),
                device=self.diag.device,
                dtype=self.diag.dtype,
            )
            output_indices = torch.arange(output_size, device=self.diag.device)
            output_indices = output_indices.repeat_interleave(
                weight_size // output_size
            )
            block_bias[
                torch.arange(weight_size, device=self.diag.device), output_indices
            ] = cross.reshape(-1)
            block[:weight_size, weight_size:] = block_bias
            block[weight_size:, :weight_size] = block_bias.t()
        return block

    def trace(self):
        return self.diag.sum()

    def get_diag(self, split_weight_bias=True):
        return self.diag

    def norm(self, ord=None):  # noqa: A002
        if ord is None or ord == "fro":
            norm2 = torch.dot(self.diag, self.diag)
            if self.cross is not None:
                norm2 += 2 * torch.sum(self.cross**2)
            return norm2.sqrt()
        raise RuntimeError(f"Order {ord} not supported.")

    def __add__(self, other):
        if not isinstance(other, PBlockQuasiDiag):
            return NotImplementedError
        cross = (
            None
            if self.cross is None and other.cross is None
            else (0 if self.cross is None else self.cross)
            + (0 if other.cross is None else other.cross)
        )
        return PBlockQuasiDiag((self.diag + other.diag, cross), layer=self.layer)

    def __sub__(self, other):
        if not isinstance(other, PBlockQuasiDiag):
            return NotImplementedError
        cross = (
            None
            if self.cross is None and other.cross is None
            else (0 if self.cross is None else self.cross)
            - (0 if other.cross is None else other.cross)
        )
        return PBlockQuasiDiag((self.diag - other.diag, cross), layer=self.layer)

    def __rmul__(self, value):
        cross = None if self.cross is None else value * self.cross
        return PBlockQuasiDiag((value * self.diag, cross), layer=self.layer)

    def get_device(self):
        return self.diag.device

    def mv(self, vector):
        layer = self.layer
        weight = vector[0]
        weight_size = layer.weight.numel()
        mv_weight = self.diag[:weight_size].view_as(weight) * weight
        if not layer.has_bias():
            return (mv_weight,)

        bias = vector[1]
        cross = self.cross.view_as(weight)
        cross_bias = cross * bias.view(-1, *([1] * (weight.dim() - 1)))
        mv_weight = mv_weight + cross_bias
        mv_bias = self.diag[weight_size:] * bias
        mv_bias = mv_bias + (cross * weight).reshape(bias.numel(), -1).sum(dim=1)
        return mv_weight, mv_bias

    def vTMv(self, vector):
        layer = self.layer
        weight = vector[0]
        weight_size = layer.weight.numel()
        mv_weight = self.diag[:weight_size] * weight.reshape(-1)
        result = 0
        if layer.has_bias():
            bias = vector[1]
            bias_diag = self.diag[weight_size:]
            cross = self.cross
            mv_bias = bias_diag * bias.reshape(-1)
            mv_bias += (cross * weight).reshape(bias.numel(), -1).sum(dim=1)
            if cross.dim() == 2:
                mv_weight += (cross * bias.reshape(-1, 1)).reshape(-1)
            elif cross.dim() == 4:
                mv_weight += (cross * bias.reshape(-1, 1, 1, 1)).reshape(-1)
            else:
                raise NotImplementedError
            result += torch.dot(mv_bias, bias.reshape(-1))
        result += torch.dot(mv_weight, weight.reshape(-1))
        return result

    def solvePVec(self, vector, regul=1e-8, solve="default"):
        layer = self.layer
        if solve not in ("default", "solve"):
            raise NotImplementedError

        weight = vector[0]
        weight_size = layer.weight.numel()
        weight_shape = layer.weight.size

        if not layer.has_bias():
            weight_diag = self.diag[:weight_size].view_as(weight) + regul
            return (weight / weight_diag,)

        output_size = layer.bias.numel()
        weight_diag = self.diag[:weight_size].view(weight_shape)
        weight_diag = weight_diag.reshape(output_size, -1)
        weight_diag = weight_diag + regul
        values_weight = weight.reshape(output_size, -1)
        bias = vector[1]
        values_bias = bias.reshape(output_size)
        cross = self.cross.reshape(output_size, -1)
        bias_diag = self.diag[weight_size:] + regul
        schur = bias_diag - (cross**2 / weight_diag).sum(dim=1)
        result_bias = (
            values_bias - (cross / weight_diag * values_weight).sum(dim=1)
        ) / schur
        result_weight = (values_weight - result_bias.unsqueeze(1) * cross) / weight_diag
        return result_weight.reshape_as(weight), result_bias.reshape_as(bias)
