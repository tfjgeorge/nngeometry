from abc import ABC, abstractmethod

import torch

from nngeometry.layercollection import LayerCollection
from nngeometry.maths import kronecker
from nngeometry.object.map import PFMapBlockDense, PFMapBlockFactored
from nngeometry.object.vector import PVectorBlock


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
    def nelement(self):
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
        if isinstance(values, PFMapBlockFactored):
            values = PFMapBlockDense(values.to_tuple(), layer=self.layer)
        weight_shape = self.layer.weight.size
        value_block = (
            values
            if isinstance(values, PFMapBlockDense)
            else PFMapBlockDense(values, self.layer)
        )
        leading_shape = value_block.weight.shape[: -len(weight_shape)]
        flattened_weight = value_block.weight.reshape(-1, *weight_shape)
        flattened_bias = (
            value_block.bias.reshape(-1, *self.layer.bias.size)
            if self.layer.has_bias()
            else None
        )
        solutions = [
            self.solvePVec(
                PVectorBlock(
                    (
                        (weight_part,)
                        if flattened_bias is None
                        else (weight_part, flattened_bias[index])
                    ),
                    layer=self.layer,
                ),
                regul=regul,
                solve=solve,
                **kwargs,
            )
            for index, weight_part in enumerate(flattened_weight)
        ]
        result_weight = torch.stack(
            [solution.weight for solution in solutions]
        ).reshape(*leading_shape, *solutions[0].weight.shape)
        result = (result_weight,)
        if self.layer.has_bias():
            result_bias = torch.stack(
                [solution.bias for solution in solutions]
            ).reshape(*leading_shape, *solutions[0].bias.shape)
            result = (result_weight, result_bias)
        return PFMapBlockDense(result, layer=self.layer)

    def mapTMmap(self, values, reduction="sum"):
        if (
            isinstance(values, PFMapBlockFactored)
            and not values._supports_factored_operations
        ):
            values = values._dense_block()
        if isinstance(values, PFMapBlockFactored):
            outputs, examples = values.output_gradients.shape[:2]
            quadratic = []
            for output_index in range(outputs):
                per_example = []
                for example_index in range(examples):
                    grad = torch.einsum(
                        "sc,sa->ca",
                        values.output_gradients[output_index, example_index],
                        values.activations[example_index],
                    )
                    if self.layer.transposed:
                        grad = grad.transpose(-1, -2)
                    if self.layer.has_bias():
                        components = (
                            grad[..., :-1].reshape(*self.layer.weight.size),
                            grad[..., -1].reshape(*self.layer.bias.size),
                        )
                    else:
                        components = (grad.reshape(*self.layer.weight.size),)
                    per_example.append(
                        self.vTMv(PVectorBlock(components, layer=self.layer))
                    )
                quadratic.append(torch.stack(per_example))
            quadratic = torch.stack(quadratic)
            if reduction == "sum":
                return quadratic.sum(dim=0)
            if reduction == "diag":
                return quadratic
            raise NotImplementedError
        leading_shape = values.weight.shape[:2]
        flattened_values = [
            value.reshape(-1, *value.shape[2:]) for value in values.to_tuple()
        ]
        quadratic = torch.stack(
            [
                self.vTMv(
                    PVectorBlock(
                        tuple(value[index] for value in flattened_values),
                        layer=self.layer,
                    )
                )
                for index in range(flattened_values[0].size(0))
            ]
        ).view(*leading_shape)
        if reduction == "sum":
            return quadratic.sum(dim=0)
        if reduction == "diag":
            return quadratic
        raise NotImplementedError

    def mmap(self, values):
        value_tensor = values.to_torch()
        leading_shape = value_tensor.shape[:-1]
        flattened_values = value_tensor.reshape(-1, value_tensor.size(-1))
        transformed = [
            self.mv(PVectorBlock.from_tensor(value, layer=self.layer)).to_torch()
            for value in flattened_values
        ]
        return PFMapBlockDense.from_tensor(
            torch.stack(transformed).reshape(*leading_shape, -1), layer=self.layer
        )

    def inv(self, regul=1e-8):
        raise NotImplementedError

    def pinv(self, atol=1e-8):
        return PBlockDense(
            torch.linalg.pinv(self.to_torch(), atol=atol), layer=self.layer
        )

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

    def nelement(self):
        return self.data.numel()

    def trace(self):
        return torch.trace(self.data)

    def get_diag(self, split_weight_bias=True):
        return torch.diag(self.data)

    def norm(self, ord=None):  # noqa: A002
        return torch.linalg.norm(self.data, ord=ord)

    def get_device(self):
        return self.data.device

    def mv(self, vector):
        result = torch.mv(self.data, vector.to_torch().reshape(-1))
        return PVectorBlock.from_tensor(result, layer=self.layer)

    def vTMv(self, vector):
        values = vector.to_torch().reshape(-1)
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
        leading_shape = vector.weight.shape[: -len(self.layer.weight.size)]
        values = vector.to_torch().reshape(-1, self.data.size(0))
        solution = solve_fn(regularized, values.t()).t()
        dense_solution = solution.reshape(*leading_shape, self.data.size(0))
        return PVectorBlock.from_tensor(dense_solution, layer=self.layer)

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
        if not isinstance(other, PBlockDense):
            raise NotImplementedError
        return PBlockDense(torch.mm(self.data, other.to_torch()), layer=self.layer)

    def __add__(self, other):
        return PBlockDense(self.data + other.to_torch(), layer=self.layer)

    def __sub__(self, other):
        return PBlockDense(self.data - other.to_torch(), layer=self.layer)

    def __rmul__(self, value):
        return PBlockDense(value * self.data, layer=self.layer)


class PBlockDiag(PBlock):
    """Diagonal representation of the block associated with one layer."""

    backend_init_repr = "diag"

    def __init__(self, data, layer, **kwargs):
        super().__init__(data, layer=layer)
        self.data = data.data if isinstance(data, PBlockDiag) else data

    def to_torch(self, split_weight_bias=True):
        return torch.diag(self.data)

    def nelement(self):
        return self.data.numel()

    def trace(self):
        return self.data.sum()

    def get_diag(self, split_weight_bias=True):
        return self.data

    def norm(self, ord=None):  # noqa: A002
        if ord is None or ord == "fro":
            return torch.linalg.vector_norm(self.data)
        if ord == 2:
            return self.data.abs().max()
        if ord == -2:
            return self.data.abs().min()
        raise RuntimeError(f"Order {ord} not supported.")

    def get_device(self):
        return self.data.device

    def mv(self, vector):
        result = vector.to_torch() * self.data
        return PVectorBlock.from_tensor(result, layer=self.layer)

    def vTMv(self, vector):
        values = vector.to_torch()
        return torch.dot(values.reshape(-1), (values * self.data).reshape(-1))

    def solvePVec(self, vector, regul=1e-8, solve="default"):
        if solve not in ("default", "solve"):
            raise NotImplementedError
        result = vector.to_torch() / (self.data + regul)
        return PVectorBlock.from_tensor(result, layer=self.layer)

    def inv(self, regul=1e-8):
        return PBlockDiag(1 / (self.data + regul), layer=self.layer)

    def pinv(self, atol=1e-8):
        return PBlockDiag(
            torch.where(self.data > atol, self.data.reciprocal(), 0), layer=self.layer
        )

    def pow(self, power, regul=1e-8):
        return PBlockDiag((self.data + regul) ** power, layer=self.layer)

    def mm(self, other):
        if not isinstance(other, PBlockDiag):
            raise NotImplementedError
        return PBlockDiag(self.data * other.data, layer=self.layer)

    def __add__(self, other):
        if not isinstance(other, PBlockDiag):
            raise NotImplementedError
        return PBlockDiag(self.data + other.data, layer=self.layer)

    def __sub__(self, other):
        if not isinstance(other, PBlockDiag):
            raise NotImplementedError
        return PBlockDiag(self.data - other.data, layer=self.layer)

    def __rmul__(self, value):
        return PBlockDiag(value * self.data, layer=self.layer)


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

    def nelement(self):
        return self.a.numel() + self.g.numel()

    def trace(self):
        return torch.trace(self.a) * torch.trace(self.g)

    def get_diag(self, split_weight_bias=True):
        a, g = (self.g, self.a) if self.layer.transposed else (self.a, self.g)
        diag = torch.diag(g).view(-1, 1) * torch.diag(a).view(1, -1)
        if split_weight_bias and self.layer.has_bias():
            return torch.cat([diag[:, :-1].reshape(-1), diag[:, -1:].reshape(-1)])
        return diag.reshape(-1)

    def norm(self, ord=None):  # noqa: A002
        return torch.linalg.norm(self.a, ord=ord) * torch.linalg.norm(self.g, ord=ord)

    def get_device(self):
        return self.a.device

    def mv(self, vector):
        a, g = (self.g, self.a) if self.layer.transposed else (self.a, self.g)
        values = vector.to_torch_homogeneous()
        result = torch.mm(torch.mm(g, values), a)
        return PVectorBlock.from_tensor_homogeneous(result, layer=self.layer)

    def mmap(self, values):
        if (
            isinstance(values, PFMapBlockFactored)
            and not values._supports_factored_operations
        ):
            values = values._dense_block()
        if isinstance(values, PFMapBlockFactored):
            activations = values.activations
            if self.layer.transposed:
                activation_factor = self.a.t()
                gradient_factor = self.g
            else:
                activation_factor = self.a
                gradient_factor = self.g.t()
            transformed_activations = torch.mm(
                activations.reshape(-1, activations.size(-1)), activation_factor
            ).reshape(*activations.shape[:-1], -1)
            output_gradients = torch.mm(
                values.output_gradients.reshape(-1, values.output_gradients.size(-1)),
                gradient_factor,
            ).reshape(*values.output_gradients.shape[:-1], -1)
            return PFMapBlockFactored(
                (transformed_activations, output_gradients), layer=self.layer
            )

        values_homogeneous = values.to_torch_homogeneous()
        row_factor, column_factor = (
            (self.a, self.g) if self.layer.transposed else (self.g, self.a)
        )
        result = torch.einsum(
            "...kl,ck,la->...ca",
            values_homogeneous,
            row_factor,
            column_factor,
        )
        return PFMapBlockDense.from_tensor_homogeneous(result, layer=self.layer)

    def solvePVec(self, vector, regul=1e-8, solve="default", use_pi=True):
        if solve not in ("default", "solve"):
            raise NotImplementedError

        a, g = (self.g, self.a) if self.layer.transposed else (self.a, self.g)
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

        values = vector.to_torch_homogeneous()
        solve_g, _, _, _ = torch.linalg.lstsq(g_reg, values)
        solution, _, _, _ = torch.linalg.lstsq(a_reg, solve_g.t())
        solution = solution.t()
        return PVectorBlock.from_tensor_homogeneous(solution, layer=self.layer)

    def vTMv(self, vector):
        values = vector.to_torch_homogeneous()
        a, g = (self.g, self.a) if self.layer.transposed else (self.a, self.g)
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
        if not isinstance(other, PBlockKFAC):
            raise NotImplementedError
        return PBlockKFAC(
            (torch.mm(self.a, other.a), torch.mm(self.g, other.g)), layer=self.layer
        )

    def __add__(self, other):
        if not isinstance(other, PBlockKFAC):
            raise NotImplementedError
        if torch.equal(self.a, other.a):
            return PBlockKFAC((self.a, self.g + other.g), layer=self.layer)
        if torch.equal(self.g, other.g):
            return PBlockKFAC((self.a + other.a, self.g), layer=self.layer)
        raise NotImplementedError(
            "Adding KFAC blocks requires a shared Kronecker factor"
        )

    def __sub__(self, other):
        if not isinstance(other, PBlockKFAC):
            raise NotImplementedError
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

    def nelement(self):
        return self.diag.numel() + sum(evec.numel() for evec in self.evecs)

    def get_KFE(self, split_weight_bias=True):
        evecs_a, evecs_g = self.evecs
        if split_weight_bias and self.layer.has_bias():
            return torch.cat(
                [
                    kronecker(
                        evecs_g, evecs_a[:-1, :], transpose=self.layer.transposed
                    ),
                    kronecker(
                        evecs_g, evecs_a[-1:, :], transpose=self.layer.transposed
                    ),
                ],
                dim=0,
            )
        return kronecker(evecs_g, evecs_a, transpose=self.layer.transposed)

    def trace(self):
        return self.diag.sum()

    def get_device(self):
        return self.diag.device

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

    def project_to_kfe(self, vector: PVectorBlock):
        evecs_a, evecs_g = self.evecs
        if self.layer.transposed:
            evecs_a, evecs_g = evecs_g, evecs_a
        values = vector.to_torch_homogeneous()
        return torch.mm(torch.mm(evecs_g.t(), values), evecs_a)

    def project_from_kfe(self, vector):
        evecs_a, evecs_g = self.evecs
        if self.layer.transposed:
            evecs_a, evecs_g = evecs_g, evecs_a
        result = torch.mm(torch.mm(evecs_g, vector), evecs_a.t())
        return PVectorBlock.from_tensor_homogeneous(result, layer=self.layer)

    def project_to_kfe_pfmapblockdense(self, values: PFMapBlockDense):
        evecs_a, evecs_g = self.evecs
        if self.layer.transposed:
            evecs_a, evecs_g = evecs_g, evecs_a
        values_homogeneous = values.to_torch_homogeneous()
        return torch.einsum(
            "...kl,ka,lb->...ab", values_homogeneous, evecs_g, evecs_a
        )

    def project_from_kfe_pfmapblockdense(self, values):
        evecs_a, evecs_g = self.evecs
        if self.layer.transposed:
            evecs_a, evecs_g = evecs_g, evecs_a
        result = torch.einsum("...ab,ka,lb->...kl", values, evecs_g, evecs_a)
        return PFMapBlockDense.from_tensor_homogeneous(result, layer=self.layer)

    def project_to_kfe_pfmapblockfactored(self, values: PFMapBlockFactored):
        evecs_a, evecs_g = self.evecs
        activations = values.activations
        output_gradients = values.output_gradients
        projected_activations = torch.mm(
            activations.reshape(-1, activations.size(-1)), evecs_a
        ).reshape(*activations.shape[:-1], -1)
        projected_gradients = torch.mm(
            output_gradients.reshape(-1, output_gradients.size(-1)), evecs_g
        ).reshape(*output_gradients.shape[:-1], -1)
        return projected_activations, projected_gradients

    def mv(self, vector):
        projected = self.project_to_kfe(vector)
        diag = self.diag.reshape(projected.size())
        return self.project_from_kfe(projected * diag)

    def mmap(self, values):
        if (
            isinstance(values, PFMapBlockFactored)
            and not values._supports_factored_operations
        ):
            values = values._dense_block()
        if isinstance(values, PFMapBlockDense):
            projected = self.project_to_kfe_pfmapblockdense(values)
            projected = projected * self.diag.reshape(projected.shape[-2:])
            return self.project_from_kfe_pfmapblockdense(projected)

        elif isinstance(values, PFMapBlockFactored):
            projected = self.project_to_kfe_pfmapblockfactored(values)
            evecs_a, evecs_g = self.evecs
            if self.layer.transposed:
                diag = self.diag.reshape(evecs_a.size(1), evecs_g.size(1)).t()
            else:
                diag = self.diag.reshape(evecs_g.size(1), evecs_a.size(1))
            projected_activations, projected_gradients = projected
            projected = torch.einsum(
                "onsg,nsa,ga->onga",
                projected_gradients,
                projected_activations,
                diag,
            )
            if self.layer.transposed:
                projected = projected.transpose(-1, -2)
            return self.project_from_kfe_pfmapblockdense(projected)

        else:
            raise NotImplementedError

    def vTMv(self, vector):
        projected = self.project_to_kfe(vector)
        return torch.sum(projected.square() * self.diag.reshape(projected.size()))

    def solvePVec(self, vector, regul=1e-8, solve="default"):
        if solve not in ("default", "lstsq"):
            raise NotImplementedError
        projected = self.project_to_kfe(vector)
        diag = self.diag.reshape(projected.size())
        if solve == "default":
            projected = projected / (diag + regul)
        else:
            projected = torch.where(diag <= regul, 0, projected / diag)
        return self.project_from_kfe(projected)

    def solvePFMap(self, values, regul=1e-8, solve="default"):
        if solve not in ("default", "lstsq"):
            raise NotImplementedError
        if (
            isinstance(values, PFMapBlockFactored)
            and not values._supports_factored_operations
        ):
            values = values._dense_block()
        if isinstance(values, PFMapBlockFactored):
            projected = self.project_to_kfe_pfmapblockfactored(values)
            evecs_a, evecs_g = self.evecs
            if self.layer.transposed:
                diag = self.diag.reshape(evecs_a.size(1), evecs_g.size(1)).t()
            else:
                diag = self.diag.reshape(evecs_g.size(1), evecs_a.size(1))
            if solve == "default":
                scale = 1 / (diag + regul)
            else:
                scale = torch.where(diag <= regul, 0, 1 / diag)
            projected_activations, projected_gradients = projected
            projected = torch.einsum(
                "onsg,nsa,ga->onga",
                projected_gradients,
                projected_activations,
                scale,
            )
            if self.layer.transposed:
                projected = projected.transpose(-1, -2)
            return self.project_from_kfe_pfmapblockdense(projected)

        projected = self.project_to_kfe_pfmapblockdense(values)
        diag = self.diag.reshape(*([1] * (projected.ndim - 2)), *projected.shape[-2:])
        if solve == "default":
            projected = projected / (diag + regul)
        else:
            projected = torch.where(diag <= regul, 0, projected / diag)
        return self.project_from_kfe_pfmapblockdense(projected)

    def pow(self, power, regul=1e-8, impl="default"):
        if impl == "default":
            diag = (self.diag + regul) ** power
        elif impl == "lstsq":
            diag = torch.where(self.diag <= regul, 0, self.diag**power)
        else:
            raise NotImplementedError
        return PBlockEKFAC((self.evecs, diag), layer=self.layer)

    def pinv(self, atol=1e-8):
        return self.pow(-1, regul=atol, impl="lstsq")

    def mm(self, other):
        if not isinstance(other, PBlockEKFAC):
            raise NotImplementedError
        return PBlockDense(
            torch.mm(self.to_torch(), other.to_torch()), layer=self.layer
        )

    def mapTMmap(self, values, reduction="sum"):
        if isinstance(values, PFMapBlockFactored):
            if not values._supports_factored_operations:
                values = values._dense_block()
            else:
                projected_activations, projected_gradients = (
                    self.project_to_kfe_pfmapblockfactored(values)
                )
                projected = torch.einsum(
                    "onsg,nsa->onga", projected_gradients, projected_activations
                )
                if self.layer.transposed:
                    projected = projected.transpose(-1, -2)
                projected = projected.square() * self.diag.reshape(
                    projected.shape[-2:]
                )
                quadratic = projected.sum(dim=(-2, -1))
                if reduction == "sum":
                    return quadratic.sum(dim=0)
                if reduction == "diag":
                    return quadratic
                raise NotImplementedError
        projected = self.project_to_kfe_pfmapblockdense(values)
        leading_shape = projected.shape[:-2]
        projected = projected.reshape(-1, self.diag.numel()).square()
        quadratic = torch.mv(projected, self.diag.reshape(-1)).reshape(
            *leading_shape
        )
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
            raise NotImplementedError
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
            raise NotImplementedError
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
        block = torch.diag(self.diag)
        if self.cross is not None:
            weight_size = self.layer.weight.numel()
            output_size = self.layer.bias.numel()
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

    def nelement(self):
        return self.diag.numel() + (self.cross.numel() if self.cross is not None else 0)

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
            raise NotImplementedError
        cross = (
            None
            if self.cross is None and other.cross is None
            else (0 if self.cross is None else self.cross)
            + (0 if other.cross is None else other.cross)
        )
        return PBlockQuasiDiag((self.diag + other.diag, cross), layer=self.layer)

    def __sub__(self, other):
        if not isinstance(other, PBlockQuasiDiag):
            raise NotImplementedError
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

    def mm(self, other):
        if not isinstance(other, PBlockQuasiDiag):
            raise NotImplementedError
        return PBlockDense(
            torch.mm(self.to_torch(), other.to_torch()), layer=self.layer
        )

    def get_device(self):
        return self.diag.device

    def mv(self, vector):
        weight = vector.weight
        weight_size = self.layer.weight.numel()
        mv_weight = self.diag[:weight_size].view_as(weight) * weight
        if not self.layer.has_bias():
            return PVectorBlock((mv_weight,), layer=self.layer)

        bias = vector.bias
        cross = self.cross.view_as(weight)
        cross_bias = cross * bias.view(-1, *([1] * (weight.dim() - 1)))
        mv_weight = mv_weight + cross_bias
        mv_bias = self.diag[weight_size:] * bias
        mv_bias = mv_bias + (cross * weight).reshape(bias.numel(), -1).sum(dim=1)
        return PVectorBlock((mv_weight, mv_bias), layer=self.layer)

    def vTMv(self, vector):
        weight = vector.weight
        weight_size = self.layer.weight.numel()
        mv_weight = self.diag[:weight_size] * weight.reshape(-1)
        result = 0
        if self.layer.has_bias():
            bias = vector.bias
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
        if solve not in ("default", "solve"):
            raise NotImplementedError

        weight = vector.weight
        weight_size = self.layer.weight.numel()
        weight_shape = self.layer.weight.size

        if not self.layer.has_bias():
            weight_diag = self.diag[:weight_size].view_as(weight) + regul
            return PVectorBlock((weight / weight_diag,), layer=self.layer)

        output_size = self.layer.bias.numel()
        weight_diag = self.diag[:weight_size].view(weight_shape)
        weight_diag = weight_diag.reshape(output_size, -1)
        weight_diag = weight_diag + regul
        values_weight = weight.reshape(output_size, -1)
        bias = vector.bias
        values_bias = bias.reshape(output_size)
        cross = self.cross.reshape(output_size, -1)
        bias_diag = self.diag[weight_size:] + regul
        schur = bias_diag - (cross**2 / weight_diag).sum(dim=1)
        result_bias = (
            values_bias - (cross / weight_diag * values_weight).sum(dim=1)
        ) / schur
        result_weight = (values_weight - result_bias.unsqueeze(1) * cross) / weight_diag
        return PVectorBlock(
            (result_weight.reshape_as(weight), result_bias.reshape_as(bias)),
            layer=self.layer,
        )
