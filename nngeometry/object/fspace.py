import warnings
from abc import ABC, abstractmethod

import torch

from nngeometry.object.map import PFMap, PFMapDense
from nngeometry.object.vector import FVector


class FMatAbstract(ABC):
    @abstractmethod
    def __init__(self, layer_collection, generator, data=None, examples=None):
        pass

    def __matmul__(self, other):
        if isinstance(other, FVector):
            return self.mv(other)
        elif isinstance(other, PFMap):
            return self.mmap(other)
        else:
            return NotImplemented

    @abstractmethod
    def nelement(self):
        raise NotImplementedError

    @abstractmethod
    def solveFVec(self, x, regul, solve, **kwargs):
        pass

    @abstractmethod
    def solvePFMap(self, x, regul, solve, **kwargs):
        pass

    def solve(self, x, regul=1e-8, solve="default", **kwargs):
        """
        Solves Kx = b in x

        :param regul: regularization, depending of the type of solve (e.g. Tikhonov damping,
            or high-pass filter)
        :type regul: float
        :param b: b
        :type b: FVector or PFMap
        :param solve: solve implementation, this is dependent on the FMat representation
        """
        if isinstance(x, FVector):
            return self.solveFVec(x, regul=regul, solve=solve, **kwargs)
        elif isinstance(x, PFMap):
            return self.solvePFMap(x, regul=regul, solve=solve, **kwargs)
        else:
            raise NotImplementedError(
                "`x` should be an instance of FVector or PFMap"
            )


class FMatDense(FMatAbstract):
    def __init__(self, layer_collection, generator, data=None, examples=None):
        self.layer_collection = layer_collection
        self.generator = generator
        if data is not None:
            self.data = data
        else:
            self.data = generator.get_gram_matrix(examples, layer_collection)

    def nelement(self):
        return self.data.numel()

    def compute_eigendecomposition(self, impl="eigh"):
        s = self.data.size()
        M = self.data.view(s[0] * s[1], s[2] * s[3])
        if impl == "eigh":
            self.evals, self.evecs = torch.linalg.eigh(M)
        elif impl == "svd":
            _, S, Vh = torch.linalg.svd(M, full_matrices=True)
            self.evals, self.evecs = S.flip(0), Vh.flip(0).t()
        else:
            raise NotImplementedError

    def get_eigendecomposition(self):
        return self.evals, self.evecs

    def mv(self, v):
        s = self.data.size()
        M = self.data.view(s[0] * s[1], s[2] * s[3])
        v_flat = v.to_torch().view(-1)
        return FVector(vector_repr=torch.mv(M, v_flat).view(s[0], s[1]))

    def mmap(self, pfmap):
        sM = self.data.size()
        M = self.data.view(-1, sM[2] * sM[3])
        sJ = pfmap.size()
        if not isinstance(pfmap, PFMapDense):
            warnings.warn(
                "Converting a non-dense PFMap to a dense block for FMatDense "
                "multiplication; this loses the memory benefit of factored "
                "representations.",
                UserWarning,
                stacklevel=2,
            )
            pfmap = PFMapDense(
                pfmap.layer_collection,
                self.generator,
                data=pfmap.to_torch(),
            )
            sJ = pfmap.size()
        # FMatDense has an explicitly dense function-space result, so converting
        # the input map here is an intentional compatibility fallback.
        J = pfmap.to_torch().view(sJ[0] * sJ[1], -1)
        return PFMapDense(
            self.layer_collection,
            self.generator,
            data=torch.mm(M, J).view(sM[0], sM[1], sJ[2]),
        )

    def frobenius_norm(self):
        warnings.warn(
            """Use norm(ord="fro") instead""", DeprecationWarning, stacklevel=2
        )
        return self.norm(ord="fro")

    def norm(self, ord=None):
        if ord is None or ord == "fro":
            return torch.sum(self.data**2) ** 0.5
        else:  # what should we do for 4D tensor ?
            raise RuntimeError(f"Order {ord} not supported.")

    def size(self, *args):
        return self.data.size(*args)

    def trace(self):
        s = self.data.size()
        return torch.trace(self.data.view(s[0] * s[1], s[2] * s[3]))

    def to_torch(self):
        return self.data

    def __add__(self, other):
        return FMatDense(
            layer_collection=self.layer_collection,
            generator=self.generator,
            data=self.data + other.data,
        )

    def __sub__(self, other):
        return FMatDense(
            layer_collection=self.layer_collection,
            generator=self.generator,
            data=self.data - other.data,
        )

    def __rmul__(self, other):
        return FMatDense(
            layer_collection=self.layer_collection,
            generator=self.generator,
            data=other * self.data,
        )

    def _cholesky(self, regul=1e-8):
        try:
            assert self._cholesky_regul == regul
            L = self._cholesky_factor
        except (AttributeError, AssertionError):
            s = self.data.size()

            L = torch.linalg.cholesky(
                self.data.view(s[0] * s[1], s[2] * s[3])
                + (regul * s[1])
                * torch.eye(s[0] * s[1], device=self.data.device, dtype=self.data.dtype)
            )

            self._cholesky_regul = regul
            self._cholesky_factor = L

        return L

    def inv(self, regul=1e-8):
        s = self.data.size()
        Minv = torch.cholesky_inverse(self._cholesky(regul))

        return FMatDense(
            layer_collection=self.layer_collection,
            generator=self.generator,
            data=Minv.view(*s),
        )

    def solveFVec(self, v, regul=1e-8, solve="default"):
        s = self.data.size()
        v_flat = v.to_torch().view(-1, 1)
        if solve in ["default", "solve"]:
            solution = torch.cholesky_solve(v_flat, self._cholesky(regul))
        else:
            raise NotImplementedError

        return FVector(vector_repr=solution.view(s[0], s[1]))

    def solvePFMap(self, pfmap, regul=1e-8, solve="default"):
        if not isinstance(pfmap, PFMapDense):
            pfmap = PFMapDense(
                pfmap.layer_collection,
                self.generator,
                data=pfmap.to_torch(),
            )
        s = self.data.size()
        sJ = pfmap.size()
        J = pfmap.to_torch().view(sJ[0] * sJ[1], -1)
        if solve in ["default", "solve"]:
            solution = torch.cholesky_solve(J, self._cholesky(regul))
        else:
            raise NotImplementedError

        return PFMapDense(
            layer_collection=self.layer_collection,
            generator=self.generator,
            data=solution.view(s[0], s[1], sJ[-1]),
        )
