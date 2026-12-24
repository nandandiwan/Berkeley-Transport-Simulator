"""Elastic SCBA for correlated interface-height fluctuations."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag


@dataclass(frozen=True, eq=False)
class SurfaceRoughness:
    """One interface height per slice. Pass separate objects for independent faces.

    sensitivity is either site-energy derivatives (layers, sites) or Hermitian
    intralayer Hamiltonian derivatives (layers, orbitals, orbitals), in
    eV/angstrom. Set it to zero outside the rough region. The height
    covariance is rms**2 exp(-|z-z'|/length), with distances in angstrom.
    Each face moves coherently across its width in this model.
    """
    rms: float
    length: float
    z: np.ndarray
    sensitivity: np.ndarray

    def __post_init__(self):
        z = np.array(self.z, dtype=float, copy=True)
        slope = np.array(self.sensitivity, copy=True)
        if not np.isfinite([self.rms, self.length]).all() or self.rms < 0 or self.length <= 0:
            raise ValueError("roughness needs nonnegative rms and positive correlation length")
        if (z.ndim != 1 or slope.ndim not in (2, 3) or len(z) != len(slope) or not len(z)
                or np.any(np.diff(z) <= 0) or not np.isfinite(z).all() or not np.isfinite(slope).all()):
            raise ValueError("supply increasing slice coordinates and finite sensitivities per slice")
        if slope.ndim == 2 and np.any(slope.imag):
            raise ValueError("site-energy derivatives must be real")
        if slope.ndim == 3 and (slope.shape[1] != slope.shape[2] or
                                not np.allclose(slope, slope.conj().swapaxes(1, 2), atol=1e-12, rtol=1e-12)):
            raise ValueError("intralayer Hamiltonian derivatives must be Hermitian")
        for key, data in (("z", z), ("sensitivity", slope)):
            data.setflags(write=False)
            object.__setattr__(self, key, data)

    def project(self, projectors, layers, basis=None):
        slope = self.sensitivity
        if slope.ndim == 2:
            if slope.shape != (layers, len(projectors)):
                raise ValueError("roughness sensitivity must match device layers and sites")
            vertex = np.einsum("ls,sij->lij", slope, projectors, optimize=True)
        else:
            if basis is None or slope.shape != (layers, len(basis), len(basis)):
                raise ValueError("Hamiltonian derivatives must match device layers and orbital basis")
            vertex = basis.conj().T @ (slope @ basis)
        corr = np.exp(-np.abs(self.z[:, None] - self.z) / self.length)
        return corr, self.rms * vertex


def correlated_keldysh(energies, hs, coupling, sr, sl, interfaces):
    """Dense reference backend. Iterate the elastic disorder at each energy."""
    n, m = len(hs), len(hs[0])
    h = block_diag(*hs).astype(complex)
    identity = np.eye(n*m)
    sections = [slice(i*m, (i+1)*m) for i in range(n)]
    for a, b in zip(sections, sections[1:]):
        h[a, b], h[b, a] = coupling, coupling.conj().T

    def born(g):
        blocks = g.reshape(n, m, n, m).swapaxes(1, 2)
        sigma = np.zeros_like(blocks)
        for correlation, vertex in interfaces:
            sigma += correlation[:, :, None, None] * (vertex[:, None] @ blocks @ vertex[None, :])
        return sigma.swapaxes(1, 2).reshape(n*m, n*m)

    ret = np.empty((n, len(energies), m, m), complex)
    lesser = np.empty_like(ret)
    current = np.empty((n-1, len(energies)))
    max_steps = 0
    for e, energy in enumerate(energies):
        inverse = energy*identity - h - block_diag(*(s[e] for s in sr))
        injection = block_diag(*(s[e] for s in sl))
        sigma_r, sigma_l = np.zeros_like(inverse), np.zeros_like(inverse)
        for step in range(1, 201):
            g = np.linalg.inv(inverse - sigma_r)
            gl = g @ (injection + sigma_l) @ g.conj().T
            new_r, new_l = born(g), born(gl)
            if (np.allclose(new_r, sigma_r, rtol=1e-9, atol=1e-12)
                    and np.allclose(new_l, sigma_l, rtol=1e-9, atol=1e-12)):
                max_steps = max(max_steps, step)
                break
            sigma_r = 0.5 * (sigma_r + new_r)
            sigma_l = 0.5 * (sigma_l + new_l)
        else:
            raise RuntimeError(f"surface roughness SCBA failed at {energy:g} eV")
        for i, layer in enumerate(sections):
            ret[i, e], lesser[i, e] = g[layer, layer], gl[layer, layer]
            if i+1 < n:
                current[i, e] = 2*np.trace(coupling @ gl[sections[i+1], layer]).real
    return ret, lesser, current, max_steps
