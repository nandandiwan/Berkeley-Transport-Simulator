"""Static independent-electron charge response of a periodic wire.

``chi`` maps site energy shifts (eV) to site populations (electrons):

    dN_s(cell l) = sum_{c, s'} chi[c][s, s'] v_{s'}(cell l - c)

computed by the Adler-Wiser sum over Bloch states in an orthogonal basis.  The
*deep* response is the full-cell response minus that of the mode-space model:
the polarization of the states that the energy-window basis does not carry.
It is what a vacuum-Poisson all-valence-electron model needs in addition to
the window charge; it is derived from the same Hamiltonian, not fitted.
"""
from dataclasses import dataclass

import numpy as np

from .basis import bloch_hamiltonian


def _fermi(energy, mu, kt):
    return .5*(1-np.tanh((energy-mu)/(2*kt)))


def static_response(h0, w, orbitals_per_site, nk, *, mu, thermal_energy, U=None, degeneracy=2):
    """``chi[q, s, s']`` on the ``nk``-point ring ``q = 2 pi j / nk``.

    With ``U`` the eigenstates are those of the projected Hamiltonian, lifted
    back to orbitals: the response of the mode-space model itself.
    """
    starts = np.concatenate([[0], np.cumsum(orbitals_per_site)])
    states = []
    for k in 2*np.pi*np.arange(nk)/nk:
        hk = bloch_hamiltonian(h0, w, k)
        if U is not None:
            hk = U.conj().T@hk@U
        energy, vectors = np.linalg.eigh(hk)
        states.append((energy, vectors if U is None else U@vectors))
    ns = len(orbitals_per_site)
    chi = np.zeros((nk, ns, ns), complex)
    for iq in range(nk):
        for ik in range(nk):
            e1, c1 = states[ik]
            e2, c2 = states[(ik+iq) % nk]
            f1, f2 = _fermi(e1, mu, thermal_energy), _fermi(e2, mu, thermal_energy)
            de = e1[:, None]-e2[None, :]
            degenerate = np.abs(de) < 1e-9
            weight = np.where(degenerate, (-f1*(1-f1)/thermal_energy)[:, None]*np.ones_like(de),
                              (f1[:, None]-f2[None, :])/np.where(degenerate, 1, de))
            keep = np.abs(weight) > 1e-14
            rows, cols = np.where(keep.any(1))[0], np.where(keep.any(0))[0]
            if not len(rows) or not len(cols):
                continue
            a1, a2 = c1[:, rows].conj(), c2[:, cols]
            pair = np.empty((ns, len(rows)*len(cols)), complex)
            for s in range(ns):
                block = slice(starts[s], starts[s+1])
                pair[s] = (a1[block].T@a2[block]).ravel()
            chi[iq] += (pair*weight[np.ix_(rows, cols)].ravel())@pair.conj().T
    return degeneracy*chi/nk


def real_space_kernel(chi_q, cells):
    """``chi[c][s, s']`` for integer cell offsets ``c`` (response minus source cell)."""
    nk = len(chi_q)
    q = 2*np.pi*np.arange(nk)/nk
    kernel = np.array([(chi_q*np.exp(1j*q*c)[:, None, None]).sum(0)/nk for c in cells])
    if np.abs(kernel.imag).max() > 1e-8*max(np.abs(kernel.real).max(), 1e-300):
        return kernel
    return kernel.real


@dataclass(frozen=True)
class ResponseKernel:
    """Short-ranged real-space response kernel of a homogeneous wire."""

    cells: tuple
    kernel: np.ndarray           # (len(cells), sites, sites)

    def apply(self, shift, reservoir_shifts=None):
        """Response of an ``(layers, sites)`` shift; contacts continue the edge layers."""
        shift = np.asarray(shift, float)
        n = len(shift)
        out = np.zeros_like(shift)
        for c, matrix in zip(self.cells, self.kernel):
            source = np.arange(n)-c
            field = shift[np.clip(source, 0, n-1)]
            if reservoir_shifts is not None:
                field[source < 0], field[source >= n] = reservoir_shifts
            out += field@matrix.T
        return out

    def projected_screening(self, deposition, *, fixed_reservoirs=False):
        """Project the negative occupied charge derivative onto the screening grid."""
        from scipy import sparse

        sites = self.kernel.shape[-1]
        layers, extra = divmod(deposition.shape[1], sites)
        if extra or not layers:
            raise ValueError("incompatible site map and response kernel")
        rows = np.arange(layers)
        total = sparse.csr_matrix(deposition.shape)
        for c, matrix in zip(self.cells, self.kernel):
            source = rows - c
            use = ((source >= 0) & (source < layers)) if fixed_reservoirs else np.ones(layers, bool)
            selector = sparse.csr_matrix((np.ones(use.sum()), (rows[use], source[use].clip(0, layers-1))),
                                         shape=(layers, layers))
            total -= deposition @ sparse.kron(selector, matrix, format="csr")
        return total

    def truncation(self):
        """Largest kernel entry in the outermost retained cells (decay check)."""
        edge = [i for i, c in enumerate(self.cells) if abs(c) == max(map(abs, self.cells))]
        return float(np.abs(self.kernel[edge]).max())


def deep_response(h0, w, orbitals_per_site, U, *, mu, thermal_energy, nk=16, cutoff=6,
                  full_chi_q=None, degeneracy=2):
    """Kernel of ``chi_full - chi_mode_space`` and the full ``chi(q)`` (reusable).

    ``mu`` is the neutral reference chemical potential (inside the gap).  The
    ring size ``nk`` must exceed ``2*cutoff``; the kernel decays exponentially
    for a gapped wire and :meth:`ResponseKernel.truncation` reports the tail.
    """
    if nk <= 2*cutoff:
        raise ValueError("nk must exceed twice the real-space cutoff")
    if full_chi_q is None:
        full_chi_q = static_response(h0, w, orbitals_per_site, nk, mu=mu,
                                     thermal_energy=thermal_energy, degeneracy=degeneracy)
    reduced = static_response(h0, w, orbitals_per_site, nk, mu=mu, thermal_energy=thermal_energy,
                              U=U, degeneracy=degeneracy)
    cells = tuple(range(-cutoff, cutoff+1))
    kernel = real_space_kernel(full_chi_q-reduced, cells)
    if np.iscomplexobj(kernel):
        raise ValueError("deep response kernel is not real; check Hermiticity and k sampling")
    return ResponseKernel(cells, kernel), full_chi_q
