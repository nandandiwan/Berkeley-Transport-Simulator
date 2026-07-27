"""Lead self-energy for the GNR from the BARE tight-binding Hamiltonian, using
Berkeley's own Sancho-Rubio surface Green's function (negf/self_energy/surface.py).

This is the piece that removes the QATK self-energy dependency: given only the
bare block-tridiagonal device Hamiltonian, extract the electrode principal-layer
blocks and build Sigma_L / Sigma_R at the (complex) contour energies.

Convention (validated to <1% vs QATK's exported Sigma on the 64-pt Ozaki contour;
see verify_sigma_vs_qatk in gnr_equilibrium.py):
  - block-tridiagonal device H with `block` orbitals per principal layer;
  - the device BOUNDARY blocks ARE the electrode surface layers (QATK builds the
    device by attaching electrode principal layers), so
        H00_L = blk(0,0),  H00_R = blk(n-1,n-1),  H01 = blk(0,1)  (bulk coupling);
  - Sigma_L = H01^dagger g_L H01 ,  Sigma_R = H01 g_R H01^dagger ,
    with g_L = surface_gf(E, H00_L, H01), g_R = surface_gf(E, H00_R, H01^dagger).
"""
from __future__ import annotations
import numpy as np

from self_energy.surface import surface_greens_function


def lead_blocks_from_bare_H(H_bare, block):
    """Return (H00_L, H00_R, H01) principal-layer blocks of a block-tridiagonal H."""
    n = H_bare.shape[0] // block
    def blk(i, j):
        return H_bare[i*block:(i+1)*block, j*block:(j+1)*block]
    return blk(0, 0), blk(n-1, n-1), blk(0, 1)


def sancho_rubio_sigma_stacks(H_bare, contour_E, block, *, iteration_max=200,
                              tol=1e-12):
    """Build (Sigma_L, Sigma_R) stacks of shape (len(contour_E), block, block)
    from the bare device Hamiltonian via Berkeley's Sancho-Rubio surface GF."""
    H00_L, H00_R, H01 = lead_blocks_from_bare_H(H_bare, block)
    H01d = H01.conj().T
    ne = len(contour_E)
    SL = np.empty((ne, block, block), dtype=np.complex128)
    SR = np.empty((ne, block, block), dtype=np.complex128)
    for k, E in enumerate(contour_E):
        gL = surface_greens_function(E, H00_L, H01,
                                     iteration_max=iteration_max, tolerance=tol)
        gR = surface_greens_function(E, H00_R, H01d,
                                     iteration_max=iteration_max, tolerance=tol)
        SL[k] = H01d @ gL @ H01
        SR[k] = H01 @ gR @ H01d
    return SL, SR
