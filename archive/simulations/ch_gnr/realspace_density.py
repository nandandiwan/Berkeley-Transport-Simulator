"""Real-space electron density from the device density matrix (the REAL atom->
grid translation, not a per-atom smear):

    n(r) = sum_{ij} Re(P_ij) phi_i(r) phi_j(r)

phi are Slater orbitals of the Hoffmann Extended-Huckel basis (C: 2s,2px,2py,2pz;
H: 1s), so the projection carries the OFF-DIAGONAL bond charge and the orbital
angular shapes -- exactly what a spherical per-atom smear cannot.

Slater orbital  phi = N * r^(n-1) e^(-zeta r) * angular,  with normalization
int |phi|^2 dV = 1 done analytically.  Default zeta are the Hoffmann STO
exponents (C 1.625, H 1.30 in 1/Bohr) converted to 1/A; expose them so they can
be calibrated to match QATK's exported real-space density.
"""
from __future__ import annotations
import numpy as np

BOHR_A = 0.529177249
ZETA_C = 1.625 / BOHR_A          # Hoffmann C 2s/2p
ZETA_H = 1.300 / BOHR_A          # Hoffmann H 1s
# Local orbitals within an atom, in QATK's OWN basis order and phase.
#
# QATK orders carbon as (2s, py, pz, px) with py NEGATED -- i.e. the real spherical
# harmonics in the standard m = -1, 0, +1 order with a Condon-Shortley phase.  It is
# NOT (s, px, py, pz).  Determined by computing <phi_i|phi_j> numerically and matching
# QATK's S block for a bond with BOTH y and z components (max err 1e-6; the naive
# order is off by 0.25-0.57).
#
# A bond along z CANNOT determine this -- px and py are degenerate (both pi) there --
# which is why an earlier check on a z-bond wrongly "confirmed" (s,px,pz,py).
# The px SIGN is unconstrained in this planar ribbon (all bonds have zero x-component,
# so px never enters a sigma overlap and a consistent global sign cancels).
#
# Why it matters: the error is INVISIBLE on the diagonal (within an atom
# <phi_i|phi_j> = delta_ij, so norms and on-atom charge are untouched) but scrambles
# every CROSS-atom block.  Here 30% of all electrons live in bonds (+364 e of 1194);
# with the wrong order that collapsed to -2.8 e and the projection integrated to
# 813 e instead of Tr(PS) = 1194 e.
#
# Entries are (cartesian angular index, phase):  0=s, 1=x, 2=y, 3=z.
_ANG_C = [(0, 1.0), (2, -1.0), (3, 1.0), (1, 1.0)]      # 2s, -py, pz, px
_ANG_H = [(0, 1.0)]


def _ang(orb, dx, dy, dz, r, inv):
    if orb == 0:
        return np.ones_like(r)
    if orb == 1:
        return dx * inv
    if orb == 2:
        return dy * inv
    if orb == 3:
        return dz * inv
    raise ValueError(orb)


def _norm(n, zeta, is_p):
    """N so that int |N r^(n-1) e^(-zeta r) Y|^2 dV = 1."""
    from math import factorial, pi
    radial = factorial(2 * n) / (2 * zeta) ** (2 * n + 1)   # int R^2 r^2 dr
    ang = (4 * pi / 3.0) if is_p else (4 * pi)
    return 1.0 / np.sqrt(radial * ang)


def atom_orbitals(center, zeta, ang_list, n_quantum, pts):
    """(n_orb, n_pts) values of an atom's orbitals at pts (Angstrom)."""
    d = pts - center
    r = np.linalg.norm(d, axis=1)
    inv = np.where(r > 1e-12, 1.0 / r, 0.0)
    rad = np.power(r, n_quantum - 1) * np.exp(-zeta * r)
    out = np.empty((len(ang_list), len(pts)))
    for k, item in enumerate(ang_list):
        a, sign = item if isinstance(item, tuple) else (item, 1.0)
        N = _norm(n_quantum, zeta, a in (1, 2, 3))
        out[k] = sign * N * rad * _ang(a, d[:, 0], d[:, 1], d[:, 2], r, inv)
    return out


def _neighbors(coords, cutoff):
    n = len(coords)
    nb = [[] for _ in range(n)]
    for i in range(n):
        dr = coords - coords[i]
        near = np.where(np.linalg.norm(dr, axis=1) < cutoff)[0]
        nb[i] = [int(j) for j in near]
    return nb


def realspace_density(P, coords, Z, off, grid_shape, dsp,
                      zeta_C=ZETA_C, zeta_H=ZETA_H, cutoff=4.0):
    """rho(r) = sum_ij Re(P_ij) phi_i phi_j on the (nx,ny,nz) grid (e/A^3).

    Atom-centered: stamp each atom's local box; add off-diagonal bond terms with
    neighbours evaluated on the same box. Ordered (a,b) pairs each counted once
    -> yields 2 Re(P_ab) phi_a phi_b automatically (P Hermitian, phi real)."""
    nx, ny, nz = grid_shape
    gx = np.arange(nx) * dsp[0]; gy = np.arange(ny) * dsp[1]; gz = np.arange(nz) * dsp[2]
    rho = np.zeros(grid_shape)
    Pr = np.real(P)
    zeta = np.where(Z == 6, zeta_C, zeta_H)
    nq = np.where(Z == 6, 2, 1)
    ang = [(_ANG_C if z == 6 else _ANG_H) for z in Z]
    nb = _neighbors(coords, cutoff)
    for a in range(len(Z)):
        ix = np.where(np.abs(gx - coords[a, 0]) < cutoff)[0]
        iy = np.where(np.abs(gy - coords[a, 1]) < cutoff)[0]
        iz = np.where(np.abs(gz - coords[a, 2]) < cutoff)[0]
        if not (len(ix) and len(iy) and len(iz)):
            continue
        X, Y, Zg = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
        pts = np.stack([X.ravel(), Y.ravel(), Zg.ravel()], axis=1)
        fa = atom_orbitals(coords[a], float(zeta[a]), ang[a], int(nq[a]), pts)
        Pa = Pr[off[a]:off[a + 1], off[a]:off[a + 1]]
        contrib = np.einsum("ij,ip,jp->p", Pa, fa, fa)
        for b in nb[a]:
            if b == a:
                continue
            fb = atom_orbitals(coords[b], float(zeta[b]), ang[b], int(nq[b]), pts)
            Pab = Pr[off[a]:off[a + 1], off[b]:off[b + 1]]
            contrib += np.einsum("ij,ip,jp->p", Pab, fa, fb)
        rho[np.ix_(ix, iy, iz)] += contrib.reshape(len(ix), len(iy), len(iz))
    return rho


def neutral_density_matrix(Z, off, n_orb):
    """Diagonal neutral-atom DM: valence electrons spread over the atom's orbitals
    (C: 4 e over 4 orbitals -> 1 each; H: 1 e over 1 -> 1)."""
    P0 = np.zeros((n_orb, n_orb))
    for a in range(len(Z)):
        occ = 1.0                       # 1 electron per orbital (spin-summed)
        for o in range(off[a], off[a + 1]):
            P0[o, o] = occ
    return P0
