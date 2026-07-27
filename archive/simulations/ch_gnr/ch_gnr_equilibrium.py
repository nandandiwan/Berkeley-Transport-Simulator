"""Self-consistent NEGF + 3D-vacuum Poisson for the real C-H armchair GNR PN
junction (non-orthogonal Hoffmann Extended Huckel, C=4 orb + H=1 orb, S!=I).

Reproduces QATK's converged n(z) and phi(z) from a cold linear-ramp start, using
the corrected non-orthogonal equilibrium arc (C_inf closure + device<->lead
Mulliken spill-in; see memory nonorthogonal-arc-closure-and-spill) and the
QATK-frame formulation (onsite = H_device_diag - (phi - phi_qatk); at the fixed
point phi=phi_qatk => n=n_ref exactly).

Everything system-specific comes from the data dir (H/S, orbs_per_atom,
metadata, QATK phi grid + Mulliken reference).  Sigma: --sigma qatk (fast,
default) or sancho_rubio (Berkeley's own recursion surface GF; only input then
is the bare TB H).

Run:  PYTHONPATH=src:src/negf:src/poisson \
        ~/.conda/envs/negf_env/bin/python simulations/ch_gnr/ch_gnr_equilibrium.py
"""
from __future__ import annotations
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import scipy.sparse as sp

from energy_integration import OzakiContour
from negf_functions import KT
from recursion_self_energy import RecursionSelfEnergyLead

_SRC = Path(__file__).resolve().parents[2]
EPS0 = 8.8541878128e-12
QE = 1.602176634e-19
ANG = 1e-10
Z_BIG = 1.0e6


def dftb_perturb(H0, phi_atom, S, opa):
    """SCC-DFTB Hamiltonian response to a per-atom onsite potential phi_atom:
        H(phi) = H0 - 0.5 * (diag(p) @ S + S @ diag(p)),   p = repeat(phi, opa)
    (onsite electron-energy shift = -phi, spread to off-diagonals via the overlap).
    Verified EXACT: H_doped == H_neutral - dftb_perturb(H_neutral, phi_exact, S, opa)
    to 1.4e-14 eV, where phi_exact = v_neutral - v_doped (memory
    qatk-huckel-h-is-scc-dftb).  This is the only H update the from-scratch loop
    needs -- device AND leads, consistently."""
    p = np.repeat(phi_atom, opa)
    return H0 - 0.5 * (p[:, None] * S + S * p[None, :])


# ---------------------------------------------------------------- data loading
def load_device(data_dir):
    D = Path(data_dir)
    meta = json.loads((D / "metadata.json").read_text())
    dev = dict(
        meta=meta,
        Ef=float(meta["fermi_level_eV"]),
        block=int(meta["n_lead_orbitals"]),
        zj=float(meta["junction_z_angstrom"]),
        comp=meta["doping_compensation_per_atom"],
        H=np.load(D / "H_device.npy").astype(np.complex128),
        S=np.load(D / "S_device.npy").astype(np.complex128),
        opa=np.load(D / "orbs_per_atom.npy").astype(int),
        Z=np.load(D / "atomic_numbers.npy"),
        coords=np.load(D / "central_coords_angstrom.npy"),
        n_ref=np.load(D / "mulliken_qatk_per_atom.npy").astype(float),
        phi_qatk_at=np.load(D / "phi_qatk_atom_V.npy").astype(float),
        phi_grid=np.load(D / "phi_qatk_grid_V.npy"),
        dsp=np.load(D / "grid_spacing_A.npy"),
        dir=D,
    )
    dev["off"] = np.concatenate([[0], np.cumsum(dev["opa"])])
    return dev


# ----------------------------------------------- corrected non-orthogonal arc
class ArcDensity:
    """Equilibrium per-atom Mulliken at a given phi (QATK-frame perturbation).

    Precomputes the pole-independent lead pieces (surface g, Sigma, tau, and the
    z->inf closures) ONCE from H_device, so each SCF evaluation is just the 64
    device solves + spill contractions.
    """

    def __init__(self, dev, sigma="qatk", mu=None, n_poles=64):
        """mu: contour chemical potential (default dev['Ef']).  For finite bias the
        equilibrium part sits at mu_lo; pass sigma='sancho_rubio' then, since the
        cached QATK Sigma is only valid on the Ef-contour poles."""
        if mu is not None and abs(float(mu) - float(dev["Ef"])) > 1e-9 \
                and sigma == "qatk":
            raise ValueError("mu != Ef requires sigma='sancho_rubio' "
                             "(QATK Sigma cache is Ef-contour only)")
        self.dev = dev
        H, S, b = dev["H"], dev["S"], dev["block"]
        self.N = H.shape[0]
        self.b = b
        self.nb = self.N // b
        self.H0 = H
        self.H_baseline = H          # from-scratch device DFTB baseline (override w/ neutral H)
        self.S = S
        self.opa = dev["opa"]
        self.off = dev["off"]
        blk = lambda M, i, j: M[i * b:(i + 1) * b, j * b:(j + 1) * b]
        self.blk = blk
        self.SlL = blk(S, 0, 1)                    # S_ld for left spill
        self.SlR = blk(S, self.nb - 1, self.nb - 2)
        # leads from the boundary blocks
        self.leadL = RecursionSelfEnergyLead(
            H00=blk(H, 0, 0), H01=blk(H, 1, 0), H10=blk(H, 0, 1),
            S00=blk(S, 0, 0), S01=blk(S, 1, 0), S10=blk(S, 0, 1),
            eta=0.0, max_iter=400, tol=1e-13)
        self.leadR = RecursionSelfEnergyLead(
            H00=blk(H, self.nb - 1, self.nb - 1), H01=blk(H, self.nb - 2, self.nb - 1),
            H10=blk(H, self.nb - 1, self.nb - 2),
            S00=blk(S, self.nb - 1, self.nb - 1), S01=blk(S, self.nb - 2, self.nb - 1),
            S10=blk(S, self.nb - 1, self.nb - 2),
            eta=0.0, max_iter=400, tol=1e-13)
        self.tauL = lambda z: z * blk(S, 1, 0) - blk(H, 1, 0)
        self.tauR = lambda z: z * blk(S, self.nb - 2, self.nb - 1) - blk(H, self.nb - 2, self.nb - 1)

        self.mu = float(dev["Ef"]) if mu is None else float(mu)
        oc = OzakiContour(mu=self.mu, kT=KT, n_poles=n_poles)
        self.cE, self.cw = oc.points_and_weights()

        if sigma == "qatk":
            SL = np.load(dev["dir"] / "qatk_sigma_L.npy").astype(np.complex128)
            SR = np.load(dev["dir"] / "qatk_sigma_R.npy").astype(np.complex128)
            self.SL, self.SR = (SL[0], SR[0]) if SL.ndim == 4 else (SL, SR)
        else:
            self.SL = np.array([self.leadL.self_energy(z, side="right") for z in self.cE])
            self.SR = np.array([self.leadR.self_energy(z, side="right") for z in self.cE])
        # per-pole surface g (for the spill terms)
        self.gL = [self.leadL.surface_greens_function(z) for z in self.cE]
        self.gR = [self.leadR.surface_greens_function(z) for z in self.cE]

        # z->inf closures (dphi ~1 eV is negligible vs Z_BIG so use H_device)
        zb = dev["Ef"] + 1j * Z_BIG
        A = zb * S - H
        A[:b, :b] -= self.leadL.self_energy(zb, side="right")
        A[-b:, -b:] -= self.leadR.self_energy(zb, side="right")
        Gb = np.linalg.inv(A)
        Cinf = zb * Gb
        self.Cinf = 0.5 * (Cinf + Cinf.conj().T)
        gLb = self.leadL.surface_greens_function(zb)
        gRb = self.leadR.surface_greens_function(zb)
        self.CblL = -zb * (Gb[:b, :b] @ self.tauL(zb) @ gLb)
        self.CblR = -zb * (Gb[-b:, -b:] @ self.tauR(zb) @ gRb)

    def _pole_chunk(self, idxs, H, eye):
        """Partial (M, spill blocks) summed over a subset of contour poles."""
        b, N = self.b, self.N
        M = np.zeros((N, N), complex)
        MblL = np.zeros((b, b), complex); MlbL = np.zeros((b, b), complex)
        MblR = np.zeros((b, b), complex); MlbR = np.zeros((b, b), complex)
        for ip in idxs:
            z = self.cE[ip]
            A = z * self.S - H
            A[:b, :b] -= self.SL[ip]
            A[-b:, -b:] -= self.SR[ip]
            G = np.linalg.solve(A, eye)
            M += self.cw[ip] * G
            gL, gR = self.gL[ip], self.gR[ip]
            MblL += self.cw[ip] * (-G[:b, :b] @ self.tauL(z) @ gL)
            MlbL += self.cw[ip] * (-gL @ self.tauL(np.conj(z)).conj().T @ G[:b, :b])
            MblR += self.cw[ip] * (-G[-b:, -b:] @ self.tauR(z) @ gR)
            MlbR += self.cw[ip] * (-gR @ self.tauR(np.conj(z)).conj().T @ G[-b:, -b:])
        return M, MblL, MlbL, MblR, MlbR

    def _accumulate(self, H, workers=16):
        """Sum the contour poles for a given full device H; return the device DM
        P (spin-summed) and the two boundary device<->lead spill blocks."""
        eye = np.eye(self.N)
        nE = len(self.cE)
        nw = min(workers, nE)
        # numpy.linalg.solve releases the GIL -> threads give real parallelism
        # over the (independent) contour poles; BLAS pinned to 1 thread each.
        chunks = [list(range(i, nE, nw)) for i in range(nw)]
        with ThreadPoolExecutor(nw) as ex:
            parts = list(ex.map(lambda ix: self._pole_chunk(ix, H, eye), chunks))
        M = sum(p[0] for p in parts)
        MblL = sum(p[1] for p in parts); MlbL = sum(p[2] for p in parts)
        MblR = sum(p[3] for p in parts); MlbR = sum(p[4] for p in parts)
        arc = (M.conj().T - M) / (2j * np.pi)
        P = 2 * arc + self.Cinf                  # spin-summed device DM
        PblL = (MlbL.conj().T - MblL) / (1j * np.pi) + self.CblL
        PblR = (MlbR.conj().T - MblR) / (1j * np.pi) + self.CblR
        return P, PblL, PblR

    def _n_from_P(self, P, PblL, PblR):
        """Per-atom Mulliken from the device DM + boundary spill (Tr[P S] plus the
        device<->lead cross term on the two boundary blocks)."""
        b = self.b
        n_orb = np.real(np.diag(P @ self.S)).copy()
        n_orb[:b] += np.real(np.diag(PblL @ self.SlL))
        n_orb[-b:] += np.real(np.diag(PblR @ self.SlR))
        return np.array([n_orb[self.off[a]:self.off[a + 1]].sum()
                         for a in range(len(self.opa))])

    def density_matrix(self, phi_at, workers=16, absolute_onsite=None):
        """Spin-summed device density matrix P at a given potential (QATK-frame
        diagonal perturbation, or absolute per-orbital onsite if given)."""
        N = self.N
        H = self.H0.copy()
        d = np.arange(N)
        if absolute_onsite is not None:
            H[d, d] = absolute_onsite - np.repeat(phi_at, self.opa)
        else:
            H[d, d] -= np.repeat(phi_at - self.dev["phi_qatk_at"], self.opa)
        return self._accumulate(H, workers)[0]

    # NOTE: n_atom/density_matrix apply the QATK-frame perturbation to the DIAGONAL
    # only.  That is NOT the form this non-orthogonal Huckel H uses -- the correct
    # one is H = H0 - 0.5 S (v_i+v_j) (`dftb_perturb`, 0.037 vs 0.605 relative
    # residual against QATK's own H(V)).  It is harmless HERE because the QATK-frame
    # equilibrium fixed point has dphi -> 0, where every form collapses to H_device,
    # so the converged answer is right (only the path differs).  Do NOT reuse these
    # two off that fixed point -- notably under bias, where dphi is the ~V ramp and
    # the diagonal form is 60% wrong; ch_gnr_bias.density_under_bias uses
    # dftb_perturb, and the from-scratch path uses n_atom_abs.
    def n_atom(self, phi_at, workers=16):
        """QATK-frame per-atom Mulliken: H_device diagonal shifted by -(phi-phi_qatk)."""
        H = self.H0.copy()
        d = np.arange(self.N)
        H[d, d] -= np.repeat(phi_at - self.dev["phi_qatk_at"], self.opa)
        return self._n_from_P(*self._accumulate(H, workers))

    def n_atom_abs(self, phi_at, workers=16):
        """From-scratch per-atom Mulliken: full SCC-DFTB H = H_baseline shifted by
        -phi_at (device + off-diagonals), leads/Sigma fixed at the electrode
        potential.  self.H_baseline must be set (the neutral bare H)."""
        H = dftb_perturb(self.H_baseline, phi_at, self.S, self.opa)
        return self._n_from_P(*self._accumulate(H, workers))


# --------------------------------------------------- 3D vacuum Poisson (fast diag)
def _d2(n, h, dirichlet):
    dd = np.full(n, 2.0)
    if not dirichlet:
        dd[0] = 1.0; dd[-1] = 1.0
    return sp.diags([-np.ones(n - 1), dd, -np.ones(n - 1)], [-1, 0, 1]).toarray() / h ** 2


class DeviationPoisson:
    """(-lap + kappa2) phi = rho/eps0 on QATK's grid, homogeneous Dirichlet on the
    transport (z) faces, Neumann transverse; fast Kronecker diagonalization."""

    def __init__(self, phi_grid, dsp, coords, a_orb=3.0, lam_TF=2.0, smear="slater",
                 widths=None, readback=None):
        """Per-atom charge cloud + its reduction back to a per-atom onsite potential.

        widths   : per-atom charge width (A).  None -> single global `a_orb`.
        smear    : "slater" (exp(-r/w)) or "gauss" (exp(-r^2/2w^2)).
        readback : "avg" = <g_a(r) phi(r)> (shell average), "point" = phi(r_a).
                   Default preserves the old behaviour: "avg" when widths is given,
                   else "point".

        THE CHARGE WIDTH FOLLOWS FROM THE HUBBARD U -- but WHICH condition depends on
        the readback, and getting that wrong cost a lot of accuracy:
          * shell-averaged Slater  -> tau = 3.2 U   (the DFTB2 condition), w = 1/tau
          * POINT-sampled Gaussian -> phi(0) = sqrt(2/pi)/sigma = U
                                      => sigma = sqrt(2/pi)/U   <== BEST
        Measured (diagnostics/verify_sigma_from_U.py), doping response vs phi_exact /
        neutral baseline vs v_neutral:
            slater tau=3.2U  / avg    2.91 mV  /  27.0 meV
            gauss  sigma=1.102 / point 1.83 mV /  13.2 meV
            gauss  sigma=sqrt(2/pi)/U / point  1.35 mV / 12.3 meV   <== default
        The last row needs NOTHING from QATK's grids -- only U from huckel_params.json.
        See `gauss_charge_widths`."""
        self.nx, self.ny, self.nz = phi_grid.shape
        self.dsp = dsp
        self.coords = coords
        self.a_orb = a_orb
        self.smear_shape = smear
        self.orbital_resolved = widths is not None
        self.readback = readback or ("avg" if widths is not None else "point")
        dx, dy, dz = dsp * ANG
        self.Kz = self.nz - 2
        self.kappa2 = 0.0 if lam_TF <= 0 else 1.0 / (lam_TF * ANG) ** 2
        lx, self.Vx = np.linalg.eigh(_d2(self.nx, dx, False))
        ly, self.Vy = np.linalg.eigh(_d2(self.ny, dy, False))
        lz, self.Vz = np.linalg.eigh(_d2(self.Kz, dz, True))
        self.denom = (lx[:, None, None] + ly[None, :, None]
                      + lz[None, None, :] + self.kappa2)
        gx = np.arange(self.nx) * dsp[0]; gy = np.arange(self.ny) * dsp[1]
        gz = np.arange(self.nz) * dsp[2]
        self.grids = (gx, gy, gz)
        self.dvol = float(np.prod(dsp))
        self.stamps = []
        for a, (x, y, zc) in enumerate(coords):
            w = float(widths[a]) if self.orbital_resolved else a_orb
            cut = (4.5 * w if smear == "gauss" else 6.0 * w) if self.orbital_resolved \
                else 5.0 * a_orb
            ix = np.where(np.abs(gx - x) < cut)[0]; iy = np.where(np.abs(gy - y) < cut)[0]
            iz = np.where(np.abs(gz - zc) < cut)[0]
            X, Y, Zc = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
            r = np.sqrt((X - x) ** 2 + (Y - y) ** 2 + (Zc - zc) ** 2)
            g = (np.exp(-0.5 * (r / w) ** 2) if smear == "gauss"
                 else np.exp(-r / w))
            g /= g.sum() * self.dvol
            self.stamps.append((ix, iy, iz, g))
        self.prev = np.zeros((self.nx, self.ny, self.nz))

    def _ax(self, Mm, X, ax):
        return np.moveaxis(np.tensordot(Mm, X, axes=([1], [ax])), 0, ax)

    def _solve(self, b):
        B = b.reshape(self.nx, self.ny, self.Kz)
        B = self._ax(self.Vx.T, B, 0); B = self._ax(self.Vy.T, B, 1); B = self._ax(self.Vz.T, B, 2)
        B = B / self.denom
        B = self._ax(self.Vx, B, 0); B = self._ax(self.Vy, B, 1); B = self._ax(self.Vz, B, 2)
        return B.reshape(-1)

    def smear(self, dn):
        rho = np.zeros((self.nx, self.ny, self.nz))
        for (ix, iy, iz, g), q in zip(self.stamps, dn):
            rho[np.ix_(ix, iy, iz)] += q * g
        return rho

    def sample(self, phi):
        gx, gy, gz = self.grids
        out = np.empty(len(self.coords))
        for a, (x, y, zc) in enumerate(self.coords):
            fi = np.clip(x / self.dsp[0], 0, self.nx - 1.001)
            fj = np.clip(y / self.dsp[1], 0, self.ny - 1.001)
            fk = np.clip(zc / self.dsp[2], 0, self.nz - 1.001)
            i0, j0, k0 = int(fi), int(fj), int(fk)
            dx, dy, dz = fi - i0, fj - j0, fk - k0
            v = 0.0
            for u in (0, 1):
                for w in (0, 1):
                    for t in (0, 1):
                        wt = (1 - dx if u == 0 else dx) * (1 - dy if w == 0 else dy) * (1 - dz if t == 0 else dz)
                        v += wt * phi[i0 + u, j0 + w, k0 + t]
            out[a] = v
        return out

    def shell_average(self, phi):
        """Onsite potential = <g_a(r) phi(r)> = int g_a phi dV over each atom's own
        charge shell (g_a normalized to 1).  The orbital-resolved replacement for the
        point-sample: captures the near-field curvature the point value misses."""
        out = np.empty(len(self.coords))
        for a, (ix, iy, iz, g) in enumerate(self.stamps):
            out[a] = float((g * phi[np.ix_(ix, iy, iz)]).sum() * self.dvol)
        return out

    def onsite(self, phi):
        return self.shell_average(phi) if self.readback == "avg" else self.sample(phi)

    def step(self, dn):
        b = ((-QE) * self.smear(dn) * 1e30 / EPS0)[:, :, 1:-1].copy()
        if self.kappa2:
            b += self.kappa2 * self.prev[:, :, 1:-1]
        phi = np.zeros((self.nx, self.ny, self.nz))
        phi[:, :, 1:-1] = self._solve(b.reshape(-1)).reshape(self.nx, self.ny, self.Kz)
        self.prev = phi
        return self.onsite(phi), phi      # shell-average when orbital-resolved

    def step_abs(self, dn_source, vbi):
        """From-scratch vacuum Poisson, split phi = ramp + phi_screen:

          * ramp(z) = vbi * z / L is the fixed HARMONIC built-in-potential piece
            (electrode Fermi offset / depletion dipole -> Dirichlet BC 0..vbi);
            it carries NO interior charge and is NOT Debye-screened.
          * phi_screen solves (-lap + kappa2) phi_s = (-e)*smear(dn_source)/eps0
            + kappa2*phi_s_prev on homogeneous Dirichlet z-faces.  The kappa2 term
            is a fixed-point-preserving Debye PRECONDITIONER (drops out when
            phi_s==phi_s_prev, leaving pure vacuum -lap phi_s = rho/eps0) that
            tames the huge vacuum-Poisson gain; NEGF still supplies the physical
            screening.  dn_source = (n - n_neutral) - dop_ion."""
        gz = self.grids[2]
        ramp = (vbi * gz / gz[-1])[None, None, :]
        b = ((-QE) * self.smear(dn_source) * 1e30 / EPS0)[:, :, 1:-1].copy()
        if self.kappa2:
            b += self.kappa2 * self.prev[:, :, 1:-1]
        phi_s = np.zeros((self.nx, self.ny, self.nz))
        phi_s[:, :, 1:-1] = self._solve(b.reshape(-1)).reshape(self.nx, self.ny, self.Kz)
        self.prev = phi_s
        phi = phi_s + ramp
        return self.onsite(phi), phi


# ------------------------------------------------------------------------ SCF
def run(data_dir, sigma="qatk", max_iter=80, mixp=0.5, tol=1e-4,
        lam_TF=2.0, a_orb=3.0, verbose=True):
    dev = load_device(data_dir)
    z = dev["coords"][:, 2]
    dens = ArcDensity(dev, sigma=sigma)
    pois = DeviationPoisson(dev["phi_grid"], dev["dsp"], dev["coords"],
                            a_orb=a_orb, lam_TF=lam_TF)
    Vbi = float(dev["phi_grid"][:, :, -1].mean() - dev["phi_grid"][:, :, 0].mean())
    n_ref = dev["n_ref"]
    phi_at = Vbi * (z - z.min()) / (z.max() - z.min())      # cold ramp
    phi_grid = dev["phi_grid"]
    for it in range(max_iter):
        n_atom = dens.n_atom(phi_at)
        dphi_at, dphi_grid = pois.step(n_atom - n_ref)
        phi_new = dev["phi_qatk_at"] + dphi_at
        d = float(np.abs(phi_new - phi_at).max())
        phi_at = (1 - mixp) * phi_at + mixp * phi_new
        phi_grid = phi_grid.copy()             # full grid = QATK ref + deviation
        rms = float(np.sqrt(np.mean(((n_atom - n_ref) * 1e3) ** 2)))
        if verbose:
            print(f"  it{it:3d} |dphi|={d:.3e} V  n(z)rms={rms:.4f} me  "
                  f"n_tot={n_atom.sum():.3f}", flush=True)
        if d < tol:
            break
    n_atom = dens.n_atom(phi_at)
    # final full-grid potential (QATK reference frame + our converged deviation)
    _, dphi_grid = pois.step(n_atom - n_ref)
    phi_grid_full = dev["phi_grid"] + dphi_grid
    n_grid = pois.smear(n_atom - n_ref)        # electron-difference density on grid
    out = dict(dev=dev, n_atom=n_atom, phi_at=phi_at, phi_grid=phi_grid_full,
               n_grid=n_grid, z=z)
    _report(out)
    np.savez(Path(__file__).resolve().parent / "ch_gnr_scf_result.npz",
             z=z, n=n_atom, n_qatk=dev["n_ref"], phi=phi_at,
             phi_qatk=dev["phi_qatk_at"], Z=dev["Z"], coords=dev["coords"],
             phi_grid=phi_grid_full, dphi_grid=dphi_grid, n_grid=n_grid,
             dsp=dev["dsp"])
    return out


BOHR_A = 0.52917721092
HARTREE_eV = 27.211386245988


def dftb_charge_widths(dev):
    """Per-atom Slater-shell 1/e-length (A) for the orbital-resolved Hartree:
    tau = 3.2*U (atomic units) is the DFTB2 gamma charge width whose self-Hartree
    energy = U; width w = 1/tau.  U per element from huckel_params.json."""
    J = json.loads((Path(dev["dir"]) / "huckel_params.json").read_text())
    U = {int(e["Z"]): float(e["hubbard_U_eV"][0]) for e in J["elements"].values()}
    w = np.empty(len(dev["Z"]))
    for a, z in enumerate(dev["Z"]):
        tau_bohr = 3.2 * (U[int(z)] / HARTREE_eV)     # 1/Bohr
        w[a] = BOHR_A / tau_bohr                       # 1/e length in Angstrom
    return w


def gauss_charge_widths(dev):
    """Per-atom GAUSSIAN charge width sigma (A) for a POINT-sampled onsite readback.

    Condition: the potential at the nucleus of a normalised Gaussian charge is
    phi(0) = sqrt(2/pi)/sigma (atomic units); requiring that on-site response to equal
    the Hubbard U gives sigma = sqrt(2/pi)/U.  This is the point-readback analogue of
    DFTB2's tau = 3.2 U (which is the SHELL-AVERAGED Slater condition).
    C: 1.1256 A, H: 0.8942 A.  Best kernel measured on both the doping response
    (1.35 mV) and the neutral baseline (12.3 meV) -- and derived purely from
    huckel_params.json, so it needs nothing from QATK's density/potential grids."""
    J = json.loads((Path(dev["dir"]) / "huckel_params.json").read_text())
    U = {int(e["Z"]): float(e["hubbard_U_eV"][0]) for e in J["elements"].values()}
    out = np.empty(len(dev["Z"]))
    for a, z in enumerate(dev["Z"]):
        uh = U[int(z)] / HARTREE_eV                     # Hartree
        out[a] = (np.sqrt(2.0 / np.pi) / uh) * BOHR_A   # Bohr -> Angstrom
    return out


def dopant_ion_per_atom(dev):
    """Ionized-dopant charge (units of e, +donor/-acceptor) per atom: n-side (z>=zj)
    C atoms get n_type, p-side C atoms get p_type, H undoped.  From metadata
    (memory electrode-scf-rigid-compensation)."""
    comp = dev["comp"]; z = dev["coords"][:, 2]; Z = dev["Z"]
    dop = np.zeros(len(z))
    isC = (Z == 6)
    dop[isC & (z >= dev["zj"])] = float(comp["n_type"])
    dop[isC & (z < dev["zj"])] = float(comp["p_type"])
    return dop


def run_absolute(data_dir, data_dir_neutral, sigma="sancho_rubio", max_iter=120,
                 mixp=0.3, tol=1e-4, a_orb=3.0, lam_TF=2.0, buffer_layers=2,
                 lead_clamp=1, Vbi=None, Ef=None, verbose=True,
                 clamp_mode="mean", kernel="gaussU", electrode_pin=True):
    """Genuine from-scratch NEGF+Poisson (no QATK-frame crutch).

    Baseline = NEUTRAL bare H (data_dir_neutral); doping response is predicted:
      * device H each iter = H_neutral - dftb_perturb(phi_at)  (full SCC-DFTB),
      * leads = neutral bare H rigidly shifted (0 left / Vbi right),
      * phi_at = Vbi ramp (Dirichlet BC) + vacuum Poisson of the net doping charge,
      * `lead_clamp` outermost principal layers per side pinned to the electrode
        bulk potential (0 / Vbi) -- the ONLY clamp needed for device<->lead
        consistency, since only the outermost PL must match the semi-infinite bulk;
        the inner scattering-region layers screen freely (recovers the physical
        depletion overshoot the old flat buffer-clamp erased).
      * `buffer_layers` principal layers per side excluded from the reported
        interior n(z)/phi(z) (surface-GF floor); this is a REPORTING mask only and
        is decoupled from `lead_clamp`.
    QATK inputs used: bare TB H/S + static Hueckel params + the scalar electrode
    Vbi/Ef (from the isolated-electrode SCF).  Everything else is predicted.
    """
    dev = load_device(data_dir)                      # doped: geometry, QATK refs (compare only)
    H_neutral = np.load(Path(data_dir_neutral) / "H_device.npy").astype(np.complex128)
    n_neutral = np.load(Path(data_dir_neutral) / "mulliken_qatk_per_atom.npy").astype(float)
    S = dev["S"]; opa = dev["opa"]; off = dev["off"]; b = dev["block"]
    N = dev["H"].shape[0]; nb = N // b
    z = dev["coords"][:, 2]
    lay = np.array([off[a] // b for a in range(len(opa))])
    if Vbi is None:
        Vbi = float(dev["phi_grid"][:, :, -1].mean() - dev["phi_grid"][:, :, 0].mean())
    if Ef is not None:
        dev["Ef"] = float(Ef)

    # leads: neutral bare H rigidly shifted (phi=0 on left PL, Vbi on right PL)
    phi_lead = np.where(lay <= buffer_layers - 1, 0.0,
                        np.where(lay >= nb - buffer_layers, Vbi,
                                 Vbi * (lay - (buffer_layers - 1)) / (nb - 2 * buffer_layers + 1)))
    dev["H"] = dftb_perturb(H_neutral, phi_lead, S, opa)
    dens = ArcDensity(dev, sigma=sigma)
    dens.H_baseline = H_neutral

    if kernel == "shell3.2U":
        widths, smear, readback = dftb_charge_widths(dev), "slater", "avg"
    else:                                    # "gaussU": sigma = sqrt(2/pi)/U, point
        widths, smear, readback = gauss_charge_widths(dev), "gauss", "point"
    pois = DeviationPoisson(dev["phi_grid"], dev["dsp"], dev["coords"],
                            a_orb=a_orb, lam_TF=lam_TF, widths=widths,
                            smear=smear, readback=readback)  # kappa2 = FP precond.
    dop = dopant_ion_per_atom(dev)

    buf = (lay < buffer_layers) | (lay >= nb - buffer_layers)
    interior = ~buf
    zmin, zmax = z.min(), z.max()
    ramp = Vbi * (z - zmin) / (zmax - zmin)
    mL = lay < lead_clamp
    mR = lay >= nb - lead_clamp

    def _clamp(p):
        """Impose the electrode boundary condition on the terminal PL(s).

        clamp_mode='flat'  : pin every atom of the PL to the bulk value (0 / Vbi).
        clamp_mode='mean'  : pin only the PL MEAN, leaving the INTRA-CELL structure
                             to the Poisson solve.  'flat' over-constrains: phi_exact
                             has real intra-cell structure at the contacts (rms 4.9 mV
                             on PL0, 5.9 mV on PL9) which a single constant cannot
                             represent, and the resulting error is exactly that
                             structure (see diagnostics/decompose_density_error.py).
                             Only the PL mean is fixed by the semi-infinite bulk.
        """
        if clamp_mode == "mean":
            p[mL] -= p[mL].mean()
            p[mR] += Vbi - p[mR].mean()
        else:
            p[mL] = 0.0
            p[mR] = Vbi
        return p

    phi_at = _clamp(ramp.copy())                         # cold start

    for it in range(max_iter):
        n_atom = dens.n_atom_abs(phi_at)
        src = (n_atom - n_neutral) - dop                 # net electron-equiv source
        if electrode_pin:
            # QATK's electrode extension (1 PL/side) is pinned to the BULK electrode,
            # which is neutral at phi_bulk=0, so it contributes no charge to the Poisson.
            src[mL] = 0.0
            src[mR] = 0.0
        phi_samp, _ = pois.step_abs(src, Vbi)
        phi_new = _clamp(phi_samp.copy())
        d = float(np.abs(phi_new - phi_at).max())
        phi_at = (1 - mixp) * phi_at + mixp * phi_new
        dn_i = (n_atom - dev["n_ref"])[interior] * 1e3
        if verbose:
            print(f"  it{it:3d} |dphi|={d:.3e} V  interior n(z)rms={np.sqrt((dn_i**2).mean()):.4f} me"
                  f"  n_tot={n_atom.sum():.3f}", flush=True)
        if d < tol:
            break

    n_atom = dens.n_atom_abs(phi_at)
    _, phi_grid = pois.step_abs((n_atom - n_neutral) - dop, Vbi)
    out = dict(dev=dev, n_atom=n_atom, phi_at=phi_at, z=z, lay=lay,
               interior=interior, buffer_layers=buffer_layers, Vbi=Vbi,
               n_neutral=n_neutral, phi_grid=phi_grid)
    _report_abs(out)
    np.savez(Path(__file__).resolve().parent / "ch_gnr_scf_abs_result.npz",
             z=z, n=n_atom, n_qatk=dev["n_ref"], n_neutral=n_neutral,
             phi=phi_at, phi_qatk=dev["phi_qatk_at"], Z=dev["Z"],
             coords=dev["coords"], lay=lay, interior=interior, Vbi=Vbi)
    return out


def _report_abs(out):
    dev, n, phi = out["dev"], out["n_atom"], out["phi_at"]
    it = out["interior"]
    dn = (n - dev["n_ref"]) * 1e3
    dp = (phi - dev["phi_qatk_at"]) * 1e3
    print("=" * 64)
    print("C-H GNR FROM-SCRATCH NEGF+Poisson vs QATK  (Vbi=%.4f V, buffer=%d PL)"
          % (out["Vbi"], out["buffer_layers"]))
    print("  interior n(z):   rms=%.4f me   max=%.4f me"
          % (np.sqrt((dn[it]**2).mean()), np.abs(dn[it]).max()))
    print("  interior phi(z): rms=%.4f mV   max=%.4f mV"
          % (np.sqrt((dp[it]**2).mean()), np.abs(dp[it]).max()))
    print("  (all atoms n rms=%.4f me)" % np.sqrt((dn**2).mean()))


def _report(out):
    dev, n, phi = out["dev"], out["n_atom"], out["phi_at"]
    dn = (n - dev["n_ref"]) * 1e3
    dp = (phi - dev["phi_qatk_at"]) * 1e3
    print("=" * 60)
    print("C-H GNR equilibrium NEGF+Poisson vs QATK")
    print(f"  n(z):   rms={np.sqrt((dn**2).mean()):.4f} me   max={np.abs(dn).max():.4f} me")
    print(f"  phi(z): rms={np.sqrt((dp**2).mean()):.4f} mV   max={np.abs(dp).max():.4f} mV")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["qatk_frame", "absolute"], default="qatk_frame")
    ap.add_argument("--sigma", choices=["qatk", "sancho_rubio"], default="qatk")
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--buffer", type=int, default=2, help="interior reporting-exclusion PLs per side (absolute)")
    ap.add_argument("--lead-clamp", type=int, default=1,
                    help="outermost PLs per side pinned to 0/Vbi for lead consistency (absolute)")
    ap.add_argument("--data", default=str(_SRC / "data" / "TB_ch_gnr_pn_0.004"))
    ap.add_argument("--data-neutral", default=str(_SRC / "data" / "TB_ch_gnr_pn_0"))
    a = ap.parse_args()
    if a.mode == "absolute":
        run_absolute(a.data, a.data_neutral, sigma=a.sigma, max_iter=a.iters,
                     mixp=a.mix, buffer_layers=a.buffer, lead_clamp=a.lead_clamp)
    else:
        run(a.data, sigma=a.sigma, max_iter=a.iters, mixp=a.mix)
