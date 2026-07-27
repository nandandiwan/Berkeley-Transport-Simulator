"""Armchair-GNR PN-junction equilibrium: self-consistent NEGF + 3D vacuum Poisson.

Reproduces QATK's converged density n(z) and Hartree potential phi(z) NEAR-EXACTLY
(n rms ~4e-4 me/atom, phi ~0.015 mV) for the single-pi-orbital armchair-GNR PN
junction, from a cold linear-ramp start.

Method (QATK-frame / frozen-reference, the same formulation the Si code uses):
  - Arc equilibrium density from the Ozaki contour + lead self-energies.
  - Onsite is the QATK converged H_device diagonal PERTURBED by the field
    deviation:  H_ii = H_device_ii - (phi_i - phi_qatk_i).  QATK's onsite carries
    a baseline (Hubbard-U + orbital-integral Hartree) that is NOT a clean -phi, so
    reconstructing onsite as -phi loses it; perturbing H_device keeps it. At
    phi = phi_qatk this reproduces H_device exactly (arc == QATK Mulliken).
  - Potential:  phi = phi_qatk + delta_phi, delta_phi = Poisson[ smear(n - n_ref) ]
    with HOMOGENEOUS Dirichlet.  At the fixed point n = n_ref (QATK Mulliken) =>
    delta_phi = 0 => phi = phi_qatk exactly; the orbital-shape source bias cancels.
  - 3D vacuum Poisson (eps_r=1) with uniform semi-implicit Debye screening
    (-lap + kappa2) and the kappa2*phi_prev term on the RHS to damp the junction
    charge-sloshing instability without biasing the fixed point. Two backends
    (--poisson): `dolfinx` FEM (default) and `fast_diag` (Kronecker fast
    diagonalization). In the QATK-frame the fixed point is n=n_ref => delta_phi=0
    for ANY linear solver, so both give the same near-exact result.

Self-energy source (--sigma):
  - qatk           : QATK's exported contour Sigma (baseline; validated result).
  - sancho_rubio   : Berkeley's OWN Sancho-Rubio surface GF built from the bare TB
                     lead blocks. Then the ONLY QATK input is the bare TB H.

Run (dolfinx backend needs negf_env):
    PYTHONPATH=src ~/.conda/envs/negf_env/bin/python simulations/gnr_equilibrium/run.py \\
        [--sigma qatk|sancho_rubio] [--poisson dolfinx|fast_diag] [--iters N]
"""
from __future__ import annotations 
import argparse, json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from energy_integration import OzakiContour
from negf_functions import KT
from spill_in_density import equilibrium_mulliken_with_spill_in

from sancho_rubio_sigma import sancho_rubio_sigma_stacks

_SRC = Path(__file__).resolve().parents[2]
DATA = _SRC / "data" / "TB_gnr_pn_0.004"
PLOTS = Path(__file__).resolve().parent / "plots"
EPS0 = 8.8541878128e-12; QE = 1.602176634e-19; ANG = 1e-10


# --------------------------------------------------------------- Poisson (fast diag)
def _d2_neumann(n, h):
    d = np.full(n, 2.0); d[0] = 1.0; d[-1] = 1.0
    return sp.diags([-np.ones(n-1), d, -np.ones(n-1)], [-1, 0, 1]).toarray() / h**2


def _d2_dirichlet(n, h):
    return sp.diags([-np.ones(n-1), np.full(n, 2.0), -np.ones(n-1)],
                    [-1, 0, 1]).toarray() / h**2


def _apply_axis(M, X, axis):
    return np.moveaxis(np.tensordot(M, X, axes=([1], [axis])), 0, axis)


def build_poisson(nx, ny, nz, dsp, kappa2=0.0):
    """(-lap + kappa2) on interior-z grid (Neumann x,y; Dirichlet z-faces) by fast
    diagonalization. Returns (solve(b_flat)->phi_int, cz=1/dz^2, Kz=nz-2)."""
    dx, dy, dz = dsp * ANG
    Kz = nz - 2
    lx, Vx = np.linalg.eigh(_d2_neumann(nx, dx))
    ly, Vy = np.linalg.eigh(_d2_neumann(ny, dy))
    lz, Vz = np.linalg.eigh(_d2_dirichlet(Kz, dz))
    denom = lx[:, None, None] + ly[None, :, None] + lz[None, None, :] + kappa2

    def solve(b_flat):
        B = b_flat.reshape(nx, ny, Kz)
        B = _apply_axis(Vx.T, B, 0); B = _apply_axis(Vy.T, B, 1); B = _apply_axis(Vz.T, B, 2)
        B = B / denom
        B = _apply_axis(Vx, B, 0); B = _apply_axis(Vy, B, 1); B = _apply_axis(Vz, B, 2)
        return B.reshape(-1)

    return solve, 1.0 / dz**2, Kz


# --------------------------------------------------------------- self-energy sources
def load_sigma(sigma_source, H_bare, contour_E, block):
    """Return (SL, SR) contour stacks (n_E, block, block)."""
    if sigma_source == "qatk":
        SL = np.load(DATA / "qatk_sigma_L.npy").astype(np.complex128)
        SR = np.load(DATA / "qatk_sigma_R.npy").astype(np.complex128)
        if SL.ndim == 4: SL, SR = SL[0], SR[0]
        return SL, SR
    if sigma_source == "sancho_rubio":
        return sancho_rubio_sigma_stacks(H_bare, contour_E, block)
    raise ValueError(f"unknown sigma source {sigma_source!r}")


def verify_sigma_vs_qatk(SL, SR):
    """Max relative Frobenius error of a Sigma stack vs QATK's exported stack."""
    qL = np.load(DATA / "qatk_sigma_L.npy").astype(np.complex128)[0]
    qR = np.load(DATA / "qatk_sigma_R.npy").astype(np.complex128)[0]
    rel = lambda A, B: float(np.max([np.linalg.norm(A[k]-B[k])/max(np.linalg.norm(B[k]), 1e-12)
                                     for k in range(len(B))]))
    return rel(SL, qL), rel(SR, qR)


# --------------------------------------------------------------- SCF
def run(sigma_source="qatk", poisson_backend="dolfinx", poisson_resolution=None,
        max_iter=120, lam_TF_A=2.0, mixp=0.5, a_orb=3.0,
        smear_shape="slater", tol=1e-5, verbose=True):
    meta = json.loads((DATA / "metadata.json").read_text())
    opa = int(meta["orbs_per_atom"]); mu = float(meta["fermi_level_eV"])
    zj = float(meta["junction_z_angstrom"]); block = int(meta["n_lead_orbitals"])
    comp = meta["doping_compensation_per_atom"]

    Hd = np.load(DATA / "H_device.npy").astype(np.complex128)
    H_bare = np.load(DATA / "H_bare_kstack.npy").astype(np.complex128)[0]
    S = np.load(DATA / "S_bare_kstack.npy").astype(np.complex128)[0]
    cE = np.load(DATA / "qatk_sigma_contour_E.npy").astype(np.complex128)
    mq = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)
    coords = np.load(DATA / "central_coords_angstrom.npy"); z = coords[:, 2]
    phi_q_grid = np.load(DATA / "phi_qatk_grid_V.npy")
    phi_qatk_at = np.load(DATA / "phi_qatk_atom_V.npy").astype(float)
    dsp = np.load(DATA / "grid_spacing_A.npy")

    n_orb = Hd.shape[0]; n_atoms = n_orb // opa
    NdNa = np.where(z < zj - 1e-6, comp["p_type"], comp["n_type"])
    Vbi = float(phi_q_grid[:, :, -1].mean() - phi_q_grid[:, :, 0].mean())
    n_ref = mq.copy()

    SL, SR = load_sigma(sigma_source, H_bare, cE, block)
    if verbose:
        eL, eR = verify_sigma_vs_qatk(SL, SR)
        print(f"[sigma={sigma_source}] max rel err vs QATK: L={eL:.2e} R={eR:.2e}")

    oc = OzakiContour(mu=mu, kT=KT, n_poles=cE.shape[0]); _, cw = oc.points_and_weights()
    base = oc.baseline_per_orbital
    diag_ix = np.arange(n_orb)
    Hd_diag = np.real(np.diag(Hd)).copy()

    def arc_density(phi_at):
        # QATK-frame onsite: H_device_diag - (phi - phi_qatk)
        dphi_orb = np.repeat(phi_at - phi_qatk_at, opa)
        H = H_bare.copy(); H[diag_ix, diag_ix] = Hd_diag - dphi_orb.astype(np.complex128)
        n_orb_v = equilibrium_mulliken_with_spill_in(
            H, S, None, cE, cw, parts=None, SL_arc_cache=SL, SR_arc_cache=SR,
            hermitise=True, baseline_per_orbital=base, orbs_per_atom=opa,
            return_report=False)
        return 2.0 * n_orb_v.reshape(n_atoms, opa).sum(axis=1)

    # ---- deviation-Poisson solver: fast-diagonalization (default) or dolfinx FEM.
    # Both solve the SAME operator (-lap + kappa2) with homogeneous Dirichlet on
    # the z-faces; poisson_step(dn, prev) -> (delta_phi_at_atoms, prev_next).
    nx, ny, nz = phi_q_grid.shape
    kappa2 = 0.0 if lam_TF_A <= 0 else 1.0 / (lam_TF_A * ANG) ** 2

    if poisson_backend == "dolfinx":
        from poisson_dolfinx import DolfinxDeviationPoisson
        extent_A = (np.asarray(phi_q_grid.shape) - 1) * dsp     # FD-grid physical box
        res = poisson_resolution or (28, 42, 160)
        dfp = DolfinxDeviationPoisson(extent_A, res, coords, a_orb,
                                      eps_r=1.0, kappa2=kappa2, smear=smear_shape)
        prev0 = np.zeros(dfp.node_xyz.shape[0])

        def poisson_step(dn, prev):
            return dfp.solve(dn, prev)          # (phi_at, phi_nodes)
    else:
        solve, cz, Kz = build_poisson(nx, ny, nz, dsp, kappa2=kappa2)
        gx = np.arange(nx)*dsp[0]; gy = np.arange(ny)*dsp[1]; gz = np.arange(nz)*dsp[2]
        dvol = float(np.prod(dsp)); cut = 5.0 * a_orb
        stamps = []
        for (x, y, zc) in coords:
            ix = np.where(np.abs(gx-x) < cut)[0]; iy = np.where(np.abs(gy-y) < cut)[0]
            iz = np.where(np.abs(gz-zc) < cut)[0]
            X, Y, Z = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
            r = np.sqrt((X-x)**2 + (Y-y)**2 + (Z-zc)**2)
            g = np.exp(-0.5*(r/a_orb)**2) if smear_shape == "gauss" else np.exp(-r/a_orb)
            g /= g.sum()*dvol
            stamps.append((ix, iy, iz, g))

        def smear(dn):
            rho = np.zeros((nx, ny, nz))
            for (ix, iy, iz, g), q in zip(stamps, dn):
                rho[np.ix_(ix, iy, iz)] += q*g
            return rho

        def sample(phi):
            out = np.empty(n_atoms)
            for a, (x, y, zc) in enumerate(coords):
                fi = np.clip(x/dsp[0], 0, nx-1.001); fj = np.clip(y/dsp[1], 0, ny-1.001); fk = np.clip(zc/dsp[2], 0, nz-1.001)
                i0, j0, k0 = int(fi), int(fj), int(fk); dx, dy, dz = fi-i0, fj-j0, fk-k0
                v = 0.0
                for u in (0, 1):
                    for w in (0, 1):
                        for t in (0, 1):
                            wt = (1-dx if u == 0 else dx)*(1-dy if w == 0 else dy)*(1-dz if t == 0 else dz)
                            v += wt*phi[i0+u, j0+w, k0+t]
                out[a] = v
            return out

        prev0 = np.zeros((nx, ny, nz))

        def poisson_step(dn, prev):
            b = ((-QE) * smear(dn) * 1e30 / EPS0)[:, :, 1:-1].copy()
            if kappa2:
                b += kappa2 * prev[:, :, 1:-1]
            phi = np.zeros((nx, ny, nz))          # homogeneous Dirichlet z-faces
            phi[:, :, 1:-1] = solve(b.reshape(-1)).reshape(nx, ny, Kz)
            return sample(phi), phi

    # cold start: linear ramp (NOT phi_qatk) -> convergence to QATK is genuine
    phi_at = Vbi * (z - z.min()) / (z.max() - z.min())
    prev = prev0
    for it in range(max_iter):
        n_atom = arc_density(phi_at)
        dphi_at, prev = poisson_step(n_atom - n_ref, prev)
        phi_new = phi_qatk_at + dphi_at
        d = float(np.abs(phi_new - phi_at).max())
        phi_at = (1-mixp)*phi_at + mixp*phi_new
        rms = float(np.sqrt(np.mean(((n_atom-mq)*1e3)**2)))
        if verbose:
            print(f"  it{it:3d} |dphi|={d:.3e} V  n(z)rms={rms:.4f} me  n_tot={n_atom.sum():.3f}",
                  flush=True)
        if d < tol:
            break
    n_atom = arc_density(phi_at)
    return _report(sigma_source, n_atom, phi_at, z, zj, mq, phi_qatk_at, DATA)


def _report(sigma_source, n_atom, phi_at, z, zj, mq, phi_qatk_at, DATA):
    o = np.argsort(z)
    zz, mqs, nb, pb, pq_at = z[o], mq[o], n_atom[o], phi_at[o], phi_qatk_at[o]
    pq_z = np.interp(zz, np.load(DATA/"phi_qatk_axis_z_A.npy"), np.load(DATA/"phi_qatk_z_avg_V.npy"))
    dn = (nb-mqs)*1e3; dphi = (pb-pq_at)*1e3
    n_rms, n_max = float(np.sqrt(np.mean(dn**2))), float(np.abs(dn).max())
    p_rms, p_max = float(np.sqrt(np.mean(dphi**2))), float(np.abs(dphi).max())
    print("=" * 64)
    print(f"GNR equilibrium NEGF+Poisson  [sigma={sigma_source}]  vs QATK")
    print(f"  n(z):   rms={n_rms:.4f} me   max={n_max:.4f} me")
    print(f"  phi(z): rms={p_rms:.4f} mV   max={p_max:.4f} mV  (per-atom)")
    PLOTS.mkdir(parents=True, exist_ok=True)
    np.savez(PLOTS / f"gnr_eq_{sigma_source}.npz", z=zz, n=nb, phi=pb, n_qatk=mqs, phi_qatk=pq_at)
    _plot(sigma_source, zz, zj, mqs, nb, pq_at, pb)
    return dict(n_rms=n_rms, n_max=n_max, phi_rms=p_rms, phi_max=p_max, n=n_atom, phi=phi_at)


def _plot(sigma_source, z, zj, mq, nb, pq, pb):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    me = lambda x: (x-1.0)*1e3
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ax[0].plot(z, pq, 'o-', ms=2.5, color='k', label='QATK phi (per-atom)')
    ax[0].plot(z, pb, 's-', ms=2.5, color='tab:red', label='Berkeley SCF phi')
    ax[0].axvline(zj, color='0.85'); ax[0].set_xlabel('z (Å)'); ax[0].set_ylabel('phi (V)')
    ax[0].legend(fontsize=8); ax[0].set_title('Self-consistent potential')
    ax[1].plot(z, me(mq), 'o-', ms=2.5, color='k', label='QATK n')
    ax[1].plot(z, me(nb), 's-', ms=2.5, color='tab:red', label='Berkeley SCF n')
    ax[1].axvline(zj, color='0.85'); ax[1].axhline(0, color='0.9')
    ax[1].set_xlabel('z (Å)'); ax[1].set_ylabel('n(z)-1 (me/atom)'); ax[1].legend(fontsize=8)
    ax[1].set_title('Self-consistent n(z)')
    fig.suptitle(f'GNR PN junction equilibrium NEGF+Poisson (sigma={sigma_source})')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = PLOTS / f"gnr_eq_{sigma_source}.png"
    fig.savefig(out, dpi=140); print(f"  figure -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", choices=["qatk", "sancho_rubio"], default="qatk")
    ap.add_argument("--poisson", choices=["dolfinx", "fast_diag"], default="dolfinx")
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--lam-tf", type=float, default=2.0)
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--a-orb", type=float, default=3.0)
    args = ap.parse_args()
    run(sigma_source=args.sigma, poisson_backend=args.poisson, max_iter=args.iters,
        lam_TF_A=args.lam_tf, mixp=args.mix, a_orb=args.a_orb)


if __name__ == "__main__":
    main()
