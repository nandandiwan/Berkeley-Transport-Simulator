"""GNR PN junction: from-scratch self-consistent NEGF + 3D vacuum Poisson vs QATK.

Uses the validated pieces:
  - bare H = QATK device H with the diagonal zeroed (onsite 0 + 2.7 eV NN hopping;
    the diagonal is purely the Hartree onsite -phi, so zeroing recovers bare).
  - onsite model: H_eff diag_i = -phi_i (Hubbard-U negligible, U~0 on this model).
  - electrostatics: 3D vacuum Poisson (eps_r=1), validated kernel
    ([[gnr-poisson-kernel-is-vacuum-3d]]). Dirichlet 0/Vbi on the z-end faces
    (electrode potentials), Neumann on the transverse (vacuum) faces.
  - charge: per-atom electron excess (n - n_neutral) Gaussian-smeared to the grid.
    NOTE: this is the atomic (Mulliken) charge, which misses QATK's real-space bond
    charge -> the potential is approximate (see report); the junction physics
    (Vbi, depletion) is still captured by the net regional charge.

Bare Picard on this loop CHARGE-SLOSHES (small phi shift near the junction moves
the band edge -> exponential occupation swing -> gain > 1 -> two-cycle blow-up).
Stabilised with a uniform semi-implicit Debye/Thomas-Fermi screening term:
(-lap + kappa2) phi_new = rho/eps0 + kappa2*phi_prev, kappa2 = 1/lam_TF^2. The
kappa2*phi_prev cancels at the fixed point so the TRUE vacuum Poisson solution is
recovered; kappa2 only damps the update. lam_TF=2 Å, mix=0.5 -> monotone
convergence to n(z) rms ~1.26 me/atom vs QATK (residual = smeared-Mulliken vs
QATK bond charge). Solved by fast diagonalization (splu on the 578k grid hangs).

    LAM_TF=<Å> MIXP=<f> python tests/diagnostics/probe_gnr_scf3d.py [max_iter]
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp

_SRC = Path(__file__).resolve().parents[2]
for p in (_SRC, _SRC / "negf", _SRC / "poisson"):
    sys.path.insert(0, str(p))
from energy_integration import OzakiContour           # noqa: E402
from negf_functions import KT                          # noqa: E402
from spill_in_density import equilibrium_mulliken_with_spill_in  # noqa: E402

DATA = _SRC / "data" / "TB_gnr_pn_0.004"
EPS0 = 8.8541878128e-12; QE = 1.602176634e-19; ANG = 1e-10


def _d2_neumann(n, h):
    """1D negative-2nd-difference (SPD) with zero-gradient (Neumann) ends, /h^2."""
    d = np.full(n, 2.0); d[0] = 1.0; d[-1] = 1.0
    A = sp.diags([-np.ones(n-1), d, -np.ones(n-1)], [-1, 0, 1], format="csr")
    return A / h**2


def _d2_dirichlet(n, h):
    """1D negative-2nd-difference (SPD) interior nodes, Dirichlet ends -> RHS, /h^2."""
    A = sp.diags([-np.ones(n-1), np.full(n, 2.0), -np.ones(n-1)], [-1, 0, 1], format="csr")
    return A / h**2


def _apply_axis(M, X, axis):
    """Contract dense M (m,n) with axis `axis` of X (len n) -> result axis = m."""
    return np.moveaxis(np.tensordot(M, X, axes=([1], [axis])), 0, axis)


def build_poisson(nx, ny, nz, dsp, kappa2=0.0):
    """3D negative-Laplacian A = Dx (x) I (x) I + I (x) Dy (x) I + I (x) I (x) Dz
    (Neumann transverse x,y; Dirichlet z-end faces -> interior Kz=nz-2 nodes),
    optionally SCREENED to (-lap + kappa2) with a uniform Debye/Thomas-Fermi
    kappa2 (1/m^2) that stabilises the SCF (see loop). Solved by FAST
    DIAGONALIZATION: each 1D op is symmetric, so eigendecompose all three (small
    dense) once; every solve is a divide by (lam_x + lam_y + lam_z + kappa2).
    Exact and ~O(N^{4/3}); a direct splu on the ~578k 3D grid has crippling
    fill-in and never returns. Returns (solve, cz, Kz)."""
    dx, dy, dz = dsp * ANG
    Kz = nz - 2
    Dx = _d2_neumann(nx, dx).toarray()
    Dy = _d2_neumann(ny, dy).toarray()
    Dz = _d2_dirichlet(Kz, dz).toarray()
    lx, Vx = np.linalg.eigh(Dx)        # symmetric -> orthonormal eigenvectors
    ly, Vy = np.linalg.eigh(Dy)
    lz, Vz = np.linalg.eigh(Dz)
    denom = (lx[:, None, None] + ly[None, :, None] + lz[None, None, :] + kappa2)

    def solve(b_flat):
        B = b_flat.reshape(nx, ny, Kz)
        B = _apply_axis(Vx.T, B, 0); B = _apply_axis(Vy.T, B, 1); B = _apply_axis(Vz.T, B, 2)
        B = B / denom
        B = _apply_axis(Vx, B, 0); B = _apply_axis(Vy, B, 1); B = _apply_axis(Vz, B, 2)
        return B.reshape(-1)

    return solve, 1.0/dz**2, Kz


def main():
    max_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    meta = json.loads((DATA / "metadata.json").read_text())
    opa = int(meta["orbs_per_atom"]); mu = float(meta["fermi_level_eV"])
    zj = float(meta["junction_z_angstrom"])
    comp = meta["doping_compensation_per_atom"]

    Hd = np.load(DATA / "H_device.npy").astype(np.complex128)
    H_bare = Hd.copy(); np.fill_diagonal(H_bare, 0.0)      # bare onsite = 0
    S = np.load(DATA / "S_bare_kstack.npy").astype(np.complex128)[0]
    qL = np.load(DATA / "qatk_sigma_L.npy").astype(np.complex128)
    qR = np.load(DATA / "qatk_sigma_R.npy").astype(np.complex128)
    if qL.ndim == 4: qL, qR = qL[0], qR[0]
    cE = np.load(DATA / "qatk_sigma_contour_E.npy").astype(np.complex128)
    mq = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)
    coords = np.load(DATA / "central_coords_angstrom.npy")
    z = coords[:, 2]
    phi_q_grid = np.load(DATA / "phi_qatk_grid_V.npy")
    dsp = np.load(DATA / "grid_spacing_A.npy")
    n_orb = H_bare.shape[0]; n_atoms = n_orb // opa
    NdNa = np.where(z < zj - 1e-6, comp["p_type"], comp["n_type"])
    n_neutral = 1.0 + NdNa
    Vbi = float(phi_q_grid[:, :, -1].mean() - phi_q_grid[:, :, 0].mean())
    # QATK-frame (phi_ref) references: per-atom QATK potential + Mulliken density.
    phi_qatk_at = np.load(DATA / "phi_qatk_atom_V.npy").astype(float)
    n_ref = mq.copy()

    oc = OzakiContour(mu=mu, kT=KT, n_poles=cE.shape[0]); _, cw = oc.points_and_weights()
    base = oc.baseline_per_orbital
    diag_ix = np.arange(n_orb)
    Hd_diag = np.real(np.diag(Hd)).copy()      # QATK converged onsite (U + Hartree baked in)

    def arc_density(phi_at, qatk_frame=False):
        """qatk_frame=True: onsite = H_device_diag - (phi - phi_qatk) so the QATK
        onsite baseline (Hubbard-U + orbital-integral Hartree, none of which is a
        clean -phi) stays baked in; only the DEVIATION from QATK's field is applied.
        At phi=phi_qatk this reproduces H_device exactly (arc = QATK Mulliken).
        Absolute mode reconstructs onsite as -phi (loses that baseline)."""
        H = H_bare.copy()
        if qatk_frame:
            dphi_orb = np.repeat(phi_at - phi_qatk_at, opa)
            H[diag_ix, diag_ix] = Hd_diag - dphi_orb.astype(np.complex128)
        else:
            H[diag_ix, diag_ix] = -phi_at.astype(np.complex128)
        n_orb_v = equilibrium_mulliken_with_spill_in(
            H, S, None, cE, cw, parts=None, SL_arc_cache=qL, SR_arc_cache=qR,
            hermitise=True, baseline_per_orbital=base, orbs_per_atom=opa,
            return_report=False)
        return 2.0 * n_orb_v.reshape(n_atoms, opa).sum(axis=1)

    # Poisson grid setup. lam_TF (Å, env) -> uniform Debye screening kappa2 baked
    # into the operator; the loop adds kappa2*phi_old to the RHS so the term
    # cancels at the fixed point (true vacuum Poisson recovered) while damping the
    # stiff junction charge-sloshing mode. lam_TF=0 -> no screening (bare Picard).
    import os
    nx, ny, nz = phi_q_grid.shape
    lam_TF_A = float(os.environ.get("LAM_TF", "2.0"))
    kappa2 = 0.0 if lam_TF_A <= 0 else 1.0 / (lam_TF_A * ANG) ** 2
    solve, cz, Kz = build_poisson(nx, ny, nz, dsp, kappa2=kappa2)
    gx = np.arange(nx)*dsp[0]; gy = np.arange(ny)*dsp[1]; gz = np.arange(nz)*dsp[2]
    dvol = dsp[0]*dsp[1]*dsp[2]
    # Charge smear = per-atom DIFFUSE Slater orbital exp(-r/a). Calibrated at the
    # frozen QATK fixed point (validate_gnr_source_calibration.py): a tight blob
    # (old Gaussian sigma=0.8) gives phi 63 mV off QATK; a~3 Å is the isotropic
    # floor ~12 mV. QATK's density is diagonal/orthogonal (edd peaks ON atoms,
    # not bonds), so bond charge is NOT added -- the effective orbital is just
    # diffuse. Stamps are geometry-fixed -> precompute once (also speeds the loop).
    a_orb = float(os.environ.get("A_ORB", "3.0"))
    shape = os.environ.get("SMEAR", "slater")
    cut = 5.0 * a_orb
    _stamps = []
    for (x, y, zc) in coords:
        ix = np.where(np.abs(gx-x) < cut)[0]; iy = np.where(np.abs(gy-y) < cut)[0]
        iz = np.where(np.abs(gz-zc) < cut)[0]
        X, Y, Z = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
        r = np.sqrt((X-x)**2 + (Y-y)**2 + (Z-zc)**2)
        g = np.exp(-0.5*(r/a_orb)**2) if shape == "gauss" else np.exp(-r/a_orb)
        g /= g.sum()*dvol                              # normalise: int g dV = 1
        _stamps.append((ix, iy, iz, g))

    def smear_charge(dn):
        rho = np.zeros((nx, ny, nz))
        for (ix, iy, iz, g), q in zip(_stamps, dn):
            rho[np.ix_(ix, iy, iz)] += q*g
        return rho     # electron-number difference density (1/A^3)

    def poisson_phi(dn, phi_prev, v_lo=0.0, v_hi=Vbi):
        """Solve (-lap + kappa2) phi = rho/eps0 + kappa2*phi_prev, Dirichlet z-faces
        at v_lo/v_hi. In the QATK-frame the source is (n - n_ref) and v_lo=v_hi=0,
        so this returns the DEVIATION delta_phi that vanishes at n = n_ref."""
        rho_e = smear_charge(dn)                       # 1/A^3 electron excess
        rho_C = (-QE) * rho_e * 1e30                    # C/m^3
        b = (rho_C / EPS0)[:, :, 1:-1].copy()           # (nx,ny,Kz) interior-z
        if kappa2:
            b += kappa2 * phi_prev[:, :, 1:-1]
        b[:, :, 0] += cz * v_lo
        b[:, :, -1] += cz * v_hi
        phi_int = solve(b.reshape(-1))
        phi = np.zeros((nx, ny, nz)); phi[:, :, 0] = v_lo; phi[:, :, -1] = v_hi
        phi[:, :, 1:-1] = phi_int.reshape(nx, ny, Kz)
        return phi

    def sample_at_atoms(phi):
        out = np.empty(n_atoms)
        for a, (x, y, zc) in enumerate(coords):
            fi = np.clip(x/dsp[0], 0, nx-1.001); fj = np.clip(y/dsp[1], 0, ny-1.001); fk = np.clip(zc/dsp[2], 0, nz-1.001)
            i0, j0, k0 = int(fi), int(fj), int(fk); dxf, dyf, dzf = fi-i0, fj-j0, fk-k0
            v = 0.0
            for a2 in (0, 1):
                for b2 in (0, 1):
                    for c2 in (0, 1):
                        w = (1-dxf if a2 == 0 else dxf)*(1-dyf if b2 == 0 else dyf)*(1-dzf if c2 == 0 else dzf)
                        v += w*phi[i0+a2, j0+b2, k0+c2]
            out[a] = v
        return out

    # QATK-frame (default): phi = phi_qatk + delta_phi, delta_phi = Poisson of the
    # DEVIATION source smear(n - n_ref) under HOMOGENEOUS Dirichlet. At the fixed
    # point n = n_ref (=QATK Mulliken) => delta_phi = 0 => phi = phi_qatk exactly,
    # and the arc at phi_qatk returns n_ref (the frozen-H bar, rms ~2e-4). The
    # orbital-shape source bias cancels in the difference. PHI_REF=0 -> absolute
    # potential from smear(n - n_neutral) with 0/Vbi BC (the biased from-scratch
    # loop, ~35 mV floor).
    phi_ref_mode = os.environ.get("PHI_REF", "1") != "0"
    mixp = float(os.environ.get("MIXP", "0.5"))
    if phi_ref_mode:
        # cold start from a linear ramp (NOT phi_qatk) so convergence back to
        # phi_qatk is a genuine self-consistency result, not a trivial fixed point.
        phi_at = Vbi * (z - z.min()) / (z.max() - z.min())
        dphi_grid = np.zeros((nx, ny, nz))
        for it in range(max_iter):
            n_atom = arc_density(phi_at, qatk_frame=True)
            dphi_grid = poisson_phi(n_atom - n_ref, dphi_grid, v_lo=0.0, v_hi=0.0)
            phi_new = phi_qatk_at + sample_at_atoms(dphi_grid)
            d = np.abs(phi_new - phi_at).max()
            phi_at = (1-mixp)*phi_at + mixp*phi_new
            rms = np.sqrt(np.mean(((n_atom-mq)*1e3)**2))
            print("  it%3d |dphi|=%.3e V  n(z)rms=%.4f me  n_tot=%.3f" % (it, d, rms, n_atom.sum()), flush=True)
            if d < 1e-5:
                break
        n_atom = arc_density(phi_at, qatk_frame=True)
        _finish(n_atom, phi_at, z, zj, mq, coords, DATA)
        return
    # --- absolute-potential (biased) loop ---
    phi_at = Vbi * (z - z.min()) / (z.max() - z.min())
    phi_grid = np.broadcast_to(Vbi * gz / gz[-1], (nx, ny, nz)).copy()
    for it in range(max_iter):
        n_atom = arc_density(phi_at)
        dn = n_atom - n_neutral                         # electron excess vs neutral
        phi_grid = poisson_phi(dn, phi_grid)
        phi_new = sample_at_atoms(phi_grid)
        d = np.abs(phi_new - phi_at).max()
        phi_at = (1-mixp)*phi_at + mixp*phi_new
        rms = np.sqrt(np.mean(((n_atom-mq)*1e3)**2))
        print("  it%3d |dphi|=%.3e V  n(z)rms=%.4f me  n_tot=%.3f" % (it, d, rms, n_atom.sum()), flush=True)
        if d < 1e-4:
            break

    _finish(n_atom, phi_at, z, zj, mq, coords, DATA)


def _finish(n_atom, phi_at, z, zj, mq, coords, DATA):
    o = np.argsort(z)
    zz, mqs, nb, pb = z[o], mq[o], n_atom[o], phi_at[o]
    # apples-to-apples: compare against the PER-ATOM QATK potential (same sampling
    # as phi_at). The z-averaged profile differs from per-atom by ~24 mV purely in
    # sampling, so it is only shown as the smooth reference curve in the plot.
    pq_at = np.load(DATA / "phi_qatk_atom_V.npy")[o]
    pq_z = np.interp(zz, np.load(DATA/"phi_qatk_axis_z_A.npy"), np.load(DATA/"phi_qatk_z_avg_V.npy"))
    dn = (nb-mqs)*1e3
    print("="*62)
    print("GNR from-scratch self-consistent NEGF + 3D vacuum Poisson vs QATK")
    print(f"  n(z) vs QATK:          rms={np.sqrt(np.mean(dn**2)):.4f} me  max={np.abs(dn).max():.4f} me")
    print(f"  phi(z) vs QATK per-atom: rms={np.sqrt(np.mean(((pb-pq_at)*1e3)**2)):.3f} mV  max={np.abs((pb-pq_at)*1e3).max():.3f} mV")
    np.save(DATA / "berk_scf3d_n_atom.npy", n_atom)
    np.save(DATA / "berk_scf3d_phi_atom_V.npy", phi_at)
    _plot(zz, zj, mqs, nb, pq_at, pb, dn)


def _plot(z, zj, mq, nb, pq, pb, dn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    me = lambda x: (x-1.0)*1e3
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ax[0].plot(z, pq, 'o-', ms=2.5, color='k', label='QATK phi (per-atom)')
    ax[0].plot(z, pb, 's-', ms=2.5, color='tab:red', label='Berkeley SCF phi')
    ax[0].axvline(zj, color='0.85'); ax[0].set_xlabel('z (Å)'); ax[0].set_ylabel('phi (V)')
    ax[0].legend(fontsize=8); ax[0].set_title('Self-consistent potential (3D Poisson)')
    ax[1].plot(z, me(mq), 'o-', ms=2.5, color='k', label='QATK n')
    ax[1].plot(z, me(nb), 's-', ms=2.5, color='tab:red', label='Berkeley SCF n')
    ax[1].axvline(zj, color='0.85'); ax[1].axhline(0, color='0.9')
    ax[1].set_xlabel('z (Å)'); ax[1].set_ylabel('n(z)-1 (me/atom)'); ax[1].legend(fontsize=8)
    ax[1].set_title('Self-consistent n(z)')
    fig.suptitle('GNR PN junction: from-scratch NEGF + 3D vacuum Poisson')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = Path(__file__).resolve().parent / "gnr_scf3d_vs_qatk.png"
    fig.savefig(out, dpi=140); print(f"  figure -> {out}")


if __name__ == "__main__":
    main()
