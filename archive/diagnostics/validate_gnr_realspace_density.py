"""Validate a REAL-SPACE electron difference density built from the arc density
matrix against QATK's ElectronDifferenceDensity grid (edd_qatk_grid_invA3.npy).

The SCF loop's residual (~1.3 me, ~58 mV) comes from sourcing Poisson with the
per-atom Mulliken charge smeared as a Gaussian -- that misses QATK's real-space
structure (orbital shape + off-diagonal BOND charge). Here we test the fix at
the FROZEN QATK H (where the arc DM matches QATK Mulliken to ~2e-4 me):

  edd(r) = sum_ij D_ij phi_i(r) phi_j(r) - sum_i n0_i phi_i(r)^2
         = sum_i (D_ii - 1) phi_i^2   +   sum_{i!=j} D_ij phi_i phi_j
           \_____ diagonal (what we smear now) ____/   \___ bond charge ___/

phi = spherical s-type Slater orbital N*exp(-r/a) (QATK models the pz as
angular_momenta=[0]); a is fitted to QATK's edd. D = 2 * (-Im Gint / pi) is the
spin-summed equilibrium density matrix (G complex-symmetric for real H, S=I, so
-Im Gint is real symmetric: diag = Mulliken, off-diag = bond order).

    python tests/diagnostics/validate_gnr_realspace_density.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

_SRC = Path(__file__).resolve().parents[2]
for p in (_SRC, _SRC / "negf", _SRC / "poisson"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from negf_si import (integrate_retarded_green_on_contour,          # noqa: E402
                     assemble_block_tridiagonal)

DATA = _SRC / "data" / "TB_gnr_pn_0.004"


def arc_density_matrix(H, S, cE, cw, qL, qR):
    """Spin-summed equilibrium DM D = 2 * (-Im Gint / pi) (real symmetric)."""
    gd, gu, gl, bs = integrate_retarded_green_on_contour(
        H, S, None, cE, cw, SL_arc_cache=qL, SR_arc_cache=qR)
    Gint = assemble_block_tridiagonal(gd, gu, gl, n_orb=H.shape[0], block_size=bs)
    P = -np.imag(Gint) / np.pi                 # per-spin DM
    P = 0.5 * (P + P.T)                         # symmetrise (numerical)
    return 2.0 * P


def build_edd(coords, D, grid_shape, dsp, a_len, bond=True, rcut_a=6.0):
    """edd(r) on the grid from DM D and Slater s-orbital exp(-r/a_len) (Å).
    bond=False keeps only the diagonal (D_ii-1)|phi_i|^2 term."""
    nx, ny, nz = grid_shape
    gx = np.arange(nx) * dsp[0]; gy = np.arange(ny) * dsp[1]; gz = np.arange(nz) * dsp[2]
    Nnorm = np.sqrt(1.0 / (np.pi * a_len**3))   # normalised: int |phi|^2 d3r = 1
    rcut = rcut_a * a_len
    n_at = len(coords)

    def phi_local(R):
        """Return (ix,iy,iz slices, phi values on that local box) for atom at R."""
        ix = np.where(np.abs(gx - R[0]) < rcut)[0]
        iy = np.where(np.abs(gy - R[1]) < rcut)[0]
        iz = np.where(np.abs(gz - R[2]) < rcut)[0]
        X, Y, Z = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
        r = np.sqrt((X - R[0])**2 + (Y - R[1])**2 + (Z - R[2])**2)
        return ix, iy, iz, Nnorm * np.exp(-r / a_len)

    # cache per-atom local stamps
    stamps = [phi_local(coords[i]) for i in range(n_at)]
    edd = np.zeros(grid_shape)
    # diagonal: (D_ii - 1) * phi_i^2   (neutral pi occupation n0 = 1)
    for i in range(n_at):
        ix, iy, iz, pi = stamps[i]
        edd[np.ix_(ix, iy, iz)] += (D[i, i] - 1.0) * pi * pi
    if not bond:
        return edd
    # bond: sum_{i<j} 2 D_ij phi_i phi_j  over pairs whose boxes overlap
    R = coords
    for i in range(n_at):
        ixi, iyi, izi, pii = stamps[i]
        # candidate neighbours: within 2*rcut (boxes can overlap up to that)
        d = np.linalg.norm(R - R[i], axis=1)
        for j in np.where((d > 1e-6) & (d < 2 * rcut) & (np.arange(n_at) > i))[0]:
            dij = D[i, j]
            if abs(dij) < 1e-6:
                continue
            ixj, iyj, izj, pjj = stamps[j]
            ix = np.intersect1d(ixi, ixj, assume_unique=True)
            iy = np.intersect1d(iyi, iyj, assume_unique=True)
            iz = np.intersect1d(izi, izj, assume_unique=True)
            if ix.size == 0 or iy.size == 0 or iz.size == 0:
                continue
            si = (np.searchsorted(ixi, ix), np.searchsorted(iyi, iy), np.searchsorted(izi, iz))
            sj = (np.searchsorted(ixj, ix), np.searchsorted(iyj, iy), np.searchsorted(izj, iz))
            contrib = 2.0 * dij * pii[np.ix_(*si)] * pjj[np.ix_(*sj)]
            edd[np.ix_(ix, iy, iz)] += contrib
    return edd


def main():
    meta = json.loads((DATA / "metadata.json").read_text())
    H = np.load(DATA / "H_device.npy").astype(np.complex128)
    S = np.load(DATA / "S_bare_kstack.npy").astype(np.complex128)[0]
    qL = np.load(DATA / "qatk_sigma_L.npy").astype(np.complex128)
    qR = np.load(DATA / "qatk_sigma_R.npy").astype(np.complex128)
    if qL.ndim == 4: qL, qR = qL[0], qR[0]
    cE = np.load(DATA / "qatk_sigma_contour_E.npy").astype(np.complex128)
    cw_src = np.load(DATA / "qatk_sigma_contour_E.npy")  # placeholder
    from energy_integration import OzakiContour
    from negf_functions import KT
    oc = OzakiContour(mu=float(meta["fermi_level_eV"]), kT=KT, n_poles=cE.shape[0])
    _, cw = oc.points_and_weights()
    base = oc.baseline_per_orbital

    coords = np.load(DATA / "central_coords_angstrom.npy")
    edd_q = np.load(DATA / "edd_qatk_grid_invA3.npy")
    dsp = np.load(DATA / "grid_spacing_A.npy")
    mq = np.load(DATA / "mulliken_qatk_per_atom.npy")

    D = arc_density_matrix(H, S, cE, cw, qL, qR)
    D_diag = np.real(np.diag(D)) + 2.0 * base   # add spin-summed baseline
    # sanity: DM diagonal vs QATK Mulliken
    dmax = np.abs(D_diag - mq).max() * 1e3
    print(f"DM diag vs QATK Mulliken: max |Δ| = {dmax:.4f} me  (should be ~0)")

    def score(edd_m):
        # QATK edd sign convention: more electrons -> NEGATIVE edd, so allow a
        # global sign; report the best-aligned rel-L2 and the (signed) correlation.
        corr = np.corrcoef(edd_m.ravel(), edd_q.ravel())[0, 1]
        s = np.sign(corr) if corr != 0 else 1.0
        rel = np.linalg.norm(s * edd_m - edd_q) / np.linalg.norm(edd_q)
        return rel, corr, s

    print("\nDiagonal-only real-space edd = sum_i (D_ii-1) phi_i^2, Slater exp(-r/a):")
    print(f"{'a(Å)':>6} {'rel-L2':>9} {'corr':>8} {'sign':>5}")
    best = None
    for a in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        Duse = np.diag(D_diag)               # DIAGONAL ONLY (no bond charge)
        ed_d = build_edd(coords, Duse, edd_q.shape, dsp, a, bond=False)
        rd, cd, s = score(ed_d)
        print(f"{a:6.2f} {rd:9.4f} {cd:8.4f} {s:5.0f}")
        if best is None or rd < best[1]:
            best = (a, rd, cd, s, ed_d)
    a_b, rb, cb, sb, ed_best = best
    print(f"\nBest diagonal: a={a_b} Å  rel-L2={rb:.4f}  corr={cb:.4f}  sign={sb:.0f}")
    _plot(edd_q, sb * ed_best, dsp, a_b, rb, cb)


def _plot(edd_q, edd_m, dsp, a, rel, corr):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    # z-profile: integrate over x,y
    dv = np.prod(dsp)
    zq = edd_q.sum(axis=(0, 1)) * dsp[0] * dsp[1]
    zm = edd_m.sum(axis=(0, 1)) * dsp[0] * dsp[1]
    gz = np.arange(edd_q.shape[2]) * dsp[2]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    ax[0].plot(gz, zq, 'k-', lw=1.2, label='QATK edd')
    ax[0].plot(gz, zm, 'r--', lw=1.0, label='model (DM+bond)')
    ax[0].set_xlabel('z (Å)'); ax[0].set_ylabel('∫edd dx dy (e/Å)')
    ax[0].legend(fontsize=8); ax[0].set_title('z-integrated edd')
    # mid-plane slice comparison (x at atom plane)
    ixp = np.argmin(np.abs(np.arange(edd_q.shape[0])*dsp[0] - 7.5))
    im = ax[1].imshow((edd_m - edd_q)[ixp].T, aspect='auto', origin='lower', cmap='RdBu')
    ax[1].set_title(f'(model−QATK) at atom plane\na={a}Å rel-L2={rel:.3f} corr={corr:.3f}')
    plt.colorbar(im, ax=ax[1])
    fig.tight_layout()
    out = Path(__file__).resolve().parent / "gnr_realspace_density_vs_qatk.png"
    fig.savefig(out, dpi=140); print(f"figure -> {out}")


if __name__ == "__main__":
    main()
