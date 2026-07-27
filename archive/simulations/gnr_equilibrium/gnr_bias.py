"""Finite-bias self-consistent NEGF-Poisson for the GNR PN junction, and the I(V)
curve, using Berkeley's OWN Sancho-Rubio self-energies (only QATK input = bare TB H).

Physics (coherent / mean-field, common energy frame = equilibrium Ef):
  - Applied bias V: mu_L = Ef + V/2, mu_R = Ef - V/2.
  - Onsite in the V=0 reference frame: H_ii = H_device_ii - (phi_i - phi_qatk_i).
    The lead self-energies are rebuilt each iteration from the CURRENT device
    boundary blocks, so the electrodes follow the self-consistent contact
    potential automatically (no manual band-shift bookkeeping).
  - Non-equilibrium density = equilibrium part at the LOWER mu (Ozaki contour)
    + the bias-window integral of the higher lead's injection:
        n = n_eq(mu_lo) + (1/2pi) \int_{mu_lo}^{mu_hi} diag(G^r Gamma_in G^a)
                                                   (f_in - f_out) dE     (x2 spin)
  - Poisson: phi = phi_qatk + delta_phi, delta_phi = Poisson[smear(n - n_ref)]
    with Dirichlet contact tilt (+V/2 left, -V/2 right) -- the applied bias drops
    self-consistently across the depletion region.
  - Current (Landauer): I(V) = G0 \int T(E)[f_L - f_R] dE, G0 = 2e^2/h.

NOTE: coherent, mean-field, single-k (Gamma). Quantitative finite-bias current is
the known-hard endpoint (see the transport-ladder notes); this gives the
self-consistent bias electrostatics + a rectifying coherent I(V).

    PYTHONPATH=src ~/.conda/envs/negf_env/bin/python \\
        simulations/gnr_equilibrium/gnr_bias.py [--vmax 0.4 --nv 9 --poisson dolfinx]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

# path bootstrap so this runs standalone (python simulations/gnr_equilibrium/gnr_bias.py)
_HERE = Path(__file__).resolve().parent
_SRC0 = _HERE.parents[1]
for _p in (_SRC0, _SRC0/"negf", _SRC0/"negf"/"self_energy", _SRC0/"poisson", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from energy_integration import OzakiContour
from negf_functions import KT
from spill_in_density import equilibrium_mulliken_with_spill_in

from gnr_transmission import (transmission_curve, landauer_current, lead_blocks,
                              sigma_real_axis, _fermi, G0_SIEMENS)
from sancho_rubio_sigma import sancho_rubio_sigma_stacks

_SRC = Path(__file__).resolve().parents[2]
DATA = _SRC / "data" / "TB_gnr_pn_0.004"
PLOTS = Path(__file__).resolve().parent / "plots"
EPS0 = 8.8541878128e-12; QE = 1.602176634e-19; ANG = 1e-10


def _bias_contour_sigma(H_cur, cE_mu, block):
    """SR contour Sigma stacks for the equilibrium part, from CURRENT H boundary."""
    return sancho_rubio_sigma_stacks(H_cur, cE_mu, block)


def neq_window_density(H_cur, S, H00_L, H00_R, H01, block, mu_lo, mu_hi, kT,
                       in_lead, n_pts=48, eta=1e-3):
    """Non-equilibrium correction to n_eq(mu_lo): the EXTRA filling injected by the
    HIGHER-mu lead over the bias window, per orbital.

        dn = (1/2pi) \int [G^r Gamma_in G^a]_ii (f_hi - f_lo) dE

    Only the higher lead contributes (the lower lead is already at mu_lo in n_eq,
    so its (f - f_lo) weight vanishes). in_lead in {'L','R'}."""
    n_orb = H_cur.shape[0]
    L = slice(0, block); R = slice(n_orb-block, n_orb)
    E = np.linspace(mu_lo - 6*kT, mu_hi + 6*kT, n_pts)
    acc = np.zeros(n_orb)
    for Ei in E:
        SL, SR = sigma_real_axis(Ei, H00_L, H00_R, H01, eta)
        A = (Ei + 1j*eta) * S - H_cur
        A[L, L] -= SL; A[R, R] -= SR
        Ginv = np.linalg.inv(A)
        if in_lead == "L":
            Gam = 1j*(SL - SL.conj().T); Aspec = Ginv[:, L] @ Gam @ Ginv[:, L].conj().T
        else:
            Gam = 1j*(SR - SR.conj().T); Aspec = Ginv[:, R] @ Gam @ Ginv[:, R].conj().T
        w = _fermi(Ei, mu_hi, kT) - _fermi(Ei, mu_lo, kT)     # >0 in the window
        acc += np.real(np.diag(Aspec)) * w
    dE = E[1] - E[0]
    return acc * dE / (2*np.pi)


def solve_bias(V, *, poisson_backend="dolfinx", max_iter=60, lam_TF_A=2.0,
               mixp=0.4, a_orb=3.0, smear_shape="slater", tol=2e-4,
               eta=1e-3, n_window=48, verbose=True):
    """Self-consistent NEGF-Poisson at applied bias V; returns dict with n, phi,
    and the converged device Hamiltonian for the transmission/current step."""
    meta = json.loads((DATA / "metadata.json").read_text())
    opa = int(meta["orbs_per_atom"]); Ef = float(meta["fermi_level_eV"])
    zj = float(meta["junction_z_angstrom"]); block = int(meta["n_lead_orbitals"])

    Hd = np.load(DATA / "H_device.npy").astype(np.complex128)
    H_bare = np.load(DATA / "H_bare_kstack.npy").astype(np.complex128)[0]
    S = np.load(DATA / "S_bare_kstack.npy").astype(np.complex128)[0]
    mq = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)
    coords = np.load(DATA / "central_coords_angstrom.npy"); z = coords[:, 2]
    phi_q_grid = np.load(DATA / "phi_qatk_grid_V.npy")
    phi_qatk_at = np.load(DATA / "phi_qatk_atom_V.npy").astype(float)
    dsp = np.load(DATA / "grid_spacing_A.npy")
    n_orb = Hd.shape[0]; n_atoms = n_orb // opa
    diag_ix = np.arange(n_orb); Hd_diag = np.real(np.diag(Hd)).copy()
    n_ref = mq.copy()

    mu_L, mu_R = Ef + 0.5*V, Ef - 0.5*V
    mu_lo, mu_hi = min(mu_L, mu_R), max(mu_L, mu_R)

    # --- Poisson deviation solver (bias tilt enters as inhomogeneous Dirichlet) ---
    nx, ny, nz = phi_q_grid.shape
    kappa2 = 0.0 if lam_TF_A <= 0 else 1.0 / (lam_TF_A * ANG) ** 2
    z_lo, z_hi = z.min(), z.max()
    if poisson_backend == "dolfinx":
        from poisson_dolfinx import DolfinxDeviationPoisson
        extent_A = (np.asarray(phi_q_grid.shape) - 1) * dsp
        dfp = DolfinxDeviationPoisson(extent_A, (28, 42, 160), coords, a_orb,
                                      eps_r=1.0, kappa2=kappa2, smear=smear_shape)
        prev = np.zeros(dfp.node_xyz.shape[0])
        # linear bias ramp added on top of the (homogeneous) deviation solve
        def bias_ramp(zc):
            return 0.5*V - V*(zc - z_lo)/(z_hi - z_lo)      # +V/2 at left, -V/2 at right
        ramp_at = bias_ramp(z)

        def poisson_step(dn, prev):
            dphi_at, prev = dfp.solve(dn, prev)
            return dphi_at + ramp_at, prev
    else:
        from gnr_equilibrium import build_poisson
        solve, cz, Kz = build_poisson(nx, ny, nz, dsp, kappa2=kappa2)
        gx = np.arange(nx)*dsp[0]; gy = np.arange(ny)*dsp[1]; gz = np.arange(nz)*dsp[2]
        dvol = float(np.prod(dsp)); cut = 5.0*a_orb
        stamps = []
        for (x, y, zc) in coords:
            ix = np.where(np.abs(gx-x) < cut)[0]; iy = np.where(np.abs(gy-y) < cut)[0]
            iz = np.where(np.abs(gz-zc) < cut)[0]
            X, Y, Z = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
            r = np.sqrt((X-x)**2+(Y-y)**2+(Z-zc)**2)
            g = np.exp(-0.5*(r/a_orb)**2) if smear_shape == "gauss" else np.exp(-r/a_orb)
            g /= g.sum()*dvol; stamps.append((ix, iy, iz, g))
        ramp_at = 0.5*V - V*(z - z_lo)/(z_hi - z_lo)

        def poisson_step(dn, prev):
            rho = np.zeros((nx, ny, nz))
            for (ix, iy, iz, g), q in zip(stamps, dn):
                rho[np.ix_(ix, iy, iz)] += q*g
            b = ((-QE)*rho*1e30/EPS0)[:, :, 1:-1].copy()
            if kappa2:
                b += kappa2*prev[:, :, 1:-1]
            phi = np.zeros((nx, ny, nz)); phi[:, :, 1:-1] = solve(b.reshape(-1)).reshape(nx, ny, Kz)
            out = np.empty(n_atoms)
            for a, (x, y, zc) in enumerate(coords):
                fi=np.clip(x/dsp[0],0,nx-1.001); fj=np.clip(y/dsp[1],0,ny-1.001); fk=np.clip(zc/dsp[2],0,nz-1.001)
                i0,j0,k0=int(fi),int(fj),int(fk); dx,dy,dz=fi-i0,fj-j0,fk-k0; v=0.0
                for u in (0,1):
                    for w in (0,1):
                        for t in (0,1):
                            wt=(1-dx if u==0 else dx)*(1-dy if w==0 else dy)*(1-dz if t==0 else dz)
                            v+=wt*phi[i0+u,j0+w,k0+t]
                out[a]=v
            return out + ramp_at, phi

    oc = OzakiContour(mu=mu_lo, kT=KT, n_poles=64); _, cw = oc.points_and_weights()
    base = oc.baseline_per_orbital; cE = oc.points_and_weights()[0]

    def onsite_H(phi_at):
        dphi_orb = np.repeat(phi_at - phi_qatk_at, opa)
        H = H_bare.copy(); H[diag_ix, diag_ix] = Hd_diag - dphi_orb.astype(np.complex128)
        return H

    phi_at = phi_qatk_at.copy(); prev0 = prev if poisson_backend == "dolfinx" else np.zeros((nx, ny, nz))
    prev = prev0
    for it in range(max_iter):
        H_cur = onsite_H(phi_at)
        H00_L, H00_R, H01 = lead_blocks(H_cur, block)
        # equilibrium part at the lower mu (contour Sigma from current H boundary)
        SLc, SRc = _bias_contour_sigma(H_cur, cE, block)
        n_eq = equilibrium_mulliken_with_spill_in(
            H_cur, S, None, cE, cw, parts=None, SL_arc_cache=SLc, SR_arc_cache=SRc,
            hermitise=True, baseline_per_orbital=base, orbs_per_atom=opa,
            return_report=False)
        # non-equilibrium window (per-orbital), then to per-atom, x2 spin
        if abs(V) > 1e-9:
            in_lead = "L" if mu_L >= mu_R else "R"      # higher-mu lead injects
            n_neq = neq_window_density(H_cur, S, H00_L, H00_R, H01, block,
                                       mu_lo, mu_hi, KT, in_lead,
                                       n_pts=n_window, eta=eta)
        else:
            n_neq = np.zeros(n_orb)
        n_atom = 2.0*(n_eq + n_neq).reshape(n_atoms, opa).sum(axis=1)
        dphi_at, prev = poisson_step(n_atom - n_ref, prev)
        phi_new = phi_qatk_at + dphi_at
        d = float(np.abs(phi_new - phi_at).max())
        phi_at = (1-mixp)*phi_at + mixp*phi_new
        if verbose:
            print(f"    V={V:+.3f} it{it:3d} |dphi|={d:.2e}  n_tot={n_atom.sum():.3f}", flush=True)
        if d < tol:
            break
    return dict(V=V, phi=phi_at, n=n_atom, H=onsite_H(phi_at), S=S,
                H00_L=H00_L, H00_R=H00_R, H01=H01, block=block, Ef=Ef,
                mu_L=mu_L, mu_R=mu_R)


def iv_curve(vmax=0.4, nv=9, poisson_backend="dolfinx", eta=1e-3):
    meta = json.loads((DATA / "metadata.json").read_text()); Ef = float(meta["fermi_level_eV"])
    Vs = np.linspace(-vmax, vmax, nv)
    I = np.zeros(nv); results = []
    for j, V in enumerate(Vs):
        r = solve_bias(V, poisson_backend=poisson_backend, eta=eta, verbose=True)
        # Landauer current from the converged bias Hamiltonian
        win = max(abs(V), 0.02)
        Egrid = np.linspace(Ef - win/2 - 6*KT, Ef + win/2 + 6*KT, 120)
        T = transmission_curve(Egrid, r["H"], r["S"], r["H00_L"], r["H00_R"],
                               r["H01"], r["block"], eta=eta)
        I[j] = landauer_current(Egrid, T, r["mu_L"], r["mu_R"], KT)
        results.append((V, I[j]))
        print(f"  ==> V={V:+.3f} V   I={I[j]:+.3e} A", flush=True)
    _plot_iv(Vs, I, poisson_backend)
    PLOTS.mkdir(parents=True, exist_ok=True)
    np.savez(PLOTS / "gnr_iv.npz", V=Vs, I=I)
    return Vs, I


def _plot_iv(Vs, I, backend):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    ax[0].plot(Vs, I*1e6, 'o-', color='tab:blue'); ax[0].axhline(0, color='0.8'); ax[0].axvline(0, color='0.8')
    ax[0].set_xlabel('V (V)'); ax[0].set_ylabel('I (uA)'); ax[0].set_title('GNR PN junction I(V)')
    sign = np.sign(I); ax[1].semilogy(Vs, np.abs(I)+1e-18, 'o-', color='tab:red')
    ax[1].set_xlabel('V (V)'); ax[1].set_ylabel('|I| (A)'); ax[1].set_title('|I(V)| (log)')
    fig.suptitle(f'GNR coherent I(V), own Sancho-Rubio Sigma (poisson={backend})')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    PLOTS.mkdir(parents=True, exist_ok=True)
    out = PLOTS / "gnr_iv.png"; fig.savefig(out, dpi=140); print(f"figure -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vmax", type=float, default=0.4)
    ap.add_argument("--nv", type=int, default=9)
    ap.add_argument("--poisson", choices=["dolfinx", "fast_diag"], default="dolfinx")
    ap.add_argument("--eta", type=float, default=1e-3)
    args = ap.parse_args()
    iv_curve(vmax=args.vmax, nv=args.nv, poisson_backend=args.poisson, eta=args.eta)


if __name__ == "__main__":
    main()
