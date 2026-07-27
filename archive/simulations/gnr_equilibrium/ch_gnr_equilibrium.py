"""Real C-H armchair GNR PN-junction: self-consistent NEGF + 3D vacuum Poisson.

Full QATK-frame SCF for the NON-ORTHOGONAL Hoffmann-Extended-Huckel C-H ribbon
(C=4 orb, H=1 orb, S != I), the closed-loop successor to the given-H forward pass
[[nonorthogonal-arc-closure-and-spill]] (ch_gnr_forward_pass.py).  Reproduces
QATK's converged n(z) and phi(z) from a cold linear ramp.

Method (same QATK-frame formulation the pi-GNR uses, gnr_equilibrium.py):
  - Equilibrium density from the Ozaki arc with the TWO non-orthogonal
    corrections: C_inf closure (tau=zS01-H01 makes Sigma~z, so G->C_inf/z with
    C_inf != S^-1) and device<->lead spill-in Mulliken (G_dl = -G_dd A_dl g).
  - QATK-frame onsite: H_ii = H_device_ii - (phi_i - phi_qatk_i), expanded to
    orbitals with the NON-UNIFORM orbs_per_atom (C=4, H=1).  At phi=phi_qatk this
    is exactly H_device (arc == QATK Mulliken to the surface-GF floor ~0.04 me).
  - Potential: phi = phi_qatk + delta_phi, delta_phi = Poisson[smear(n - n_ref)],
    homogeneous Dirichlet z-faces.  Fixed point n=n_ref => delta_phi=0 =>
    phi=phi_qatk, solver-independent.  Poisson: dolfinx FEM (--poisson dolfinx).

Speed: the lead surface Green's functions g_L/g_R (and the closure lead terms)
are FROZEN at QATK's H_device boundary blocks and precomputed once -- consistent
with the frozen QATK contour Sigma, exact at the fixed point.  Only the device
solve G and the closure G_b are recomputed each iteration with the perturbed H.

Run (needs negf_env for dolfinx):
    PYTHONPATH=src:src/negf:src/poisson \\
      ~/.conda/envs/negf_env/bin/python simulations/gnr_equilibrium/ch_gnr_equilibrium.py \\
      [--sigma qatk|sancho_rubio] [--iters N] [--poisson dolfinx]
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np

from energy_integration import OzakiContour
from negf_functions import KT
from recursion_self_energy import RecursionSelfEnergyLead

_SRC = Path(__file__).resolve().parents[2]
DATA = _SRC / "data" / "TB_ch_gnr_pn_0.004"
PLOTS = Path(__file__).resolve().parent / "plots"
ANG = 1e-10
Z_BIG_IM = 1.0e6   # eV; closure evaluation point mu + i*Z_BIG_IM (converged >=1e5)


def _blk(M, i, j, b):
    return M[i * b:(i + 1) * b, j * b:(j + 1) * b]


class FrozenLeadArc:
    """Non-orthogonal equilibrium-arc density evaluator with FROZEN leads.

    Precomputes, from the reference H0/S (QATK's H_device), the per-pole lead
    surface GFs and closure lead terms once.  ``density(dphi_orb)`` then perturbs
    only the device diagonal (H0_ii - dphi_orb_i) and returns the spin-summed
    per-orbital Mulliken with the C_inf closure + device<->lead spill-in.
    """

    def __init__(self, H0, S, b, cE, cw, *, qatk_sigma=None, mu=0.0):
        self.H0 = H0.astype(np.complex128)
        self.S = S.astype(np.complex128)
        self.b = b
        self.N = H0.shape[0]
        self.nb = self.N // b
        self.cE = cE
        self.cw = cw
        self.diag_ix = np.arange(self.N)
        self.H0_diag = np.real(np.diag(H0)).copy()

        leadL = RecursionSelfEnergyLead(
            H00=_blk(H0, 0, 0, b), H01=_blk(H0, 1, 0, b), H10=_blk(H0, 0, 1, b),
            S00=_blk(S, 0, 0, b), S01=_blk(S, 1, 0, b), S10=_blk(S, 0, 1, b),
            eta=0.0, max_iter=400, tol=1e-13)
        leadR = RecursionSelfEnergyLead(
            H00=_blk(H0, self.nb - 1, self.nb - 1, b),
            H01=_blk(H0, self.nb - 2, self.nb - 1, b),
            H10=_blk(H0, self.nb - 1, self.nb - 2, b),
            S00=_blk(S, self.nb - 1, self.nb - 1, b),
            S01=_blk(S, self.nb - 2, self.nb - 1, b),
            S10=_blk(S, self.nb - 1, self.nb - 2, b),
            eta=0.0, max_iter=400, tol=1e-13)

        # frozen coupling blocks (off-diagonal -> unaffected by diagonal perturb)
        self.S01L = _blk(S, 1, 0, b); self.H01L = _blk(H0, 1, 0, b)
        self.S01R = _blk(S, self.nb - 2, self.nb - 1, b)
        self.H01R = _blk(H0, self.nb - 2, self.nb - 1, b)
        self.SdlL = _blk(S, 0, 1, b)                         # device(0)<-lead spill overlap
        self.SdlR = _blk(S, self.nb - 1, self.nb - 2, b)

        # embedding self-energies for the device solve
        if qatk_sigma is not None:
            self.SL, self.SR = qatk_sigma
        else:
            self.SL = np.stack([leadL.self_energy(z, side="right") for z in cE])
            self.SR = np.stack([leadR.self_energy(z, side="right") for z in cE])

        # per-pole FROZEN lead surface GFs (the only place g enters the spill)
        self.gL = np.stack([leadL.surface_greens_function(z) for z in cE])
        self.gR = np.stack([leadR.surface_greens_function(z) for z in cE])

        # closure lead terms at z_big (frozen)
        self.zb = mu + 1j * Z_BIG_IM
        self.sLb = leadL.self_energy(self.zb, side="right")
        self.sRb = leadR.self_energy(self.zb, side="right")
        self.gLb = leadL.surface_greens_function(self.zb)
        self.gRb = leadR.surface_greens_function(self.zb)

    def _tauL(self, z):
        return z * self.S01L - self.H01L

    def _tauR(self, z):
        return z * self.S01R - self.H01R

    def density(self, dphi_orb):
        b, N, nb = self.b, self.N, self.nb
        H = self.H0.copy()
        H[self.diag_ix, self.diag_ix] = self.H0_diag - dphi_orb.astype(np.complex128)
        S = self.S; eye = np.eye(N)
        M = np.zeros((N, N), complex)
        MblL = np.zeros((b, b), complex); MlbL = np.zeros((b, b), complex)
        MblR = np.zeros((b, b), complex); MlbR = np.zeros((b, b), complex)
        for ip, z in enumerate(self.cE):
            A = z * S - H
            A[:b, :b] -= self.SL[ip]; A[-b:, -b:] -= self.SR[ip]
            G = np.linalg.solve(A, eye)
            M += self.cw[ip] * G
            gL = self.gL[ip]; gR = self.gR[ip]
            tL = self._tauL(z); tR = self._tauR(z)
            tLb = self._tauL(np.conj(z)).conj().T
            tRb = self._tauR(np.conj(z)).conj().T
            MblL += self.cw[ip] * (-G[:b, :b] @ tL @ gL)
            MlbL += self.cw[ip] * (-gL @ tLb @ G[:b, :b])
            MblR += self.cw[ip] * (-G[-b:, -b:] @ tR @ gR)
            MlbR += self.cw[ip] * (-gR @ tRb @ G[-b:, -b:])
        arc = (M.conj().T - M) / (2j * np.pi)

        zb = self.zb
        A = zb * S - H
        A[:b, :b] -= self.sLb; A[-b:, -b:] -= self.sRb
        Gb = np.linalg.inv(A)
        Cinf = zb * Gb; Cinf = 0.5 * (Cinf + Cinf.conj().T)
        CblL = -zb * (Gb[:b, :b] @ self._tauL(zb) @ self.gLb)
        CblR = -zb * (Gb[-b:, -b:] @ self._tauR(zb) @ self.gRb)

        P = 2 * arc + Cinf
        PblL = ((MlbL.conj().T - MblL) / (1j * np.pi)) + CblL
        PblR = ((MlbR.conj().T - MblR) / (1j * np.pi)) + CblR
        n_orb = np.real(np.diag(P @ S)).copy()
        n_orb[:b] += np.real(np.diag(PblL @ self.SdlL))
        n_orb[-b:] += np.real(np.diag(PblR @ self.SdlR))
        return n_orb


def _load_qatk_sigma():
    SL = np.load(DATA / "qatk_sigma_L.npy").astype(np.complex128)
    SR = np.load(DATA / "qatk_sigma_R.npy").astype(np.complex128)
    if SL.ndim == 4:
        SL, SR = SL[0], SR[0]
    return SL, SR


def run(sigma_source="qatk", max_iter=120, lam_TF_A=2.0, mixp=0.5, a_orb=3.0,
        smear_shape="slater", tol=1e-5, resolution=(28, 42, 160),
        box_A=(15.0, 22.4, None), pad_z_A=2.13, verbose=True):
    meta = json.loads((DATA / "metadata.json").read_text())
    Ef = float(meta["fermi_level_eV"]); block = int(meta["n_lead_orbitals"])
    zj = float(meta["junction_z_angstrom"])

    H0 = np.load(DATA / "H_device.npy").astype(np.complex128)
    S = np.load(DATA / "S_device.npy").astype(np.complex128)
    mq = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)
    opa = np.load(DATA / "orbs_per_atom.npy").astype(int)
    Zat = np.load(DATA / "atomic_numbers.npy")
    coords = np.load(DATA / "central_coords_angstrom.npy"); z = coords[:, 2]
    phi_qatk_at = np.load(DATA / "phi_qatk_atom_V.npy").astype(float)
    phi_z_avg = np.load(DATA / "phi_qatk_z_avg_V.npy").astype(float)

    n_atoms = len(opa)
    off = np.concatenate([[0], np.cumsum(opa)])
    Vbi = float(phi_z_avg[-1] - phi_z_avg[0])
    n_ref = mq.copy()
    if verbose:
        print(f"device: N_orb={H0.shape[0]} block={block} atoms={n_atoms} "
              f"(C={(Zat==6).sum()} H={(Zat==1).sum()})  Ef={Ef:.4f}  Vbi={Vbi:.4f} V")
        print(f"non-orthogonal: max|S-I|={np.abs(S-np.eye(H0.shape[0])).max():.3e}")

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64); cE, cw = oc.points_and_weights()
    qs = _load_qatk_sigma() if sigma_source == "qatk" else None
    if verbose:
        print(f"[sigma={sigma_source}] precomputing frozen leads ...", flush=True)
    arc = FrozenLeadArc(H0, S, block, cE, cw, qatk_sigma=qs, mu=Ef)

    def arc_density(phi_at):
        dphi_orb = np.repeat(phi_at - phi_qatk_at, opa)
        n_orb = arc.density(dphi_orb)
        return np.array([n_orb[off[a]:off[a+1]].sum() for a in range(n_atoms)])

    # ---- dolfinx deviation Poisson on a vacuum box ------------------------
    Lx, Ly, Lz = box_A
    if Lz is None:
        Lz = float(z.max() - z.min()) + 2 * pad_z_A
    yc = 0.5 * (coords[:, 1].min() + coords[:, 1].max())
    cpois = coords.copy()
    cpois[:, 0] = 0.5 * Lx
    cpois[:, 1] = coords[:, 1] - yc + 0.5 * Ly
    cpois[:, 2] = coords[:, 2] - z.min() + pad_z_A
    extent_A = (Lx, Ly, Lz)
    kappa2 = 0.0 if lam_TF_A <= 0 else 1.0 / (lam_TF_A * ANG) ** 2

    from poisson_dolfinx import DolfinxDeviationPoisson
    dfp = DolfinxDeviationPoisson(extent_A, resolution, cpois, a_orb,
                                  eps_r=1.0, kappa2=kappa2, smear=smear_shape)
    prev = np.zeros(dfp.node_xyz.shape[0])
    if verbose:
        print(f"poisson: dolfinx box={extent_A} res={resolution} "
              f"lam_TF={lam_TF_A} a_orb={a_orb}", flush=True)

    # cold start: linear ramp (NOT phi_qatk) -> convergence to QATK is genuine
    phi_at = Vbi * (z - z.min()) / (z.max() - z.min())
    for it in range(max_iter):
        n_atom = arc_density(phi_at)
        dphi_at, prev = dfp.solve(n_atom - n_ref, prev)
        phi_new = phi_qatk_at + dphi_at
        d = float(np.abs(phi_new - phi_at).max())
        phi_at = (1 - mixp) * phi_at + mixp * phi_new
        rms = float(np.sqrt(np.mean(((n_atom - mq) * 1e3) ** 2)))
        if verbose:
            print(f"  it{it:3d} |dphi|={d:.3e} V  n(z)rms={rms:.4f} me  "
                  f"n_tot={n_atom.sum():.4f}", flush=True)
        if d < tol:
            break
    n_atom = arc_density(phi_at)
    return _report(sigma_source, n_atom, phi_at, z, zj, mq, phi_qatk_at,
                   opa, Zat, coords, meta)


def _report(sigma_source, n_atom, phi_at, z, zj, mq, phi_qatk_at, opa, Zat,
            coords, meta):
    dn = (n_atom - mq) * 1e3; dphi = (phi_at - phi_qatk_at) * 1e3
    C = Zat == 6
    n_rms, n_max = float(np.sqrt(np.mean(dn**2))), float(np.abs(dn).max())
    p_rms, p_max = float(np.sqrt(np.mean(dphi**2))), float(np.abs(dphi).max())
    print("=" * 64)
    print(f"C-H GNR equilibrium NEGF+Poisson  [sigma={sigma_source}]  vs QATK")
    print(f"  n(z):   rms={n_rms:.4f} me   max={n_max:.4f} me")
    print(f"  n(z) carbons rms={np.sqrt(np.mean(dn[C]**2)):.4f}  H rms={np.sqrt(np.mean(dn[~C]**2)):.4f} me")
    print(f"  phi(z): rms={p_rms:.4f} mV   max={p_max:.4f} mV  (per-atom)")
    PLOTS.mkdir(parents=True, exist_ok=True)
    np.savez(PLOTS / f"ch_gnr_eq_{sigma_source}.npz",
             z=z, n=n_atom, phi=phi_at, n_qatk=mq, phi_qatk=phi_qatk_at,
             Z=Zat, opa=opa)
    _plot(sigma_source, z, zj, mq, n_atom, phi_qatk_at, phi_at, Zat, coords, meta)
    return dict(n_rms=n_rms, n_max=n_max, phi_rms=p_rms, phi_max=p_max,
                n=n_atom, phi=phi_at)


def _plot(sigma_source, z, zj, mq, nb, pq, pb, Zat, coords, meta):
    """Species-split per-period averages + sum panel + plain residual + phi."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    C = Zat == 6; H = ~C
    T = float(meta["armchair_period_angstrom"])
    zmin = z.min()
    cell = np.floor((z - zmin) / T + 1e-6).astype(int)

    def per_cell(mask, arr):
        cs = sorted(set(cell[mask]))
        zc = np.array([z[mask][cell[mask] == c].mean() for c in cs])
        ac = np.array([arr[mask][cell[mask] == c].mean() for c in cs])
        return zc, ac

    def per_cell_sum(arr):
        cs = sorted(set(cell))
        zc = np.array([z[cell == c].mean() for c in cs])
        ac = np.array([arr[cell == c].sum() / len(set(cell)) if False else
                       arr[cell == c].sum() for c in cs])
        return zc, ac

    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    # carbon n(z)
    zc, q = per_cell(C, mq); _, o = per_cell(C, nb)
    ax[0, 0].plot(zc, q, 'o-', ms=3, color='k', label='QATK')
    ax[0, 0].plot(zc, o, 's-', ms=3, color='tab:red', label='ours')
    ax[0, 0].set_title('carbon ⟨n⟩ per period'); ax[0, 0].set_ylabel('e/atom')
    ax[0, 0].legend(fontsize=8); ax[0, 0].axvline(zj, color='0.85')
    # hydrogen n(z)
    zh, qh = per_cell(H, mq); _, oh = per_cell(H, nb)
    ax[0, 1].plot(zh, qh, 'o-', ms=3, color='k', label='QATK')
    ax[0, 1].plot(zh, oh, 's-', ms=3, color='tab:red', label='ours')
    ax[0, 1].set_title('hydrogen ⟨n⟩ per period'); ax[0, 1].set_ylabel('e/atom')
    ax[0, 1].legend(fontsize=8); ax[0, 1].axvline(zj, color='0.85')
    # total charge per period
    zs, qs = per_cell_sum(mq); _, os = per_cell_sum(nb)
    ax[1, 0].plot(zs, qs, 'o-', ms=3, color='k', label='QATK')
    ax[1, 0].plot(zs, os, 's-', ms=3, color='tab:red', label='ours')
    ax[1, 0].set_title('total electrons per period (C+H)'); ax[1, 0].set_ylabel('e/period')
    ax[1, 0].legend(fontsize=8); ax[1, 0].axvline(zj, color='0.85')
    ax[1, 0].set_xlabel('z (Å)')
    # residual (per-atom, plain) + phi on twin
    dn = (nb - mq) * 1e3
    ax[1, 1].plot(z[C], dn[C], '.', ms=3, color='tab:red', label='C  ours−QATK')
    ax[1, 1].plot(z[H], dn[H], '.', ms=3, color='tab:blue', label='H  ours−QATK')
    ax[1, 1].axhline(0, color='0.8'); ax[1, 1].axvline(zj, color='0.85')
    ax[1, 1].set_title('n(z) residual (me/atom)'); ax[1, 1].set_xlabel('z (Å)')
    ax[1, 1].set_ylabel('me/atom'); ax[1, 1].legend(fontsize=8)

    nC = int(C.sum()); nH = int(H.sum())
    L = float(z.max() - z.min())
    fig.suptitle(f"QATK vs ours — GNR PN junction n(z) — ±{meta['doping_per_atom']} e/atom, "
                 f"{len(z)} atoms ({nC} C + {nH} H), L = {L:.1f} Å  [sigma={sigma_source}]")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = PLOTS / f"ch_gnr_eq_{sigma_source}.png"
    fig.savefig(out, dpi=140); print(f"  figure -> {out}")

    # separate phi figure
    fig2, a2 = plt.subplots(figsize=(7, 4.5))
    o = np.argsort(z)
    a2.plot(z[o], pq[o], 'o-', ms=2.5, color='k', label='QATK φ (per-atom)')
    a2.plot(z[o], pb[o], 's-', ms=2.5, color='tab:red', label='ours φ (SCF)')
    a2.axvline(zj, color='0.85'); a2.set_xlabel('z (Å)'); a2.set_ylabel('φ (V)')
    a2.legend(fontsize=8); a2.set_title(f'Self-consistent potential [sigma={sigma_source}]')
    fig2.tight_layout(); out2 = PLOTS / f"ch_gnr_eq_{sigma_source}_phi.png"
    fig2.savefig(out2, dpi=140); print(f"  figure -> {out2}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", choices=["qatk", "sancho_rubio"], default="qatk")
    ap.add_argument("--poisson", choices=["dolfinx"], default="dolfinx")
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--lam-tf", type=float, default=2.0)
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--a-orb", type=float, default=3.0)
    args = ap.parse_args()
    run(sigma_source=args.sigma, max_iter=args.iters, lam_TF_A=args.lam_tf,
        mixp=args.mix, a_orb=args.a_orb)


if __name__ == "__main__":
    main()
