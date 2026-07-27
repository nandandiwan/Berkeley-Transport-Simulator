"""GNR PN junction self-consistent NEGF + 1D-Poisson loop vs QATK.

Quasi-1D PN junction => 1D Poisson along transport z (robust; no 3D FEM). Arc
density (validated exact at QATK's H) + physical 1D Poisson
(d2phi/dz2 = -rho_v/eps0, eps_r=1 vacuum), Dirichlet phi(0)=0, phi(L)=Vbi_qatk.
QATK-frame: H_bare = QATK converged H, phi_ref = QATK phi, so the loop develops
the deviation. Reports self-consistent n(z)/phi(z) vs QATK.

    python tests/diagnostics/probe_gnr_scf.py [max_iter]
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

_SRC = Path(__file__).resolve().parents[2]
for p in (_SRC, _SRC / "negf", _SRC / "poisson"):
    sys.path.insert(0, str(p))
from energy_integration import OzakiContour            # noqa: E402
from negf_functions import KT                           # noqa: E402
from spill_in_density import equilibrium_mulliken_with_spill_in  # noqa: E402

DATA = _SRC / "data" / "TB_gnr_pn_0.004"
EPS0 = 8.8541878128e-12            # F/m
QE = 1.602176634e-19              # C
ANG = 1e-10


def poisson_1d(z_nodes, rho_v, phi0, phiL):
    """Solve d2phi/dz2 = -rho_v/eps0 on non-uniform 1D grid (z in Angstrom,
    rho_v in C/m^3), Dirichlet phi(z0)=phi0, phi(zN)=phiL. Returns phi (V)."""
    n = len(z_nodes)
    z = z_nodes * ANG
    A = np.zeros((n, n)); b = np.zeros(n)
    A[0, 0] = 1.0; b[0] = phi0
    A[-1, -1] = 1.0; b[-1] = phiL
    for i in range(1, n - 1):
        hm = z[i] - z[i - 1]; hp = z[i + 1] - z[i]
        A[i, i - 1] = 2.0 / (hm * (hm + hp))
        A[i, i + 1] = 2.0 / (hp * (hm + hp))
        A[i, i] = -(A[i, i - 1] + A[i, i + 1])
        b[i] = -rho_v[i] / EPS0
    return np.linalg.solve(A, b)


def main():
    max_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    meta = json.loads((DATA / "metadata.json").read_text())
    opa = int(meta["orbs_per_atom"]); mu = float(meta["fermi_level_eV"])
    zj = float(meta["junction_z_angstrom"])
    vol_m3 = float(meta["atom_volume_angstrom3"]) * 1e-30

    H = np.load(DATA / "H_bare_kstack.npy").astype(np.complex128)
    S = np.load(DATA / "S_bare_kstack.npy").astype(np.complex128)
    kw = np.load(DATA / "kweights_xy.npy").astype(float)
    qL = np.load(DATA / "qatk_sigma_L.npy").astype(np.complex128)
    qR = np.load(DATA / "qatk_sigma_R.npy").astype(np.complex128)
    cE = np.load(DATA / "qatk_sigma_contour_E.npy").astype(np.complex128)
    mq = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)
    z = np.load(DATA / "central_coords_angstrom.npy")[:, 2]
    pq_z = np.load(DATA / "phi_qatk_z_avg_V.npy"); pq_ax = np.load(DATA / "phi_qatk_axis_z_A.npy")
    if qL.ndim == 3: qL = qL[None]; qR = qR[None]
    n_k, n_orb = H.shape[0], H.shape[1]
    n_atoms = n_orb // opa
    NdNa = np.where(z < zj - 1e-6, meta["doping_compensation_per_atom"]["p_type"],
                    meta["doping_compensation_per_atom"]["n_type"])
    phi_qatk_atom = np.interp(z, pq_ax, pq_z)
    Vbi = float(phi_qatk_atom[z > z.max() - 6].mean() - phi_qatk_atom[z < z.min() + 6].mean())

    oc = OzakiContour(mu=mu, kT=KT, n_poles=cE.shape[0])
    _, cw = oc.points_and_weights(); base = oc.baseline_per_orbital

    # unique z-slices for the 1D Poisson grid
    zr = np.round(z, 3); zs = np.unique(zr); slice_of = {v: i for i, v in enumerate(zs)}
    idx_slice = np.array([slice_of[v] for v in zr])
    counts = np.array([(idx_slice == i).sum() for i in range(len(zs))])

    def arc_density(phi_atom):
        dphi = np.repeat(phi_atom - phi_qatk_atom, opa).astype(np.complex128)
        diag = np.arange(n_orb); acc = np.zeros(n_orb)
        for ik in range(n_k):
            Hk = H[ik].copy(); Hk[diag, diag] -= dphi
            nk = equilibrium_mulliken_with_spill_in(
                Hk, S[ik], None, cE, cw, parts=None, SL_arc_cache=qL[ik],
                SR_arc_cache=qR[ik], hermitise=True, baseline_per_orbital=base,
                orbs_per_atom=opa, return_report=False)
            acc += float(kw[ik]) * nk
        return 2.0 * acc.reshape(n_atoms, opa).sum(axis=1)

    phi_atom = phi_qatk_atom.copy()      # QATK-frame start
    mix = 0.3
    for it in range(max_iter):
        n_atom = arc_density(phi_atom)
        excess = n_atom - (1.0 + NdNa)                # electrons - neutral
        rho_atom = NdNa - (n_atom - 1.0)              # net charge (e/atom): +donor -electrons
        # per-slice volume charge density (C/m^3)
        q_slice = np.array([rho_atom[idx_slice == i].sum() for i in range(len(zs))])
        v_slice = counts * vol_m3
        rho_v = q_slice * QE / v_slice
        phi_new_slice = poisson_1d(zs, rho_v, 0.0, Vbi)
        phi_new = phi_new_slice[idx_slice]
        dphimax = np.abs(phi_new - phi_atom).max()
        phi_atom = (1 - mix) * phi_atom + mix * phi_new
        if it % 5 == 0 or dphimax < 1e-4:
            dn = (n_atom - mq) * 1e3
            print("  it%3d |dphi|=%.2e V  n(z)rms=%.4f me  n_tot=%.3f" %
                  (it, dphimax, np.sqrt(np.mean(dn**2)), n_atom.sum()), flush=True)
        if dphimax < 1e-4:
            break

    n_atom = arc_density(phi_atom)
    o = np.argsort(z); zz, mqs, nb, pb = z[o], mq[o], n_atom[o], phi_atom[o]
    pqs = phi_qatk_atom[o]
    dn = (nb - mqs) * 1e3
    print("=" * 62)
    print("GNR self-consistent NEGF + 1D-Poisson vs QATK")
    print("  Vbi(imposed)=%.4f V" % Vbi)
    print("  n(z) vs QATK: rms=%.4f me  max=%.4f me" % (np.sqrt(np.mean(dn**2)), np.abs(dn).max()))
    print("  phi(z) vs QATK: rms=%.2f mV  max=%.2f mV" %
          (np.sqrt(np.mean(((pb - pqs) * 1e3)**2)), np.abs((pb - pqs) * 1e3).max()))
    _plot(zz, zj, mqs, nb, pqs, pb, dn)


def _plot(z, zj, mq, nb, pq, pb, dn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    me = lambda x: (x - 1.0) * 1e3
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ax[0].plot(z, pq, 'o-', ms=2.5, color='k', label='QATK phi')
    ax[0].plot(z, pb, 's-', ms=2.5, color='tab:red', label='Berkeley SCF phi')
    ax[0].axvline(zj, color='0.85'); ax[0].set_xlabel('z (Å)'); ax[0].set_ylabel('phi (V)')
    ax[0].legend(fontsize=8); ax[0].set_title('Self-consistent potential')
    ax[1].plot(z, me(mq), 'o-', ms=2.5, color='k', label='QATK n')
    ax[1].plot(z, me(nb), 's-', ms=2.5, color='tab:red', label='Berkeley SCF n')
    ax[1].axvline(zj, color='0.85'); ax[1].axhline(0, color='0.9')
    ax[1].set_xlabel('z (Å)'); ax[1].set_ylabel('n(z)-1 (me/atom)')
    ax[1].legend(fontsize=8); ax[1].set_title('Self-consistent n(z)')
    fig.suptitle('GNR PN junction: self-consistent NEGF + 1D Poisson')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = Path(__file__).resolve().parent / "gnr_scf_vs_qatk.png"
    fig.savefig(out, dpi=140); print("  figure -> %s" % out)


if __name__ == "__main__":
    main()
