"""GNR PN junction: Berkeley equilibrium arc n(z) at QATK's H vs QATK Mulliken.

The clean test for the simple single-orbital armchair-GNR model: given QATK's
converged device Hamiltonian (potential baked in) and the Ozaki-contour lead
self-energies, does the finite-device arc reproduce QATK's Mulliken n(z)?
No Poisson loop -- this isolates the NEGF density-matrix construction.

    python tests/diagnostics/probe_gnr_nz.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[2]
import sys
for p in (_SRC, _SRC / "negf", _SRC / "poisson"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from energy_integration import OzakiContour           # noqa: E402
from negf_functions import KT                          # noqa: E402
from spill_in_density import equilibrium_mulliken_with_spill_in  # noqa: E402

DATA = _SRC / "data" / "TB_gnr_pn_0.004"


def main() -> None:
    meta = json.loads((DATA / "metadata.json").read_text())
    opa = int(meta["orbs_per_atom"])                   # 1 for the pi model
    mu = float(meta["fermi_level_eV"])
    zj = float(meta["junction_z_angstrom"])

    H = np.load(DATA / "H_bare_kstack.npy").astype(np.complex128)   # (1, N, N)
    S = np.load(DATA / "S_bare_kstack.npy").astype(np.complex128)
    kw = np.load(DATA / "kweights_xy.npy").astype(float)
    qL = np.load(DATA / "qatk_sigma_L.npy").astype(np.complex128)
    qR = np.load(DATA / "qatk_sigma_R.npy").astype(np.complex128)
    cE = np.load(DATA / "qatk_sigma_contour_E.npy").astype(np.complex128)
    mq = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)
    z = np.load(DATA / "central_coords_angstrom.npy")[:, 2]

    # normalize sigma stacks to (n_k, n_E, nlead, nlead)
    if qL.ndim == 3:
        qL = qL[None]
        qR = qR[None]
    n_k = H.shape[0]
    n_orb = H.shape[1]
    n_atoms = n_orb // opa

    oc = OzakiContour(mu=mu, kT=KT, n_poles=cE.shape[0])
    _, cw = oc.points_and_weights()
    baseline = oc.baseline_per_orbital                 # 0.5 per orbital per spin

    def _noop_sigma(*a, **k):
        raise RuntimeError("cache only")

    acc = np.zeros(n_orb, dtype=float)
    for ik in range(n_k):
        n_orb_k = equilibrium_mulliken_with_spill_in(
            H[ik], S[ik], _noop_sigma, cE, cw, parts=None,
            SL_arc_cache=qL[ik], SR_arc_cache=qR[ik], hermitise=True,
            baseline_per_orbital=baseline, orbs_per_atom=opa,
            return_report=False)
        acc += float(kw[ik]) * n_orb_k
    n_atom = 2.0 * acc.reshape(n_atoms, opa).sum(axis=1)   # x2 spin -> neutral 1.0

    o = np.argsort(z)
    z, mq, n_b = z[o], mq[o], n_atom[o]
    me = lambda x: (x - 1.0) * 1e3                      # from neutral 1 e/atom
    dn = (n_b - mq) * 1e3
    rms = float(np.sqrt(np.mean(dn ** 2)))
    print("=" * 66)
    print("GNR arc n(z) at QATK H vs QATK Mulliken (no Poisson)")
    print(f"  n_atoms={n_atoms} opa={opa} mu={mu:.4f} eV  n_k={n_k}")
    print(f"  totals: arc={n_b.sum():.4f}  QATK={mq.sum():.4f}  (want {n_atoms})")
    print(f"  n(z) vs QATK:  rms={rms:.4f} me  max={np.abs(dn).max():.4f} me")
    print(f"  contacts (me from 1): arc L={me(n_b[0]):+.3f} R={me(n_b[-1]):+.3f}"
          f" | QATK L={me(mq[0]):+.3f} R={me(mq[-1]):+.3f}")
    print(f"  junction dip (me): arc={me(n_b[n_atoms//2]):+.3f} "
          f"QATK={me(mq[n_atoms//2]):+.3f}")

    _plot(z, zj, mq, n_b, dn, rms)


def _plot(z, zj, mq, n_b, dn, rms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    me = lambda x: (x - 1.0) * 1e3
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(8.5, 6), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})
    ax.axhline(0, color="0.85", lw=0.8)
    ax.axvline(zj, color="0.85", lw=0.8)
    ax.plot(z, me(mq), "o-", ms=3.5, lw=1.0, color="#222", label="QATK Mulliken")
    ax.plot(z, me(n_b), "s-", ms=3.0, lw=1.0, color="#d1495b",
            label="Berkeley arc @ QATK H")
    ax.set_ylabel(r"$n(z)-1$  (me / atom)")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"Armchair-GNR (Na=7) PN junction  n(z)   "
                 f"(rms {rms:.3f} me)  — no Poisson", fontsize=10)
    axr.axhline(0, color="0.85", lw=0.8)
    axr.axvline(zj, color="0.85", lw=0.8)
    axr.plot(z, dn, "-", lw=1.0, color="#30638e")
    axr.fill_between(z, dn, 0, color="#30638e", alpha=0.15)
    axr.set_ylabel(r"$\Delta n$ (me)")
    axr.set_xlabel(r"$z$ (Å)")
    out = Path(__file__).resolve().parent / "gnr_nz_arc_vs_qatk.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  figure -> {out}")


if __name__ == "__main__":
    main()
