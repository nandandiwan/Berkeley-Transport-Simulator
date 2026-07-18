"""Doped PN-junction self-consistent NEGF-Poisson loop with +/-NdNa compensation.

Copies QATK's AtomicCompensationCharge mechanism: the ionized dopant +/-NdNa is a
FIXED Poisson background (NOT overwritten onto n), and the electron density is
solved self-consistently. The built-in potential Vbi and the depletion profile
(and the contacts settling to 4+/-NdNa) emerge from the loop -- no clamp.

Reuses the already-built BareHEquilibriumSCF (rho = NdNa - (n - n_neutral),
self-consistent arc density with QATK's cached contour Sigma, vacuum eps_r=1,
trust-radius mixing). Here concentration_cm3=2e19 (was 0 for the intrinsic
Milestone B). poisson_mode='berkeley' = the self-consistent FEM loop.

Run in negf_env (needs dolfinx for the FEM Poisson):
    ~/.conda/envs/negf_env/bin/python tests/diagnostics/probe_doped_scf.py [max_iter] [poisson_mode]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Parallelize over the 16 k-points (threads; numpy releases the GIL) with modest
# per-thread BLAS so 16 k-threads x few BLAS threads fills the box without
# oversubscribing (16 x 4 = 64 of 112 cores).
_THREADS = os.environ.get("THREADS", "4")
_KWORKERS = int(os.environ.get("KWORKERS", "16"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)

import numpy as np

_SRC = Path(__file__).resolve().parents[2]
for p in (_SRC, _SRC / "negf", _SRC / "poisson", _SRC / "tests" / "diagnostics"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

DATA = _SRC / "data" / "TB_pn_junction_2e19_Vbias_p0p0000V"
GEOM = _SRC / "data" / "TB_pn_junction_2e19"


def main():
    argv = [a for a in sys.argv[1:] if not a.startswith("-")]
    max_iter = int(argv[0]) if len(argv) > 0 else 25
    poisson_mode = argv[1] if len(argv) > 1 else "berkeley"

    from bare_h_equilibrium_scf import (BareHEquilibriumSCF,
                                        BareHEquilibriumSCFConfig)
    cfg = BareHEquilibriumSCFConfig(
        data_dir=DATA, reference_dir=DATA, sigma_dir=DATA, geometry_dir=GEOM,
        concentration_cm3=2.0e19, poisson_mode=poisson_mode,
        poisson_contact_mode="dirichlet",
        max_iter=max_iter, mix=0.2, density_mix=0.35, max_phi_step=0.5,
        n_workers=_KWORKERS, verbose=True)
    print(f"=== doped self-consistent NEGF-Poisson (conc=2e19, "
          f"poisson_mode={poisson_mode}, max_iter={max_iter}) ===")
    res = BareHEquilibriumSCF(cfg).run()

    # ---- validate vs QATK ----
    z = np.load(DATA / "central_coords_angstrom.npy")[:, 2]
    o = np.argsort(z); z = z[o]
    mq = np.load(DATA / "mulliken_qatk_per_atom.npy")[o]
    n_b = res.n_atom[o]
    phi_b = res.phi_atom_V[o]
    phi_q_z = np.load(DATA / "phi_qatk_z_avg_V.npy")
    zq = np.load(DATA / "phi_qatk_axis_z_A.npy")
    phi_q_at = np.interp(z, zq, phi_q_z)
    NdNa = np.load(DATA / "phi_qatk_atom_V.npy")  # placeholder; recomputed below
    import json
    m = json.loads((DATA / "metadata.json").read_text())
    comp = m["doping_compensation_per_atom"]; zj = float(m["junction_z_angstrom"])
    NdNa = np.where(z < zj, comp["p_type"], comp["n_type"])

    dn = (n_b - mq) * 1e3
    rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
    print("=" * 70)
    print("VALIDATION vs QATK:")
    print(f"  Vbi (phi drop): Berkeley={phi_b[-5:].mean()-phi_b[:5].mean():+.4f} V  "
          f"QATK={phi_q_at[-5:].mean()-phi_q_at[:5].mean():+.4f} V  (target 1.113)")
    print(f"  phi(z) vs QATK: rms={rms((phi_b-phi_q_at)*1e3):.2f} mV  "
          f"max={np.abs((phi_b-phi_q_at)*1e3).max():.2f} mV")
    print(f"  n(z) vs QATK:   rms={rms(dn):.4f} me  max={np.abs(dn).max():.4f} me")
    print(f"  deep-bulk n-4: Berkeley p={ (n_b[20]-4)*1e3:+.3f} n={(n_b[-20]-4)*1e3:+.3f} me | "
          f"QATK p={(mq[20]-4)*1e3:+.3f} n={(mq[-20]-4)*1e3:+.3f} me (want ~-0.36/+0.37, NOT -0.40)")
    print(f"  contacts n-4:  Berkeley L={(n_b[0]-4)*1e3:+.3f} R={(n_b[-1]-4)*1e3:+.3f} | "
          f"QATK L={(mq[0]-4)*1e3:+.3f} R={(mq[-1]-4)*1e3:+.3f} me")
    print(f"  SCF: {len(res.history.get('residual', []))} iters, {res.elapsed_s:.1f}s")
    np.save(DATA / "berk_scf_n_atom.npy", res.n_atom)
    np.save(DATA / "berk_scf_phi_atom_V.npy", res.phi_atom_V)
    _figure(z, zj, mq, n_b, phi_b, phi_q_at, NdNa)


def _figure(z, zj, mq, n_b, phi_b, phi_q_at, NdNa):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    me = lambda x: (x - 4.0) * 1e3
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ax[0].plot(z, phi_q_at, 'o-', ms=3, color='k', label='QATK phi')
    ax[0].plot(z, phi_b, 's-', ms=3, color='tab:red', label='Berkeley SCF phi')
    ax[0].axvline(zj, color='0.85', lw=0.8)
    ax[0].set_xlabel('z (Å)'); ax[0].set_ylabel('phi(z) (V)')
    ax[0].set_title('Self-consistent Vbi'); ax[0].legend(fontsize=8)
    ax[1].plot(z, me(mq), 'o-', ms=3, color='k', label='QATK n')
    ax[1].plot(z, me(n_b), 's-', ms=3, color='tab:red', label='Berkeley SCF n')
    ax[1].plot(z, NdNa * 1e3, ':', color='0.5', lw=1.0, label='±NdNa (Poisson bg)')
    ax[1].axvline(zj, color='0.85', lw=0.8); ax[1].axhline(0, color='0.9', lw=0.6)
    ax[1].set_xlabel('z (Å)'); ax[1].set_ylabel('n(z) − 4 (me/atom)')
    ax[1].set_title('n(z): compensation as Poisson background (no override)')
    ax[1].legend(fontsize=8)
    fig.suptitle('Doped PN junction: self-consistent NEGF–Poisson (±NdNa compensation)',
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = Path(__file__).resolve().parent / "doped_scf_compare.png"
    fig.savefig(out, dpi=140); print(f"figure -> {out}")


if __name__ == "__main__":
    main()
