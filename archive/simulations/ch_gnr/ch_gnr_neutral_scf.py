"""Remove the LAST structural crutch: predict the NEUTRAL device H from scratch.

Both from-scratch loops currently take `H_neutral = TB_ch_gnr_pn_0/H_device.npy` --
QATK's CONVERGED neutral-device Hamiltonian -- as their baseline.  Measured
(diagnostics/audit_baseline_provenance.py):

    H_neutral == H0_bare + 0.5 S (v_i + v_j)     EXACTLY (8.5e-14 eV)

with a neutral onsite shift v of rms 66 meV -- LARGER than the ~2 mV phi errors we now
chase, so it is a real input, not a rounding detail.  But v is a pure BULK property:
tiling ONE interior principal layer reproduces the whole device v to rms 0.85 meV.

So it is predictable.  This script solves for it self-consistently starting from the
VACUUM Extended-Huckel matrix H0_bare (IP + Wolfsberg-Helmholtz, reconstructed from the
static Huckel parameters by bare_huckel.py) with a NEUTRAL-ATOM charge reference:

    H(phi)  = dftb_perturb(H0_bare, phi)                 <=>  v = -phi
    n       = Ozaki-arc Mulliken at mu = Ef_neutral
    source  = n - valence   (4 e per C, 1 e per H -- neutral ATOMS, not QATK's Mulliken)
    phi_new = vacuum Poisson of that source, tau=3.2U shell + shell-average readback

Periodicity is imposed the cheap way: the device is 10 identical principal layers, so
after each density evaluation the per-atom source is AVERAGED over the interior PLs and
re-tiled.  A charge-neutral cell has no far field, so the interior of the 10-PL stack
is an excellent stand-in for the infinite bulk.

The leads inside ArcDensity are built once from the H handed to its constructor, so an
OUTER loop rebuilds them from the current H (v is small, so this converges in a few).

QATK inputs here: geometry, S, the static Huckel parameters, and the scalar Ef of the
neutral electrode.  NOT H_device, NOT any QATK Mulliken.

Run:  ~/miniforge3/envs/tsp/bin/python simulations/ch_gnr/ch_gnr_neutral_scf.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ch_gnr_equilibrium import (load_device, ArcDensity, DeviationPoisson,
                                dftb_charge_widths, dftb_perturb)
from bare_huckel import (load_huckel_params, ip_per_orbital, wolfsberg_K,
                         build_bare_H)


def solve_neutral(data_dir_neutral, *, workers=24, outer=4, max_iter=40, mixp=0.3,
                  tol=5e-6, lam_TF=2.0, buffer_layers=2, Ef=None, verbose=True):
    D0 = Path(data_dir_neutral)
    dev = load_device(D0)                     # geometry, S, QATK refs (compare only)
    S = dev["S"]; opa = dev["opa"]; off = dev["off"]; Z = dev["Z"]
    b = dev["block"]; N = dev["H"].shape[0]; nb = N // b
    lay = np.array([off[a] // b for a in range(len(opa))])
    if Ef is None:
        Ef = float(dev["Ef"])

    par = load_huckel_params(D0)
    ip = ip_per_orbital(Z, opa, par)
    H0 = build_bare_H(np.real(S), ip, wolfsberg_K(par)).astype(np.complex128)

    valence = np.where(Z == 6, 4.0, 1.0)      # NEUTRAL-ATOM reference
    pois = DeviationPoisson(dev["phi_grid"], dev["dsp"], dev["coords"],
                            lam_TF=lam_TF, widths=dftb_charge_widths(dev))
    interior = (lay >= buffer_layers) & (lay < nb - buffer_layers)

    # reference PL used for the periodic tiling (a deep interior layer)
    ref_pl = nb // 2
    cell = lay == ref_pl

    def tile(v_cell_by_atom):
        """Average over interior PLs, enforce EXACT per-cell neutrality, then re-tile.

        Neutrality is not cosmetic.  The bulk unit cell must be exactly neutral; a
        residual of even +0.003 e per PL (which the arc leaves) is a UNIFORM charge
        density once tiled, and in the finite 10-PL box it produces a spurious
        long-range potential of ~5 meV -- the same order as the offset we are trying
        to resolve (v has rms 66 meV).  So project the net charge out.
        """
        M = np.stack([v_cell_by_atom[lay == i] for i in range(nb)])
        avg = M[buffer_layers:nb - buffer_layers].mean(axis=0)
        avg = avg - avg.sum() / len(avg)              # exact cell neutrality
        out = np.empty_like(v_cell_by_atom)
        for i in range(nb):
            out[lay == i] = avg
        return out

    phi = np.zeros(len(opa))
    for o in range(outer):
        devA = dict(dev)
        devA["H"] = dftb_perturb(H0, phi, S, opa)      # leads consistent with this H
        dens = ArcDensity(devA, sigma="sancho_rubio", mu=Ef)
        dens.H_baseline = H0
        for it in range(max_iter):
            n = dens.n_atom_abs(phi, workers=workers)
            src = tile(n - valence)
            phi_new, _ = pois.step_abs(src, 0.0)
            d = float(np.abs(phi_new - phi).max())
            phi = (1 - mixp) * phi + mixp * phi_new
            if verbose and (it % 5 == 0 or d < tol):
                print(f"  outer {o} it {it:3d} |dphi|={d:.3e} V  "
                      f"n_tot={n.sum():.4f}  <v>={-phi.mean()*1e3:+.3f} meV",
                      flush=True)
            if d < tol:
                break
    n = dens.n_atom_abs(phi, workers=workers)
    v_ours = -phi
    H_ours = dftb_perturb(H0, phi, S, opa)
    return dict(v=v_ours, phi=phi, n=n, H=H_ours, H0=H0, lay=lay,
                interior=interior, dev=dev, Ef=Ef)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--outer", type=int, default=4)
    ap.add_argument("--iters", type=int, default=40)
    a = ap.parse_args()

    D0 = _SRC / "data" / "TB_ch_gnr_pn_0"
    r = solve_neutral(D0, workers=a.workers, outer=a.outer, max_iter=a.iters)
    dev, lay, interior = r["dev"], r["lay"], r["interior"]
    opa, off, Z, S = dev["opa"], dev["off"], dev["Z"], np.real(dev["S"])

    # ---- ground truth: QATK's converged neutral H ----
    Hn_q = np.load(D0 / "H_device.npy").real
    dif = Hn_q - np.real(r["H0"])
    va = lambda v: np.array([v[off[a]:off[a + 1]].mean() for a in range(len(opa))])
    v_q = va(np.diag(dif) / np.maximum(np.diag(S), 1e-12))
    n_q = np.load(D0 / "mulliken_qatk_per_atom.npy").astype(float)

    dv = (r["v"] - v_q) * 1e3
    dn = (r["n"] - n_q) * 1e3
    print("\n" + "=" * 88)
    print("FROM-SCRATCH NEUTRAL DEVICE (baseline H0_bare, neutral-atom reference)")
    print("=" * 88)
    print(f"  QATK v_neutral:  rms {np.sqrt((v_q**2).mean())*1e3:8.3f} meV   "
          f"range [{v_q.min()*1e3:+.2f}, {v_q.max()*1e3:+.2f}] meV")
    print(f"  ours  v:         rms {np.sqrt((r['v']**2).mean())*1e3:8.3f} meV   "
          f"range [{r['v'].min()*1e3:+.2f}, {r['v'].max()*1e3:+.2f}] meV")
    print(f"  v error:         interior rms {np.sqrt((dv[interior]**2).mean()):8.3f} meV"
          f"   all {np.sqrt((dv**2).mean()):8.3f} meV   max {np.abs(dv).max():.3f} meV")
    for zz, nm in ((6, "C"), (1, "H")):
        m = Z == zz
        print(f"     {nm}: ours mean {r['v'][m].mean()*1e3:+8.3f}  QATK "
              f"{v_q[m].mean()*1e3:+8.3f} meV   err rms "
              f"{np.sqrt((dv[m]**2).mean()):7.3f} meV")
    print(f"  n error:         interior rms {np.sqrt((dn[interior]**2).mean()):8.4f} me"
          f"   all {np.sqrt((dn**2).mean()):8.4f} me   n_tot {r['n'].sum():.4f}")
    Hd = np.abs(np.real(r["H"]) - Hn_q)
    print(f"  H error:         fro {np.sqrt((Hd**2).sum()):.4f} eV   max {Hd.max():.4f} eV"
          f"   (QATK |H_n - H0_bare| fro = {np.sqrt((dif**2).sum()):.4f} eV)")
    np.savez(_HERE / "ch_gnr_neutral_scf_result.npz",
             v=r["v"], v_qatk=v_q, n=r["n"], n_qatk=n_q, H=np.real(r["H"]),
             H0=np.real(r["H0"]), lay=lay, interior=interior, Ef=r["Ef"])
    print(f"\n  saved ch_gnr_neutral_scf_result.npz")
