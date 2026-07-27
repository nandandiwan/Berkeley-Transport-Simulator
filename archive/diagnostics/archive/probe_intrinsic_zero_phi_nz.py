"""Intrinsic Si device: QATK n(z) vs Berkeley at phi=0, zero doping.

Uses
----
QATK reference (Ozaki M=64 SCF, concentration=0):
    device_sims/diagnostics/intrinsic_qatk/

Bare TB H(k) + S(k):
    DFT_data/TB_pn_junction_0/   (from Device_Silicon_alpha_100_0.hdf5)

QATK Sigma on Ozaki contour:
    device_sims/diagnostics/intrinsic_qatk/  (qatk_sigma_*.npy)

Compares
--------
1. H_intrinsic bare vs H_pn_2e19 bare (gauge / geometry fingerprint)
2. QATK Mulliken n(z) vs Berkeley Ozaki NEGF with dphi=0

Run (from ``device_sims/``)::

    python diagnostics/probe_intrinsic_zero_phi_nz.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import (
    _retarded_partial_inverse_blocks,
    assemble_block_tridiagonal,
)
from si_data import device_central_region_partitions, load_pn_junction_data
from spill_in_density import negf_kstack_density_with_spill_in

QATK_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk"
DATA_DIR = ROOT / "data" / "TB_pn_junction_0"
PN_DIR = ROOT / "data" / "TB_pn_junction_2e19"
PLOTS = ROOT / "tests" / "diagnostics" / "plots"
CACHE = ROOT / "tests" / "diagnostics" / "cache"


def fermi_from_bands(Hk, Sk):
    from scipy.linalg import eigh
    ev = np.sort(eigh(Hk[0], Sk[0], eigvals_only=True).real)
    occ = ev[ev <= 0.0]
    unocc = ev[ev > 0.0]
    if occ.size and unocc.size:
        return 0.5 * (occ[-1] + unocc[0])
    return float(ev[ev.size // 2])


def audit_hamiltonians(H_int, H_pn, Sk_int):
    print("\n" + "=" * 72)
    print("A. BARE H(k) COMPARISON  (intrinsic 0-doping vs pn 2e19 geometry)")
    print("=" * 72)
    d = H_int - H_pn
    off = d.copy()
    for ik in range(d.shape[0]):
        off[ik] = d[ik] - np.diag(np.diag(d[ik]))
    print(f"  max|H_int - H_pn| full     = {np.max(np.abs(d)):.6e} eV")
    print(f"  max|H_int - H_pn| offdiag  = {np.max(np.abs(off)):.6e} eV")
    print(f"  max|H_int - H_pn| diag     = {np.max(np.abs(np.diag(d[0]))):.6e} eV")
    print(f"  max|S_int - I| @ k=0       = "
          f"{np.max(np.abs(Sk_int[0] - np.eye(Sk_int.shape[1]))):.6e}")
    if np.max(np.abs(d)) < 1e-10:
        print("  => identical bare TB (same geometry + zero doping tags)")
    elif np.max(np.abs(off)) < 1e-10:
        print("  => same off-diagonal TB; diagonal gauge shift only")
    else:
        print("  => off-diagonal TB differs (not just a gauge shift)")


def main():
    print("=" * 72)
    print("Intrinsic Si: zero phi, zero doping — QATK n(z) vs Berkeley")
    print("=" * 72)

    for p, label in [
        (QATK_DIR / "mulliken_qatk_per_atom.npy", "QATK Mulliken"),
        (DATA_DIR / "H_bare_kstack.npy", "bare H(k)"),
        (QATK_DIR / "qatk_sigma_L.npy", "QATK Sigma L"),
    ]:
        if not p.is_file():
            print(f"ERROR: missing {label}: {p}")
            print("  Run setup first (see script docstring / README in output).")
            return 1

    qmeta = json.load(open(QATK_DIR / "metadata.json"))
    phi_q = np.load(QATK_DIR / "phi_qatk_atom_V.npy")
    n_qatk = np.load(QATK_DIR / "mulliken_qatk_per_atom.npy")
    coords_path = PN_DIR / "central_coords_angstrom.npy"
    z_atom = np.load(coords_path)[:, 2] if coords_path.is_file() else np.arange(104.0)

    Hk = np.load(DATA_DIR / "H_bare_kstack.npy")
    Sk = np.load(DATA_DIR / "S_bare_kstack.npy")
    kw = np.load(QATK_DIR / "kweights_xy.npy").astype(float)
    qsigL = np.load(QATK_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(QATK_DIR / "qatk_sigma_R.npy")
    qsigE = np.load(QATK_DIR / "qatk_sigma_contour_E.npy")

    opa = 10
    n_atoms = Hk.shape[1] // opa
    n_lead = 80

    if (PN_DIR / "H_bare_kstack.npy").is_file():
        H_pn = np.load(PN_DIR / "H_bare_kstack.npy")
        if H_pn.shape == Hk.shape:
            audit_hamiltonians(Hk, H_pn, Sk)

    Ef = fermi_from_bands(Hk, Sk)
    if (DATA_DIR / "metadata.json").is_file():
        md = json.load(open(DATA_DIR / "metadata.json"))
        if "fermi_level_eV" in md:
            Ef = float(md["fermi_level_eV"])

    Vbi = float(phi_q[-8:].mean() - phi_q[:8].mean())
    print(f"\n  QATK phi range     : [{phi_q.min():+.3e}, {phi_q.max():+.3e}] V")
    print(f"  QATK Vbi           : {Vbi:+.3e} V")
    print(f"  QATK n total       : {n_qatk.sum():.6f} e  (expect 416)")
    print(f"  QATK n per atom    : [{n_qatk.min():.6f}, {n_qatk.max():.6f}]")
    print(f"  Ef (bands mid-gap) : {Ef:+.6f} eV")

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=qsigL.shape[1])
    cE, cw = oc.points_and_weights()
    dcE = float(np.max(np.abs(cE - qsigE)))
    print(f"  Ozaki M={qsigL.shape[1]}, max|cE - sigma cache| = {dcE:.3e} eV")
    if dcE > 1e-6:
        print("  WARNING: contour / sigma cache mismatch")

    parts = device_central_region_partitions(
        load_pn_junction_data(PN_DIR), method="electrode_length")

    dphi = np.zeros(Hk.shape[1], dtype=np.complex128)
    print("\n" + "=" * 72)
    print("B. BERKELEY NEGF @ bare H, dphi=0  (phi already ~0)")
    print("=" * 72)
    t0 = time.time()
    n_orb = negf_kstack_density_with_spill_in(
        Hk, Sk, dphi, qsigL, qsigR, cE, cw, kw, parts,
        orbs_per_atom=opa,
        baseline_per_orbital=oc.baseline_per_orbital,
        hermitise=True,
    )
    n_berk = 2.0 * n_orb.reshape(n_atoms, opa).sum(axis=1)
    print(f"  computed in {time.time() - t0:.1f}s")

    err = (n_berk - n_qatk) * 1e3
    print(f"\n  sum(n_Berk) = {n_berk.sum():.6f}  sum(n_QATK) = {n_qatk.sum():.6f}")
    print(f"  max|dn|     = {np.max(np.abs(err)):.4f} me/atom")
    print(f"  rms|dn|     = {np.sqrt(np.mean(err**2)):.4f} me/atom")
    print(f"  mean|dn|    = {np.mean(np.abs(err)):.4f} me/atom")

    for name, idx in [
        ("L ext", parts.left_extension_atoms),
        ("scatter", parts.scattering_atoms),
        ("R ext", parts.right_extension_atoms),
    ]:
        idx = np.asarray(idx)
        e = err[idx]
        print(f"  {name:8s} max|err|={np.max(np.abs(e)):.4f} me  "
              f"mean={e.mean():+.4f} me")

    # Optional: Mulliken directly from QATK P
    P_path = QATK_DIR / "density_matrix_kstack.npy"
    if P_path.is_file():
        P = np.load(P_path)
        S_q = np.load(QATK_DIR / "S_device_kstack_DM.npy")
        n_p = np.zeros(n_atoms)
        for ik in range(P.shape[0]):
            wf = float(kw[ik])
            n_orb_p = np.real(np.diag(P[ik] @ S_q[ik]))
            n_p += wf * n_orb_p.reshape(n_atoms, opa).sum(axis=1)
        dm_err = (n_p - n_qatk) * 1e3
        print(f"\n  QATK P@S vs stored Mulliken: max={np.max(np.abs(dm_err)):.6f} me")

    PLOTS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.4, 1]))
    ax = axes[0]
    ax.plot(z_atom, n_qatk, "k-", lw=1.6, label="QATK n(z)")
    ax.plot(z_atom, n_berk, "C0o-", ms=3, lw=0.8, label="Berkeley n(z)")
    ax.axhline(4.0, color="gray", ls=":", lw=0.8)
    ax.set_ylabel("n (e/atom)")
    ax.set_title("Intrinsic Si, zero phi / zero doping")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(z_atom, err, "C1.-", ms=3)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("Berkeley − QATK (me/atom)")
    ax.set_title(f"Residual  max|dn|={np.max(np.abs(err)):.3f} me/atom")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_png = PLOTS / "probe_intrinsic_zero_phi_nz.png"
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)

    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE / "probe_intrinsic_zero_phi_nz.npz",
        n_qatk=n_qatk, n_berk=n_berk, err_me=err, z_atom=z_atom,
        Ef=Ef, phi_q=phi_q, Vbi=Vbi,
    )
    print(f"\n  plot  -> {out_png}")
    print(f"  cache -> {CACHE / 'probe_intrinsic_zero_phi_nz.npz'}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
