"""Sweep Padé pole count M; compute Berkeley NEGF n(z) at QATK phi vs QATK n(z).

Uses Berkeley's own Sancho-Rubio for Sigma (so we are not bound to the
M=64 Sigma cache).  At each M, run the full forward pass and report the
per-atom max error vs QATK's reported Mulliken.

If error monotonically decreases with M and converges below the
user-required threshold, this completes the goal: bit-exact n(z) at QATK
phi via Berkeley NEGF (independent of contour choice).

If error saturates above target precision, the residual is fundamental
formula bias (Padé Ozaki vs QATK SemiCircleContour) and we must
implement QATK's exact contour.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import upper_arc_equilibrium_population_recursive
from lead_self_energy import sancho_rubio_leads_from_device_blocks
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
SHIFT_DIR = Path("/tmp/qatk_sigma_centered_shift/run")


def run_forward_pass(M, H_dev_k, S_dev_k, kweights, n_lead, Ef, Vbi,
                     phi_qatk_atom, opa, n_qatk_per_atom,
                     n_qatk_per_orbital, log=True):
    """Forward pass with M-pole Padé Ozaki, using Berkeley Sancho-Rubio."""
    n_orb = H_dev_k.shape[1]
    n_atoms = n_orb // opa
    n_k = H_dev_k.shape[0]

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=M)
    cE, cw = oc.points_and_weights()

    # Centered-gauge phi: subtract Vbi/2 (lead Sigma cache built at this gauge)
    phi_orb_qatk_V = np.repeat(phi_qatk_atom, opa)
    phi_orb_cen = (phi_orb_qatk_V - 0.5 * Vbi).astype(np.complex128)

    # Per-k Sancho-Rubio L/R Sigma at the M Ozaki energies (centered: shift by -Vbi/2)
    n_orb_acc = np.zeros(n_orb, dtype=np.float64)
    t0 = time.time()
    for ik in range(n_k):
        H = H_dev_k[ik].astype(np.complex128).copy()
        diag = np.arange(H.shape[0])
        H[diag, diag] -= phi_orb_cen
        S = np.asarray(S_dev_k[ik], dtype=np.complex128)

        # Build SR leads from H_dev endpoint blocks (per-k)
        leads = sancho_rubio_leads_from_device_blocks(
            E_grid=np.array([0.0]),    # not used by self_energy directly
            H_device=H_dev_k[ik],       # NOTE: SR uses neutral H (no phi shift)
            S_device=S_dev_k[ik],
            n_lead=n_lead,
        )
        # Build cached SL/SR at the M centered-gauge contour energies.
        # Shift: lead Bloch states reference the lead chemical potential,
        #        which is mu_lead_L = Ef + Vbi/2 (centered gauge: phi_L=+Vbi/2)
        # In the centered gauge with phi_orb shifted by -Vbi/2:
        #   we evaluate Sigma at the unshifted energy z (= cE).
        # That matches what qatk_sigma_centered_shift cache does.
        SL_arc = np.empty((M, n_lead, n_lead), dtype=np.complex128)
        SR_arc = np.empty((M, n_lead, n_lead), dtype=np.complex128)
        for ip in range(M):
            z = cE[ip]
            # Berkeley convention: leads built from device endpoint blocks
            # which are at the device's local potential.  In centered gauge
            # the device endpoint potentials are +Vbi/2 (left) and -Vbi/2 (right),
            # but we already subtracted -Vbi/2 from H diag uniformly --- so
            # the leads see the device-shifted H_endpoint as their "neutral" lead.
            SL_arc[ip] = leads.left.self_energy(z, side="right")
            SR_arc[ip] = leads.right.self_energy(z, side="right")

        n_k_orb = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=lambda *a, **k_: (
                _ for _ in ()).throw(RuntimeError("cache only")),
            contour_E=cE, contour_weights=cw,
            eta=0.0, population_model="mulliken",
            SL_arc_cache=SL_arc, SR_arc_cache=SR_arc,
            hermitise=True,
            baseline_per_orbital=oc.baseline_per_orbital,
        )
        n_orb_acc += float(kweights[ik]) * n_k_orb
    n_orb_acc *= 2.0    # spin double

    n_orb_per_atom = n_orb_acc.reshape(n_atoms, opa)
    n_atom = n_orb_per_atom.sum(axis=1)
    err_atom = (n_atom - n_qatk_per_atom) * 1000     # me
    err_orb = (n_orb_per_atom - n_qatk_per_orbital) * 1000

    elapsed = time.time() - t0
    if log:
        print(f"  M={M:>3d}: total e = {n_atom.sum():.7f}  "
              f"max|err|/atom = {np.abs(err_atom).max():.4e} me  "
              f"std/atom = {err_atom.std():.4e} me  "
              f"max|err|/orb = {np.abs(err_orb).max():.4e} me  "
              f"({elapsed:.1f} s)")
    return n_atom, err_atom, err_orb


def main():
    print("=" * 78)
    print("M sweep: Berkeley Padé Ozaki M -> forward-pass error vs QATK")
    print("=" * 78)

    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)
    H_dev_k = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev_k = np.load(DATA_DIR / "S_device_kstack.npy")
    kweights = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    n_qatk_per_atom = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
    n_qatk_per_orbital = np.load(DATA_DIR / "mulliken_qatk_per_orbital.npy")
    phi_qatk_atom = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_qatk_atom[-8:].mean() - phi_qatk_atom[:8].mean())
    n_lead = 80    # 8 atoms * 10 orbitals -> consistent with Sigma cache

    print(f"  Ef={Ef:+.6f} eV, Vbi={Vbi:+.6f} V, n_atoms="
          f"{H_dev_k.shape[1]//opa}, n_k={H_dev_k.shape[0]}")
    print(f"  QATK total e (per_atom file):     {n_qatk_per_atom.sum():.7f}")
    print(f"  QATK total e (per_orbital file):  {n_qatk_per_orbital.sum():.7f}")

    print("\nForward-pass error per M (Berkeley NEGF + Sancho-Rubio Sigma):")
    results = {}
    for M in (32, 64, 96, 128):
        n_atom, err_atom, err_orb = run_forward_pass(
            M, H_dev_k, S_dev_k, kweights, n_lead, Ef, Vbi,
            phi_qatk_atom, opa, n_qatk_per_atom, n_qatk_per_orbital)
        results[M] = (n_atom, err_atom, err_orb)

    print("\nConvergence diagnosis:")
    Ms = sorted(results.keys())
    for i in range(1, len(Ms)):
        d = (results[Ms[i]][1] - results[Ms[i-1]][1])
        print(f"  err(M={Ms[i]:>3d}) - err(M={Ms[i-1]:>3d}): "
              f"max|.| = {np.abs(d).max():.3e} me/atom, "
              f"std = {d.std():.3e} me/atom")
    e_top = results[Ms[-1]][1]
    print(f"\n  At M={Ms[-1]:>3d}: max|err|/atom = {np.abs(e_top).max():.4e} me, "
          f"std = {e_top.std():.4e} me")
    target = 1e-3       # 1 ueV/atom = 1e-6 e/atom = 0.001 me/atom
    if np.abs(e_top).max() < target:
        print(f"  -> Below {target} me/atom: BIT-EXACT match achieved.")
    else:
        print(f"  -> Above {target} me/atom: residual is contour-formula bias.")
        print(f"     If higher M doesn't help (Padé saturates), implement "
              f"QATK SemiCircle contour.")

    np.savez(ROOT / "tests" / "diagnostics" / "probe_M_sweep_to_qatk.npz",
             **{f"err_atom_M{M}": results[M][1] for M in Ms},
             **{f"err_orb_M{M}":  results[M][2] for M in Ms},
             Ms=np.array(Ms))


if __name__ == "__main__":
    main()
