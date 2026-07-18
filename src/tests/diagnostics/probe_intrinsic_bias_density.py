"""Milestone C, step 1: finite-bias intrinsic density n(z) vs QATK.

The first NON-trivial target: at -0.25 V the intrinsic device has a real phi(z)
ramp (0 -> -0.248 V) and a small but nonzero n(z) response (QATK Mulliken
4.0 +/- 4e-4). We reproduce n(z) at FIXED phi (QATK's converged potential) with
Berkeley's nonequilibrium density -- the Brandbyge/TranSIESTA split
``D = D_eq(contour up to mu_ref) + Delta D_real(bias window)`` via
``negf_density_si_contour`` with mu_L != mu_R.

We use QATK's self-consistent H (H_device_kstack_DM, which already carries the
phi ramp), so phi_orb=0 and the Sancho-Rubio leads built from its endpoints are
already at the shifted lead potentials (energy_shift_L/R=0). Berkeley's own
Sancho-Rubio Sigma is used -- fully internal, no QATK Sigma (so the finite-bias
export-reference issue does not arise). Density-only, no Poisson -> runs in the
fast kwant env.

Run (kwant env -- fast BLAS; density-only needs no dolfinx):
    ~/miniforge3/envs/kwant/bin/python tests/diagnostics/probe_intrinsic_bias_density.py [DATA_DIR]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_THREADS = os.environ.get("THREADS", "16")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)

import numpy as np

_SRC = Path(__file__).resolve().parents[2]
for p in (_SRC, _SRC / "negf"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from energy_integration import OzakiContour                          # noqa: E402
from lead_self_energy import (SanchoRubioLead,                        # noqa: E402
                              sancho_rubio_leads_from_device_blocks)
from negf_si import (upper_arc_equilibrium_population_recursive,      # noqa: E402
                     negf_density_si)
from negf_functions import KT                                        # noqa: E402

# V=0 intrinsic device (uniform bulk) supplies CLEAN lead blocks: the biased H
# ramps the potential all the way to the terminal PL (no flat electrode
# extension), so leads sliced from its edges carry the field and give a large
# terminal artifact. Instead we build leads from the uniform V=0 bulk blocks,
# rigidly shifted to each terminal's potential.
V0DIR = _SRC / "tests" / "diagnostics" / "intrinsic_qatk"


class _LeadPair:
    __slots__ = ("left", "right")


def _uniform_shifted_leads(Hv_k, Sv_k, shiftL, shiftR):
    base = sancho_rubio_leads_from_device_blocks(np.zeros(1), Hv_k, Sv_k, PL)

    def _shift(lead, d):
        I = np.eye(PL)
        return SanchoRubioLead(H00=lead.H00 + d * I, H01=lead.H01,
                               H10=lead.H10, S00=lead.S00, S01=lead.S01,
                               S10=lead.S10, eta=1e-6)
    lp = _LeadPair()
    lp.left = _shift(base.left, shiftL)
    lp.right = _shift(base.right, shiftR)
    return lp

DEFAULT = _SRC / "scripts" / "DFT_data" / "TB_pn_junction_0_Vbias_n0p2500V"
ORBS_PER_ATOM = 10
PL = 80
N_POLES = 64
ETA = 1.0e-3          # real-axis broadening for the nonequilibrium window
WIN_MARGIN = 0.15     # eV padding around the bias window for Delta D_real


def _load(d: Path):
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    if pos:
        d = Path(pos[0])
    H = np.load(d / "H_device_kstack_DM.npy").astype(np.complex128)
    S = np.load(d / "S_device_kstack_DM.npy").astype(np.complex128)
    kw = np.load(d / "kweights_xy.npy").astype(float); kw /= kw.sum()
    meta = json.loads((d / "metadata.json").read_text())
    mu_L = float(meta["fermi_level_left_eV"])
    mu_R = float(meta["fermi_level_right_eV"])
    mq = np.load(d / "mulliken_qatk_per_atom.npy")
    return d, H, S, kw, mu_L, mu_R, mq


def biased_density(d: Path):
    d, H_k, S_k, kw, mu_L, mu_R, mq = _load(d)
    nk, norb, _ = H_k.shape
    n_atoms = norb // ORBS_PER_ATOM
    mu_ref = min(mu_L, mu_R)

    # OZAKI equilibrium contour (NOT semicircle) up to mu_ref, per Milestone A.
    oc = OzakiContour(mu=mu_ref, kT=KT, n_poles=N_POLES)
    cE, cw = oc.points_and_weights()
    baseline = float(oc.baseline_per_orbital)
    # Nonequilibrium real-axis window covering [mu_R, mu_L] (narrow -> the only
    # part done on the real axis; the equilibrium sea stays on the Ozaki contour).
    lo, hi = min(mu_L, mu_R), max(mu_L, mu_R)
    n_win = 400
    E_win = np.linspace(lo - WIN_MARGIN, hi + WIN_MARGIN, n_win)

    # Uniform bulk lead blocks from the V=0 intrinsic device (no ramp), shifted
    # to each terminal's potential (onsite diff biased-vs-V0, k-averaged).
    Hv = np.load(V0DIR / "H_device_kstack_DM.npy").astype(np.complex128)
    Sv = np.load(V0DIR / "S_device_kstack_DM.npy").astype(np.complex128)
    d0 = np.zeros(norb); dv = np.zeros(norb)
    for ik in range(nk):
        d0 += kw[ik] * np.real(np.diag(H_k[ik]))
        dv += kw[ik] * np.real(np.diag(Hv[ik]))
    shiftL = float(d0[:PL].mean() - dv[:PL].mean())
    shiftR = float(d0[-PL:].mean() - dv[-PL:].mean())
    print(f"  lead onsite shifts: L={shiftL:+.4f}  R={shiftR:+.4f} eV")

    n_eq_orb = np.zeros(norb)
    dn_orb = np.zeros(norb)
    for ik in range(nk):
        H, S = H_k[ik], S_k[ik]
        # CLEAN leads: uniform V=0 bulk blocks shifted to the terminal potentials
        # (device edges carry the field ramp -> terminal artifact; see docstring).
        leadsC = _uniform_shifted_leads(Hv[ik], Sv[ik], shiftL, shiftR)
        eqSL = np.stack([leadsC.left.self_energy(z, side="right") for z in cE])
        eqSR = np.stack([leadsC.right.self_energy(z, side="right") for z in cE])
        # (1) OZAKI equilibrium occupied density at mu_ref (Milestone-A path).
        n_eq_k = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=lambda *a, **kw: (_ for _ in ()).throw(
                RuntimeError("cache only")),
            contour_E=cE, contour_weights=cw, eta=0.0,
            population_model="mulliken",
            SL_arc_cache=eqSL, SR_arc_cache=eqSR, hermitise=True,
            baseline_per_orbital=baseline)
        # (2) Nonequilibrium real-axis correction over [mu_R, mu_L] vs mu_ref
        # (same clean uniform-shifted leads).
        nqSL = np.stack([leadsC.left.self_energy(e + 1j * ETA, side="right")
                         for e in E_win])
        nqSR = np.stack([leadsC.right.self_energy(e + 1j * ETA, side="right")
                         for e in E_win])
        dn_k, _, _, _ = negf_density_si(
            np.zeros(norb), mu_L, mu_R, nqSL, nqSR, H, S, E_win, ETA,
            n_workers=8, verbose=False, population_model="mulliken",
            density_mode="delta_reference", mu_ref=mu_ref)
        n_eq_orb += kw[ik] * n_eq_k
        dn_orb += kw[ik] * dn_k
        print(f"  k {ik+1}/{nk}")
    n_eq_atom = 2.0 * n_eq_orb.reshape(n_atoms, ORBS_PER_ATOM).sum(axis=1)
    dn_atom = 2.0 * dn_orb.reshape(n_atoms, ORBS_PER_ATOM).sum(axis=1)
    n_atom_raw = n_eq_atom + dn_atom

    # Electrode-extension constraint: the terminal principal layer IS the bulk
    # electrode in QATK's device construction (extension length ~1 PL from
    # metadata), so its density is the bulk-electrode value, not the open-device
    # surface response. Graft the interior-bulk density onto the extension PL
    # atoms at each end (see the doped-n(z) equivalent-bulk-boundary analysis).
    z = np.load(d / "central_coords_angstrom.npy")[:, 2]
    order = np.argsort(z)
    meta = json.loads((d / "metadata.json").read_text())
    ext_len = float(np.mean(meta.get("equivalent_electrode_lengths_angstrom",
                                     [10.86, 10.86])))
    spacing = float(np.median(np.diff(np.sort(z))))
    n_ext = max(1, int(round(ext_len / spacing)))          # ~8 atoms = 1 PL
    interior = order[n_ext:-n_ext]
    bulk_val = float(np.median(n_atom_raw[interior]))
    n_atom = n_atom_raw.copy()
    n_atom[order[:n_ext]] = bulk_val
    n_atom[order[-n_ext:]] = bulk_val
    print(f"  extension graft: n_ext={n_ext} atoms/side, bulk_val={bulk_val:.5f} e")
    np.save(d / "berk_n_atom_bias.npy", n_atom)
    np.save(d / "berk_neq_atom_bias.npy", n_eq_atom)
    np.save(d / "berk_dn_atom_bias.npy", dn_atom)
    print(f"  nonequilibrium bias correction: max {np.abs(dn_atom).max()*1e3:.3f} me/atom")
    # spatial profile of the discrepancy (Berkeley - QATK), by z
    z = np.load(d / "central_coords_angstrom.npy")[:, 2]
    order = np.argsort(z)
    err = (n_atom - mq) * 1e3
    print("  z-profile of (Berkeley-QATK), me/atom [every 6th atom by z, + ends]:")
    idx = list(order[:3]) + list(order[3::6]) + list(order[-3:])
    seen = set()
    for i in idx:
        if i in seen:
            continue
        seen.add(i)
        print(f"    z={z[i]:7.2f}  err={err[i]:+7.3f}  n_eq-4={ (n_eq_atom[i]-4)*1e3:+7.3f}  "
              f"dn={dn_atom[i]*1e3:+6.3f}  qatk-4={(mq[i]-4)*1e3:+6.3f}")
    return d, n_atom, mu_L, mu_R, mq


def main():
    d, n_atom, mu_L, mu_R, mq = biased_density(DEFAULT)
    print(f"dataset: {d.name}   mu_L={mu_L:.4f} mu_R={mu_R:.4f} "
          f"(V={mu_L - mu_R:+.3f})")
    print(f"  Berkeley n total = {n_atom.sum():.4f} e   "
          f"range [{n_atom.min():.4f}, {n_atom.max():.4f}]")
    print(f"  QATK Mulliken   = {mq.sum():.4f} e   "
          f"range [{mq.min():.4f}, {mq.max():.4f}]")
    dn = (n_atom - mq) * 1e3
    print(f"  n(z) vs QATK: max|dn|={np.max(np.abs(dn)):.4f} me  "
          f"rms={np.sqrt(np.mean(dn**2)):.4f} me  "
          f"ends L={dn[0]:+.3f} R={dn[-1]:+.3f} me")


if __name__ == "__main__":
    main()
