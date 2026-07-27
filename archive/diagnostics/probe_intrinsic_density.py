"""Milestone A of the undoped NEGF-Poisson validation ladder.

Berkeley equilibrium density n(z) for the INTRINSIC (undoped) two-probe at
phi=0, computed with Berkeley's OWN lead self-energy (Sancho-Rubio on the lead
principal-layer blocks -- NO QATK Sigma), compared to QATK's intrinsic Mulliken.

This isolates the density engine: it uses the same OzakiContour + upper-arc
equilibrium population as ``BareHEquilibriumSCF``, but builds Sigma from the
lead blocks so the whole path is Berkeley-internal and in ONE energy reference
(the finite-bias reference issue that blocked the QATK-array transmission
validation does not arise here -- Sigma and H share a frame by construction).

If this matches QATK to the known ~0.07 me/atom intrinsic floor, the density
core is validated for the undoped device and we proceed to (B) equilibrium
Poisson SCF and (C) finite bias.

Run (kwant env):
    ~/miniforge3/envs/kwant/bin/python tests/diagnostics/probe_intrinsic_density.py [DATA_DIR]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Cap BLAS threads BEFORE numpy import: the device RGF over the Ozaki contour
# otherwise lets OpenBLAS grab all 112 cores, oversubscribing and *slowing*
# the run via thread contention (observed ~8200% CPU, much slower wall time).
# 16 threads is plenty for the 1040-orbital solves. Override with THREADS=N.
_THREADS = os.environ.get("THREADS", "16")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)

import numpy as np

_SRC = Path(__file__).resolve().parents[2]
for p in (_SRC, _SRC / "negf"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from energy_integration import OzakiContour                    # noqa: E402
from lead_self_energy import sancho_rubio_leads_from_device_blocks  # noqa: E402
from negf_si import upper_arc_equilibrium_population_recursive  # noqa: E402
from negf_functions import KT                                  # noqa: E402

# Candidate intrinsic datasets, first existing wins (or pass one as argv[1]).
_CANDIDATES = [
    _SRC / "scripts" / "DFT_data" / "TB_pn_junction_0_Vbias_p0p0000V",
    _SRC / "data" / "TB_pn_junction_0_Vbias_p0p0000V",
    _SRC / "tests" / "diagnostics" / "intrinsic_qatk",
]
ORBS_PER_ATOM = 10
PL = 80          # lead principal-layer orbitals (8 atoms x 10); QATK lead = 2 PL
N_POLES = 64


def _pick_data_dir() -> Path:
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    if pos:
        return Path(pos[0])
    for d in _CANDIDATES:
        if d.exists() and any(d.glob("*_kstack*.npy")):
            return d
    raise SystemExit("no intrinsic dataset found; pass one as argv[1]")


def _load_device_H(d: Path):
    """Return (H_k, S_k) preferring the bare TB H; fall back to the SCF H."""
    for hname, sname in (("H_bare_kstack.npy", "S_bare_kstack.npy"),
                         ("H_device_kstack.npy", "S_device_kstack.npy"),
                         ("H_device_kstack_DM.npy", "S_device_kstack_DM.npy")):
        if (d / hname).exists():
            H = np.load(d / hname).astype(np.complex128)
            S = (np.load(d / sname).astype(np.complex128)
                 if (d / sname).exists()
                 else np.repeat(np.eye(H.shape[1])[None], H.shape[0], 0))
            return H, S, hname
    raise SystemExit(f"no device H(k) in {d}")


def _fermi_level(d: Path) -> float:
    # CLI override: --ef=<eV> (intrinsic device Ef=0.5787 eV, from QATK
    # ChemicalPotential / electrode-average on the converged V=0 HDF5).
    for a in sys.argv[1:]:
        if a.startswith("--ef="):
            return float(a.split("=", 1)[1])
    m = d / "metadata.json"
    if m.exists():
        j = json.loads(m.read_text())
        ef = j.get("fermi_level_eV")
        if ef is not None:
            return float(ef)
    raise SystemExit(f"no fermi_level_eV in {d}/metadata.json; pass --ef=<eV>")


def berkeley_intrinsic_density(d: Path):
    H_k, S_k, hsrc = _load_device_H(d)
    kw = np.load(d / "kweights_xy.npy").astype(float); kw /= kw.sum()
    Ef = _fermi_level(d)
    nk, norb, _ = H_k.shape
    n_atoms = norb // ORBS_PER_ATOM

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=N_POLES)
    cE, cw = oc.points_and_weights()
    baseline = float(oc.baseline_per_orbital)   # (1/2)S^-1 arc-at-infinity term

    n_orb = np.zeros(norb)
    for ik in range(nk):
        H = H_k[ik]; S = S_k[ik]
        # Validated lead-block orientation: left lead H01 points INTO the lead
        # (H[n:2n,:n]); a prior inverted version gave the ~0.7/1.5 e boundary
        # artifacts. Both leads embed with side="right" (see the sigma_fn).
        leads = sancho_rubio_leads_from_device_blocks(cE, H, S, PL)
        SL_cache = np.stack([leads.left.self_energy(z, side="right") for z in cE])
        SR_cache = np.stack([leads.right.self_energy(z, side="right") for z in cE])
        n_k = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=lambda *a, **kw: (_ for _ in ()).throw(
                RuntimeError("cache only")),
            contour_E=cE, contour_weights=cw,
            eta=0.0, population_model="mulliken",
            SL_arc_cache=SL_cache, SR_arc_cache=SR_cache, hermitise=True,
            baseline_per_orbital=baseline)
        n_orb += kw[ik] * n_k
    n_atom = 2.0 * n_orb.reshape(n_atoms, ORBS_PER_ATOM).sum(axis=1)  # spin x2
    return n_atom, Ef, hsrc


def main():
    d = _pick_data_dir()
    n_atom, Ef, hsrc = berkeley_intrinsic_density(d)
    print(f"dataset: {d.name}   H source: {hsrc}   Ef={Ef:.4f} eV")
    print(f"  Berkeley n total = {n_atom.sum():.4f} e   "
          f"range [{n_atom.min():.4f}, {n_atom.max():.4f}]")
    mq_path = d / "mulliken_qatk_per_atom.npy"
    if mq_path.exists():
        mq = np.load(mq_path)
        dn = (n_atom - mq) * 1e3
        print(f"  QATK Mulliken total = {mq.sum():.4f} e")
        print(f"  n(z) vs QATK: max|dn|={np.max(np.abs(dn)):.4f} me  "
              f"rms={np.sqrt(np.mean(dn**2)):.4f} me  "
              f"ends L={dn[0]:+.3f} R={dn[-1]:+.3f} me")
        print("  (intrinsic bare-H equilibrium floor is ~0.07 me/atom at contacts)")
    else:
        print("  (no QATK Mulliken reference in this dir)")


if __name__ == "__main__":
    main()
