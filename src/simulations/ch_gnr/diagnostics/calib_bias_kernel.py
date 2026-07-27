"""Which Poisson kernel is CORRECT at finite bias -- judged against phi_exact.

Context / why this exists
-------------------------
The bias loop (`solve_bias_absolute`) runs with `orbital_hartree=False`, i.e. the
broad a_orb=3.0 monopole, because a 2x2 in session 16 measured
    shell 0.42 A -> phi rms 67.9 mV, depletion 25.8 A
    smear 3.0 A  -> phi rms 12.4 mV, depletion 30.8 A   (QATK 31.9 A)
BUT those phi rms were measured against phi_qatk, which is offset from phi_exact by
~49 mV BY CONSTRUCTION.  The quantity the SCF actually needs is phi_exact, defined by
the exact identity
    H(V) == H_neutral - dftb_perturb(H_neutral, phi_exact(V), S, opa)
(verified to 1.4e-14 eV at V=0).  Against phi_exact the same 2x2 flips: the
orbital-resolved shell gives 4.3 mV and the a_orb=3 monopole 55 mV.

So this script:
  1. builds phi_exact at EVERY exported bias from the QATK bias Hamiltonians and
     VERIFIES the dftb_perturb identity there (does the SCC-DFTB form still hold
     under bias?),
  2. pushes QATK's OWN converged bias Mulliken charge through our Poisson with
     several stamps/readbacks, and scores each against phi_exact,
  3. includes the MEASURED QATK atomic/difference radial profile
     (fit_qatk_atomic_profile.py) as a candidate stamp, since QATK's real-space
     source was shown to be per-atom spherical (corr 0.95 from Mulliken alone).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "16")
import sys, json
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SIM = _HERE.parent
_SRC = _SIM.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ch_gnr_equilibrium import (load_device, DeviationPoisson, dftb_perturb,
                                dftb_charge_widths, dopant_ion_per_atom)

D = _SRC / "data" / "TB_ch_gnr_pn_0.004"
D0 = _SRC / "data" / "TB_ch_gnr_pn_0"
BIASES = [("0", None), ("p0p2250", +0.225), ("m0p2250", -0.225),
          ("p0p4500", +0.450), ("m0p4500", -0.450)]

dev = load_device(D)
off, opa, Z, coords = dev["off"], dev["opa"], dev["Z"], dev["coords"]
b = dev["block"]; nb = dev["H"].shape[0] // b
lay = np.array([off[a] // b for a in range(len(opa))])
S = np.real(dev["S"])
dop = dopant_ion_per_atom(dev)
n_neu = np.load(D0 / "mulliken_qatk_per_atom.npy").astype(float)
H0 = np.load(D0 / "H_device.npy").real

J = json.loads((D0 / "huckel_params.json").read_text())


def _ipl(el):
    o = []
    for x in J["elements"][el]["orbitals"]:
        o += [x["ionization_potential_eV"]] * (2 * x["l"] + 1)
    return o


IPC, IPH = _ipl("C"), _ipl("H")
ip = np.concatenate([(IPC if Z[a] == 6 else IPH) for a in range(len(opa))])
va = lambda v: np.array([v[off[a]:off[a + 1]].mean() for a in range(len(opa))])

BUF = 2
interior = (lay >= BUF) & (lay < nb - BUF)
prof = np.load(_HERE / "qatk_edd_profile.npz")
aprof = np.load(_HERE / "qatk_atomic_profile.npz")


def radial_stamps(pois, radf, coords, Z, rcut):
    """Rebuild pois.stamps from a per-species radial profile radf(Z, r) (normalized)."""
    gx, gy, gz = pois.grids
    stamps = []
    for a, (x, y, zc) in enumerate(coords):
        ix = np.where(np.abs(gx - x) < rcut)[0]
        iy = np.where(np.abs(gy - y) < rcut)[0]
        iz = np.where(np.abs(gz - zc) < rcut)[0]
        X, Y, Zc = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
        r = np.sqrt((X - x) ** 2 + (Y - y) ** 2 + (Zc - zc) ** 2)
        g = radf(int(Z[a]), r)
        s = g.sum() * pois.dvol
        if abs(s) < 1e-12:
            raise ValueError("degenerate stamp")
        g = g / s
        stamps.append((ix, iy, iz, g))
    pois.stamps = stamps
    return pois


def make_pois(kind):
    """Return (pois, label). lam_TF=0 -> plain Poisson (open-loop, exact source)."""
    if kind == "mono3.0":
        p = DeviationPoisson(dev["phi_grid"], dev["dsp"], coords, a_orb=3.0,
                             lam_TF=0.0, smear="slater")
        return p, "monopole slater a_orb=3.0 / point"
    if kind == "shell3.2U":
        p = DeviationPoisson(dev["phi_grid"], dev["dsp"], coords, lam_TF=0.0,
                             widths=dftb_charge_widths(dev))
        return p, "DFTB shell tau=3.2U / shell-avg"
    if kind == "shell3.2U_pt":
        p = DeviationPoisson(dev["phi_grid"], dev["dsp"], coords, lam_TF=0.0,
                             widths=dftb_charge_widths(dev))
        p.orbital_resolved = False          # keep shell source, point readback
        return p, "DFTB shell tau=3.2U / point"
    if kind in ("qatk_edd", "qatk_edd_avg", "qatk_atom", "qatk_atom_avg"):
        p = DeviationPoisson(dev["phi_grid"], dev["dsp"], coords, a_orb=3.0,
                             lam_TF=0.0, smear="slater")
        if kind.startswith("qatk_edd"):
            rad, gC, gH = prof["rad"], prof["gC"], prof["gH"]
            tag = "measured QATK edd profile"
        else:
            rad, gC, gH = aprof["rad"], aprof["fC"], aprof["fH"]
            tag = "measured QATK atomic profile"
        # use only the positive core (the fitted negative tail is a fit artefact of
        # the near-degenerate normalisation when sum(dq)~0)
        gC = np.clip(gC, 0, None); gH = np.clip(gH, 0, None)

        def radf(z, r, rad=rad, gC=gC, gH=gH):
            g = gC if z == 6 else gH
            return np.interp(r, rad, g, left=g[0], right=0.0)
        p = radial_stamps(p, radf, coords, Z, rcut=float(rad[-1]))
        p.orbital_resolved = kind.endswith("_avg")
        return p, tag + (" / shell-avg" if kind.endswith("_avg") else " / point")
    raise ValueError(kind)


KINDS = ["mono3.0", "shell3.2U", "shell3.2U_pt", "qatk_edd", "qatk_edd_avg",
         "qatk_atom", "qatk_atom_avg"]

print("=" * 108)
print("STEP 1 -- phi_exact at every bias, and the dftb_perturb identity")
print("=" * 108)
phi_ex, src_all, Vtot_all = {}, {}, {}
for tag, V in BIASES:
    if V is None:
        HV = np.load(D / "H_device.npy").real
        nV = np.load(D / "mulliken_qatk_per_atom.npy").astype(float)
        SV = S
    else:
        HV = np.load(D / f"H_qatk_Vbias_{tag}.npy").real
        nV = np.load(D / f"mulliken_qatk_Vbias_{tag}.npy").astype(float)
        SV = np.load(D / f"S_qatk_Vbias_{tag}.npy").real
    pe = va(np.diag(H0) - ip) - va(np.diag(HV) - ip)
    # identity check: does the SCC-DFTB form reproduce H(V) from H_neutral + phi_exact?
    Hrec = dftb_perturb(H0, pe, S, opa)
    err = np.abs(Hrec - HV).max()
    dS = np.abs(SV - S).max()
    Vt = pe[lay == nb - 1].mean() - pe[lay == 0].mean()
    phi_ex[tag] = pe; Vtot_all[tag] = Vt
    src_all[tag] = (nV - n_neu) - dop
    print(f"  V={str(V):>7s}  V_tot(from phi_exact) = {Vt:+.4f} V   "
          f"max|H_rec - H_qatk| = {err:.3e} eV   max|S(V)-S(0)| = {dS:.1e}   "
          f"sum(src) = {src_all[tag].sum():+.5f} e")

print("\n" + "=" * 108)
print("STEP 2 -- QATK's OWN charge through our Poisson: score each kernel vs phi_exact")
print("         (interior = PL 2..7; 'demeaned' removes a constant offset)")
print("=" * 108)
results = {}
for kind in KINDS:
    pois, label = make_pois(kind)
    row = []
    for tag, V in BIASES:
        pois.prev = np.zeros((pois.nx, pois.ny, pois.nz))
        phi_at, phig = pois.step_abs(src_all[tag], Vtot_all[tag])
        d = (phi_at - phi_ex[tag])[interior] * 1e3
        row.append((np.sqrt((d ** 2).mean()), np.sqrt(((d - d.mean()) ** 2).mean())))
    results[kind] = row
    print(f"\n  {label}")
    print("     " + "".join(f"{('V='+str(v)):>18s}" for _, v in BIASES))
    print("     raw rms (mV) " + "".join(f"{r[0]:>18.2f}" for r in row))
    print("     demeaned     " + "".join(f"{r[1]:>18.2f}" for r in row))

print("\n" + "=" * 108)
print("SUMMARY -- demeaned rms vs phi_exact (mV), lower is better")
print("=" * 108)
print(f"  {'kernel':<44s}" + "".join(f"{('V='+str(v)):>13s}" for _, v in BIASES))
for kind in KINDS:
    _, label = make_pois(kind)
    print(f"  {label:<44s}" + "".join(f"{r[1]:>13.2f}" for r in results[kind]))
np.savez(_HERE / "calib_bias_kernel.npz",
         **{f"phi_exact_{t}": phi_ex[t] for t, _ in BIASES},
         **{f"src_{t}": src_all[t] for t, _ in BIASES},
         **{f"Vtot_{t}": Vtot_all[t] for t, _ in BIASES},
         interior=interior, lay=lay)
print("\ndone")
