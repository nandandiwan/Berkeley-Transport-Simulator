"""Transport-ladder rungs 2-4: finite-bias T(E), I(V), and device DOS vs QATK.

Rung 1 (zero-bias transmission) is validated in ``probe_pn_transmission.py``
(commit 9a93e99): Caroli T(E) from QATK's own converged ``H_device_kstack`` +
exported REAL-AXIS ``Sigma_{L,R}_kstack`` matches QATK. This script climbs the
next three rungs, all still decoupled from Poisson/SCF (QATK's H and real-axis
Sigma are the inputs):

  2. FINITE-BIAS T(E): the same Caroli machinery on each of the 8 bias datasets
     ``TB_pn_junction_2e19_Vbias_*`` (V = -1.0 .. +0.5), vs QATK
     ``transmission_T_total``.

     *** IMPORTANT (found session 11) ***  The exported ``H_device_kstack`` is
     BYTE-IDENTICAL across every bias dataset (max|H(V)-H(0)|=0): the applied
     source-drain bias never entered the exported device Hamiltonian -- only the
     lead self-energies and QATK's own T(E) carry it. Using the exported H raw,
     Berkeley's finite-bias flux is frozen at the V=0 value (~9.4) and misses the
     reverse-bias conduction channel (e.g. at V=-1, QATK opens T~0.75 in
     [0.64,1.03] eV, Berkeley gives ~1e-15). The fix is to fold QATK's exported
     self-consistent potential ``phi_qatk_atom_V`` (relative to the V=0 dataset)
     back into the onsite H: since the basis is ORTHOGONAL (S=I) the onsite
     convention is H_ii = base - phi(z_a), so the applied-bias correction is a
     diagonal shift  -[phi_bias - phi_0] per orbital.

     What the injection DOES fix: the band-INTEGRAL flux, at every bias, to
     ~2-5% (e.g. V=-1: 9.39 -> 20.88 vs QATK 21.38, ratio 1.02). This flux is
     dominated by the deep valence/conduction bands, so it is robust.
     What it does NOT fix: the near-Fermi conduction channel that carries the
     current. At forward bias (V<0 here) QATK opens T~0.75 across [0.64,1.03] eV,
     but the phi-injected Berkeley T there stays ~1e-22 (see rung 3), and the
     point-wise corr drops to ~0.65 at V=-1. A RIGID onsite phi-shift into the
     frozen H is not enough to reproduce the finite-bias transmission SPECTRUM
     near the barrier top -- that requires the true bias-converged device
     Hamiltonian (full NEGF-Poisson self-consistency, not a rigid shift).
     CONCLUSION: the NEGF transmission CORE is validated (exact at V=0, flux to
     few-% under bias); the finite-bias current-carrying spectrum is gated on the
     self-consistent bias solution -- the same hard core as n(z).

  3. CURRENT I(V): Landauer  I = (e^2/h) * INT T_ss(E) [f(E,mu_L) - f(E,mu_R)] dE
     with mu_L/mu_R from metadata (mu_R = mu_L - V) and KT at 300 K. QATK did NOT
     export current (has_current=False), so I(V) is computed from Berkeley-T (with
     phi injection) and, identically, from QATK-T. The current samples a narrow
     thermally-activated window at the barrier top and is EXPONENTIALLY sensitive
     to the potential profile: for this junction QATK's forward current at V=-1 is
     -7.1e-6 A, but Berkeley (frozen H + rigid phi) gives ~-3e-10 A -- it lacks the
     forward conduction channel (rung 2). So I(V) is NOT validated here; it is the
     endpoint that needs the self-consistent bias H. This is exactly why current /
     n(z) is "the hardest thing to match" -- a few-% flux/potential error becomes
     orders of magnitude in the thermally-activated current.

  4. DEVICE DOS(E):  DOS(E) = -(1/pi) sum_k kw * Im Tr[G^R(E) S],  G^R = A^{-1},
     A = (E+i eta) S - H - Sigma_L - Sigma_R. Compared to QATK ``DOS_total``
     interpolated onto the 401-pt transmission/Sigma grid (QATK's DOS grid is a
     different 801-pt window; only the overlap is comparable). Spin/normalization
     convention pinned empirically, as SPIN=2 was for transmission.

Run (kwant numpy env):
    ~/miniforge3/envs/kwant/bin/python tests/diagnostics/probe_pn_transport_ladder.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from probe_pn_transmission import berkeley_transmission, SPIN, ETA

_SRC = Path(__file__).resolve().parents[2]
_DATA_ROOT = _SRC / "data"

# 300 K electron temperature (QATK default; matches negf_functions.T_KELVIN=300).
KB_EV = 8.617333262e-5          # eV / K
KT = KB_EV * 300.0              # eV
E_CHARGE = 1.602176634e-19      # C
HBAR = 1.054571817e-34          # J s
H_PLANCK = 2.0 * np.pi * HBAR   # J s
# I = (e^2/h) INT T_ss [fL-fR] dE(J); with dE in eV -> extra factor e:  e^2/h [A/V].
G_QUANTUM = E_CHARGE ** 2 / H_PLANCK   # A per (spin-summed T * eV)  == 1/25812.8 S

# Bias sweep, ascending in V. Each dir name encodes V (p=+, n=-, 'p'=decimal point).
BIASES = [
    "n1p0000V", "n0p5000V", "n0p2500V", "n0p1000V",
    "p0p0000V", "p0p1000V", "p0p2500V", "p0p5000V",
]

_TRAP = getattr(np, "trapezoid", getattr(np, "trapz", None))


def _dataset(bias_tag: str) -> Path:
    return _DATA_ROOT / f"TB_pn_junction_2e19_Vbias_{bias_tag}"


def _meta(data_dir: Path) -> dict:
    return json.loads((data_dir / "metadata.json").read_text())


def _fermi(E, mu):
    return 1.0 / (1.0 + np.exp(np.clip((E - mu) / KT, -200, 200)))


def _band_mask_from_gap(E, Tq, thresh_frac=1e-3):
    """Band (conducting) mask: energies where QATK T exceeds a small fraction of
    its peak. Robust to the bias-shifted energy grids (the hardcoded -0.6/0.7 cut
    in probe_pn_transmission.main only holds at zero bias)."""
    return Tq > thresh_frac * Tq.max()


# --------------------------------------------------------------------------- #
# Bias-potential injection: the exported H_device_kstack omits the applied
# source-drain band-bending (identical for every bias), so we add QATK's own
# self-consistent phi back into the onsite H. Orthogonal basis (S=I) => the
# onsite convention is H_ii = base - phi(z_a); the applied-bias part relative to
# the V=0 dataset is a diagonal shift -[phi_bias - phi_0] per orbital.
# --------------------------------------------------------------------------- #
_PHI0 = None  # cached V=0 reference potential (per atom)


def _phi0_reference():
    global _PHI0
    if _PHI0 is None:
        _PHI0 = np.load(_dataset("p0p0000V") / "phi_qatk_atom_V.npy")
    return _PHI0


def bias_onsite_shift(data_dir: Path) -> np.ndarray:
    """Diagonal onsite shift (eV, length norb) that injects the applied-bias
    potential drop into H: -[phi_bias(atom) - phi_0(atom)] repeated per orbital.
    Returns zeros at V=0."""
    meta = _meta(data_dir)
    opa = int(meta["orbs_per_atom"])
    phi_b = np.load(data_dir / "phi_qatk_atom_V.npy")
    dphi = phi_b - _phi0_reference()
    return np.repeat(-dphi, opa)


def has_scf_hamiltonian(data_dir: Path) -> bool:
    """True if QATK's self-consistent (Hartree+bias) device H is present."""
    return (data_dir / "H_device_kstack_DM.npy").exists()


def berkeley_transmission_biased(data_dir: Path, energies, eta: float = ETA,
                                 inject_phi: bool = True):
    """Caroli T(E) at finite bias.

    Prefers QATK's self-consistent ``H_device_kstack_DM`` (Hartree + applied
    bias baked in by the SCF) when present -- then NO phi-injection is needed.
    Falls back to the BARE ``H_device_kstack`` + rigid ``bias_onsite_shift``
    (the pre-SCF-H path; recovers deep-band flux but not the near-Fermi
    channel). Returns (E[energies], SPIN*T)."""
    use_scf = has_scf_hamiltonian(data_dir)
    H = np.load(data_dir / ("H_device_kstack_DM.npy" if use_scf
                            else "H_device_kstack.npy")).copy()
    S = np.load(data_dir / ("S_device_kstack_DM.npy" if use_scf
                            else "S_device_kstack.npy"))
    SL = np.load(data_dir / "Sigma_L_kstack.npy")
    SR = np.load(data_dir / "Sigma_R_kstack.npy")
    E = np.load(data_dir / "transmission_E_eV.npy")
    kw = np.load(data_dir / "kweights_xy.npy").astype(float); kw /= kw.sum()
    nk, norb, _ = H.shape
    if inject_phi and not use_scf:
        shift = bias_onsite_shift(data_dir)          # (norb,)
        H = H + shift[None, :, None] * np.eye(norb)[None, :, :]
    nl = SL.shape[2]
    Lsl, Rsl = slice(0, nl), slice(norb - nl, norb)
    Bcols = np.zeros((norb, nl), dtype=np.complex128)
    Bcols[Rsl, :] = np.eye(nl)

    def T_at(ie):
        Tk = 0.0
        for ik in range(nk):
            A = (E[ie] + 1j * eta) * S[ik] - H[ik]
            A[Lsl, Lsl] -= SL[ik, ie]
            A[Rsl, Rsl] -= SR[ik, ie]
            G_LR = np.linalg.solve(A, Bcols)[Lsl, :]
            gL, gR = SL[ik, ie], SR[ik, ie]
            GamL = 1j * (gL - gL.conj().T)
            GamR = 1j * (gR - gR.conj().T)
            Tk += kw[ik] * np.real(np.trace(GamL @ G_LR @ GamR @ G_LR.conj().T))
        return SPIN * Tk
    return E[list(energies)], np.array([T_at(ie) for ie in energies])


# --------------------------------------------------------------------------- #
# Rung 2 + 3: finite-bias transmission and current
# --------------------------------------------------------------------------- #
def transmission_and_current(step: int = 4):
    rows = []
    for tag in BIASES:
        data_dir = _dataset(tag)
        meta = _meta(data_dir)
        V = float(meta["source_drain_voltage_V"])
        mu_L = float(meta["fermi_level_left_eV"])
        mu_R = float(meta["fermi_level_right_eV"])

        E_all = np.load(data_dir / "transmission_E_eV.npy")
        Tq_all = np.load(data_dir / "transmission_T_total.npy")
        ie = np.arange(0, E_all.size, step)
        E, Tb = berkeley_transmission_biased(data_dir, energies=ie)
        Tq = Tq_all[ie]

        band = _band_mask_from_gap(E, Tq)
        gap = ~band
        flux_b = _TRAP(Tb[band], E[band])
        flux_q = _TRAP(Tq[band], E[band])
        a = Tb - Tb.mean(); b = Tq - Tq.mean()
        corr = float((a @ b) / np.sqrt((a @ a) * (b @ b)))

        # Landauer current from each T on the SAME Fermi window.
        fwin = _fermi(E, mu_L) - _fermi(E, mu_R)
        I_b = G_QUANTUM * _TRAP(Tb * fwin, E)
        I_q = G_QUANTUM * _TRAP(Tq * fwin, E)

        rows.append(dict(tag=tag, V=V, mu_L=mu_L, mu_R=mu_R,
                         gap_b=float(Tb[gap].max()), gap_q=float(Tq[gap].max()),
                         flux_b=float(flux_b), flux_q=float(flux_q),
                         flux_ratio=float(flux_q / flux_b) if flux_b else np.nan,
                         corr=corr, I_b=float(I_b), I_q=float(I_q)))
    return rows


def _print_transmission(rows):
    src = ("SCF H_device_kstack_DM (Hartree+bias)"
           if has_scf_hamiltonian(_dataset("p0p0000V"))
           else "bare H + rigid phi-injection")
    print("=" * 78)
    print("RUNG 2  finite-bias transmission T(E) vs QATK  (spin factor "
          f"{SPIN:g}, eta={ETA} eV)")
    print(f"        H source: {src}")
    print("=" * 78)
    print(f"  {'V(V)':>7} {'gap_berk':>10} {'gap_qatk':>10} "
          f"{'flux_berk':>9} {'flux_q':>8} {'q/berk':>6} {'corr':>6}")
    for r in rows:
        print(f"  {r['V']:>+7.4f} {r['gap_b']:>10.1e} {r['gap_q']:>10.1e} "
              f"{r['flux_b']:>9.3f} {r['flux_q']:>8.3f} "
              f"{r['flux_ratio']:>6.3f} {r['corr']:>6.3f}")
    print("  (flux_berk already spin-summed; q/berk ~= 1 => band-INTEGRAL flux "
          "matches at every bias.")
    if has_scf_hamiltonian(_dataset("p0p0000V")):
        print("   Using the SCF H: if corr is now high at forward bias (V<0) too, "
              "the near-Fermi")
        print("   conduction channel is recovered and the transport core is "
              "validated at bias.")
    else:
        print("   NOTE: at forward bias (V<0) the corr drops (~0.65 at V=-1): "
              "the near-Fermi")
        print("   conduction channel is NOT recovered by the rigid phi-shift -- "
              "the flux match is")
        print("   integral-level, driven by the deep bands. See rung 3. (Re-run "
              "QATK with the")
        print("   H_device_kstack_DM export to test the SCF H.)")


def _print_current(rows):
    print("=" * 78)
    print("RUNG 3  current I(V)  =  (e^2/h) INT T_ss(E)[f_L - f_R] dE   "
          "(QATK exported no current; Berkeley-T vs QATK-T on identical window)")
    print("=" * 78)
    print("  NOT validated: current samples the barrier-top window and is "
          "exponentially sensitive")
    print("  to the potential; frozen-H + rigid-phi lacks the forward channel "
          "(see rung 2). QATK-T")
    print("  column is the reference the self-consistent bias solve must "
          "reproduce.")
    print(f"  {'V(V)':>7} {'I_berk(A)':>13} {'I_qatk(A)':>13} {'rel.diff':>9}")
    for r in rows:
        rel = abs(r["I_b"] - r["I_q"]) / abs(r["I_q"]) if r["I_q"] else np.nan
        print(f"  {r['V']:>+7.4f} {r['I_b']:>13.4e} {r['I_q']:>13.4e} "
              f"{rel:>9.2%}")
    # PN rectification: compare |I| at +/- same |V|.
    byV = {round(r["V"], 4): r["I_q"] for r in rows}
    print("  rectification |I(+V)| / |I(-V)| (QATK-T):")
    for v in (0.1, 0.25, 0.5):
        ip, ineg = byV.get(v), byV.get(-v)
        if ip is not None and ineg is not None and ineg != 0:
            print(f"    |V|={v:>4}:  {abs(ip)/abs(ineg):>7.3f}")


# --------------------------------------------------------------------------- #
# Rung 4: device DOS
# --------------------------------------------------------------------------- #
def berkeley_dos(data_dir: Path, energies, eta: float = ETA):
    """DOS(E) = -(1/pi) sum_k kw Im Tr[G^R S],  G^R = [(E+i eta)S - H - SL - SR]^-1.

    Tr[G^R S] = Tr[A^{-1} S]; computed with one solve(A, S) per (k,E)."""
    use_scf = has_scf_hamiltonian(data_dir)
    H = np.load(data_dir / ("H_device_kstack_DM.npy" if use_scf
                            else "H_device_kstack.npy"))
    S = np.load(data_dir / ("S_device_kstack_DM.npy" if use_scf
                            else "S_device_kstack.npy"))
    SL = np.load(data_dir / "Sigma_L_kstack.npy")
    SR = np.load(data_dir / "Sigma_R_kstack.npy")
    E = np.load(data_dir / "transmission_E_eV.npy")
    kw = np.load(data_dir / "kweights_xy.npy").astype(float); kw /= kw.sum()
    nk, norb, _ = H.shape
    nl = SL.shape[2]
    Lsl, Rsl = slice(0, nl), slice(norb - nl, norb)
    ie_list = list(energies)

    def dos_at(ie):
        acc = 0.0
        for ik in range(nk):
            A = (E[ie] + 1j * eta) * S[ik] - H[ik]
            A[Lsl, Lsl] -= SL[ik, ie]
            A[Rsl, Rsl] -= SR[ik, ie]
            GS = np.linalg.solve(A, S[ik])
            acc += kw[ik] * np.imag(np.trace(GS))
        return -acc / np.pi
    return E[ie_list], np.array([dos_at(ie) for ie in ie_list])


def dos_validation(bias_tag: str = "p0p0000V", step: int = 4):
    data_dir = _dataset(bias_tag)
    E_all = np.load(data_dir / "transmission_E_eV.npy")
    ie = np.arange(0, E_all.size, step)
    E, dos_b = berkeley_dos(data_dir, energies=ie)

    dos_e_q = np.load(data_dir / "DOS_energies_absolute.npy")
    dos_q_all = np.load(data_dir / "DOS_total.npy")
    # Interpolate QATK DOS onto the transmission/Sigma grid (overlap only).
    dos_q = np.interp(E, dos_e_q, dos_q_all, left=np.nan, right=np.nan)
    ok = np.isfinite(dos_q)
    # Empirically pin the overall scale (spin/units); report both raw & scaled.
    scale = float((dos_q[ok] @ dos_b[ok]) / (dos_b[ok] @ dos_b[ok])) if ok.any() else np.nan
    a = dos_b[ok] - dos_b[ok].mean(); b = dos_q[ok] - dos_q[ok].mean()
    corr = float((a @ b) / np.sqrt((a @ a) * (b @ b))) if ok.any() else np.nan
    print("=" * 78)
    print(f"RUNG 4  device DOS(E) vs QATK  (dataset {bias_tag}, eta={ETA} eV)")
    print("=" * 78)
    print(f"  overlap points: {int(ok.sum())}/{E.size}  "
          f"E in [{E[ok].min():.2f}, {E[ok].max():.2f}] eV")
    print(f"  best-fit scale (berk->qatk): {scale:.3f}  "
          f"(spin-2 expected if convention differs by spin)")
    print(f"  shape corr (mean-removed): {corr:.4f}")
    return dict(E=E, dos_b=dos_b, dos_q=dos_q, ok=ok, scale=scale, corr=corr,
                bias_tag=bias_tag)


# --------------------------------------------------------------------------- #
def make_figure(rows, dos):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

    # (a) T(E) overlays for a few biases.
    for tag, color in [("n0p5000V", "tab:blue"), ("p0p0000V", "k"),
                       ("p0p5000V", "tab:red")]:
        d = _dataset(tag)
        E_all = np.load(d / "transmission_E_eV.npy")
        ie = np.arange(0, E_all.size, 4)
        E, Tb = berkeley_transmission_biased(d, energies=ie)
        Tq = np.load(d / "transmission_T_total.npy")[ie]
        V = float(_meta(d)["source_drain_voltage_V"])
        ax[0].plot(E, Tb, color=color, lw=1.4, label=f"berk V={V:+.2f}")
        ax[0].plot(E, Tq, color=color, lw=1.0, ls="--", alpha=0.7)
    ax[0].set_xlabel("E (eV)"); ax[0].set_ylabel("T(E)")
    ax[0].set_title("Transmission: Berkeley (solid) vs QATK (dashed)")
    ax[0].legend(fontsize=8)

    # (b) I-V curve.
    V = [r["V"] for r in rows]
    ax[1].plot(V, [r["I_b"] for r in rows], "o-", label="Berkeley-T")
    ax[1].plot(V, [r["I_q"] for r in rows], "s--", label="QATK-T")
    ax[1].axhline(0, color="0.7", lw=0.8); ax[1].axvline(0, color="0.7", lw=0.8)
    ax[1].set_xlabel("V (V)"); ax[1].set_ylabel("I (A)")
    ax[1].set_title("PN junction I-V (rectification)")
    ax[1].legend(fontsize=8)

    # (c) DOS overlay (scaled).
    ok = dos["ok"]
    ax[2].plot(dos["E"][ok], dos["dos_b"][ok] * dos["scale"], "k-", lw=1.4,
               label=f"berk x{dos['scale']:.2f}")
    ax[2].plot(dos["E"][ok], dos["dos_q"][ok], "r--", lw=1.0, label="QATK")
    ax[2].set_xlabel("E (eV)"); ax[2].set_ylabel("DOS (states/eV)")
    ax[2].set_title(f"Device DOS ({dos['bias_tag']})")
    ax[2].legend(fontsize=8)

    fig.tight_layout()
    out = Path(__file__).resolve().parent / "pn_transport_ladder.png"
    fig.savefig(out, dpi=130)
    print(f"\nfigure -> {out}")


def main(step: int = 4, dos_step: int = 8):
    rows = transmission_and_current(step=step)
    _print_transmission(rows)
    print()
    _print_current(rows)
    print()
    # DOS (V=0) is already validated; the full-matrix solve is the costly rung, so
    # sample it coarser. It does not depend on the phi injection (equilibrium).
    dos = dos_validation("p0p0000V", step=dos_step)
    make_figure(rows, dos)


if __name__ == "__main__":
    main()
