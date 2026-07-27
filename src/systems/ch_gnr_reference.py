"""QuantumATK yardsticks for the CH-GNR run, plus the report formatting.

NOTHING here feeds the SCF.  It exists so that the comparison logic lives in exactly
one place and cannot leak into `core/` or into `CHGNR`.

THE φ REFERENCE IS `phi_exact`, NEVER `phi_qatk_atom` (memory
`phi-exact-is-the-only-valid-reference`).  phi_exact is defined by the SCC-DFTB
identity that holds to ~1e-14 eV at every exported bias,

    H_qatk(V) == H_neutral - dftb_perturb(H_neutral, phi_exact(V), S, opa)

so it is the potential the loop must reproduce.  `phi_qatk_atom*.npy` is the
point-sampled grid potential and sits ~49 mV away BY CONSTRUCTION; scoring against it
is what once disabled the orbital-resolved Hartree for several sessions.
"""
import numpy as np

# Landauer gives I = G0 int T (f_L - f_R) dE with our mu convention; QATK's
# electrode_voltages = [0, V] reports the opposite overall sign (bias-independent,
# pinned to 0.4% by the frozen-H check).  Multiply to overlay on QATK's I(V).
QATK_CURRENT_SIGN = -1.0


def bias_tag(v):
    """File tag for a bias, matching scripts/qatk/qatk_ch_gnr_bias_density.py."""
    return "{:+.4f}".format(v).replace(".", "p").replace("+", "p").replace("-", "m")


class CHGNRReference:
    """QATK reference data for one doped export directory."""

    def __init__(self, system):
        self.sys = system
        self.dir = system.dir
        self.neutral_dir = system.neutral_dir
        self.n_eq = system.dev["n_ref"]
        self.phi_qatk_eq = system.dev["phi_qatk_at"]
        f = self.dir / "qatk_iv.npz"
        self.iv = np.load(f) if f.exists() else None

    # ------------------------------------------------------------------ density
    def n(self, V):
        """QATK Mulliken at bias V, or the equilibrium one if that bias wasn't
        exported.  Returns (n, label)."""
        if abs(V) < 1e-12:
            return self.n_eq, "eq"
        f = self.dir / f"mulliken_qatk_Vbias_{bias_tag(round(V, 4))}.npy"
        return (np.load(f), "bias") if f.exists() else (self.n_eq, "eq")

    def phi_qatk(self, V):
        if abs(V) < 1e-12:
            return self.phi_qatk_eq
        f = self.dir / f"phi_qatk_atom_Vbias_{bias_tag(round(V, 4))}.npy"
        return np.load(f) if f.exists() else None

    # -------------------------------------------------------------------- phi
    def phi_exact(self, V):
        """phi_exact(V) = onsite(H_neutral) - onsite(H_qatk(V)), or None where QATK
        exported no bias Hamiltonian (only V = 0, +-0.225, +-0.45 exist)."""
        path = (self.dir / "H_device.npy" if abs(V) < 1e-12
                else self.dir / f"H_qatk_Vbias_{bias_tag(round(V, 4))}.npy")
        if not path.exists():
            return None
        H0 = np.load(self.neutral_dir / "H_device.npy").real
        HV = np.load(path).real
        return self.sys.onsite_shift(H0) - self.sys.onsite_shift(HV)

    # ---------------------------------------------------------------- current
    def current(self, V):
        if self.iv is None:
            return np.nan
        j = int(np.argmin(np.abs(self.iv["V"] - V)))
        return (float(self.iv["I"][j])
                if abs(float(self.iv["V"][j]) - V) < 1e-6 else np.nan)

    def transmission(self, V):
        """QATK T(E) at bias V as (E, T) in OUR ABSOLUTE energy frame, or None.

        ENERGY-FRAME CONVERSION, easy to get wrong.  QATK's `TransmissionSpectrum`
        energies are relative to the AVERAGE electrode Fermi level (stated in
        scripts/qatk/qatk_ch_gnr_transmission.py; its `fermi_eV` field came out nan, so
        the convention is the only source).  With electrode_voltages = [0, V] that
        average is Ef - V/2 here, so QATK's window [-V/2, +V/2] maps onto our
        [Ef - V, Ef].  Plotting QATK's grid as if it were already E - Ef shifts it by
        +V/2 and makes the two plateaus look mutually displaced when they coincide.
        """
        f = self.dir / f"T_qatk_Vbias_{bias_tag(round(V, 4))}.npz"
        if not f.exists():
            return None
        d = np.load(f)
        return d["E"] + (self.sys.Ef - 0.5 * V), d["T"]


# ------------------------------------------------------------------ reporting
def score(result, ref):
    """Compare an SCFResult against the QATK reference.  Returns a dict of scalars.

    Interior metrics exclude `buffer_layers` principal layers per side: those carry the
    electrode boundary-condition floor, not a physics error (memory
    `ch-gnr-terminal-is-bc-not-surface-gf`).  phi is scored DEMEANED -- an overall
    constant is unobservable, since only potential differences enter H.
    """
    V, intr = result.V, result.interior
    out = dict(V=V, converged=result.converged, iters=result.iters,
               dmax=result.dmax, n_tot=float(result.n.sum()),
               v_span=result.v_span, Vbi=result.Vbi)

    n_ref, lbl = ref.n(V)
    dn = (result.n - n_ref) * 1e3
    out.update(n_label=lbl,
               n_rms_interior=float(np.sqrt((dn[intr] ** 2).mean())),
               n_max_interior=float(np.abs(dn[intr]).max()),
               n_rms_terminal=float(np.sqrt((dn[~intr] ** 2).mean())),
               n_rms_all=float(np.sqrt((dn ** 2).mean())))

    pe = ref.phi_exact(V)
    if pe is None:
        out.update(phi_rms_interior=np.nan, phi_raw_interior=np.nan,
                   phi_max_interior=np.nan, phi_exact=None)
    else:
        dp = (result.phi - pe) * 1e3
        di = dp[intr]
        out.update(phi_exact=pe,
                   phi_raw_interior=float(np.sqrt((di ** 2).mean())),
                   phi_rms_interior=float(np.sqrt(((di - di.mean()) ** 2).mean())),
                   phi_max_interior=float(np.abs(di - di.mean()).max()))
    return out


def format_score(s):
    L = [f"  converged={s['converged']} in {s['iters']} iters (|dphi|={s['dmax']:.2e})"
         f"   n_tot={s['n_tot']:.4f}   v_span={s['v_span']:.4f} V"
         f" (Vbi {s['Vbi']:.4f} + V {s['V']:+.3f})",
         f"  n(z) vs QATK ({s['n_label']})  INTERIOR rms={s['n_rms_interior']:.3f} me"
         f" max={s['n_max_interior']:.3f}  | terminal {s['n_rms_terminal']:.3f}"
         f"  | all {s['n_rms_all']:.3f}"]
    if s["phi_exact"] is None:
        L.append("  phi vs phi_EXACT: no QATK bias H exported at this V (skipped)")
    else:
        L.append(f"  phi vs phi_EXACT INTERIOR raw rms={s['phi_raw_interior']:.2f} mV"
                 f"  demeaned={s['phi_rms_interior']:.2f} mV"
                 f"  max={s['phi_max_interior']:.2f}")
    return "\n".join(L)


def summary_table(rows):
    """rows: list of dicts with V, converged, iters, n_rms_interior,
    phi_rms_interior, I, I_qatk, ratio."""
    L = ["=== FROM-SCRATCH summary (QATK used only as a yardstick) ===",
         f"{'V':>8} {'conv':>5} {'its':>4} {'n int (me)':>11} {'phi int (mV)':>13} "
         f"{'I (A)':>13} {'QATK (A)':>13} {'ratio':>8}"]
    for r in rows:
        L.append(f"{r['V']:+8.3f} {str(bool(r['converged'])):>5} {r['iters']:4d} "
                 f"{r['n_rms_interior']:11.3f} {r['phi_rms_interior']:13.2f} "
                 f"{r['I']:+13.4e} {r['I_qatk']:+13.4e} {r['ratio']:8.4f}")
    return "\n".join(L)
