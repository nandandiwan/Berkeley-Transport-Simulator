"""Compare converged pn-junction Hamiltonian on-sites to H_bare and phi(z).

For the 2e19 TB pn run, ``H_device_kstack.npy`` is a copy of the bare
semi-empirical TB (no SCF Hartree baked in).  The *effective* Hamiltonian
at QATK's converged phi is

    H_eff = H_bare - phi_orb          (Berkeley / QATK electron-energy gauge)

so the Hartree part of ``H_eff - H_bare`` should track ``-phi(z)``.  Any
residual after subtracting ``-phi`` is a static on-site offset (the
``H_embed`` / charge-slaving piece seen on the intrinsic device).

Loads:
  DFT_data/TB_pn_junction_2e19/H_bare_kstack.npy
  DFT_data/TB_pn_junction_2e19/phi_qatk_atom_V.npy

Optional converged-H overrides (first match wins):
  --h-conv PATH   explicit k-stack with Hartree (e.g. Ozaki H_DM in eV)
  /tmp/qatk_pn_ozaki_M64/H_device_kstack_DM.npy  (auto, Hartree->eV)

Usage (from repo ``src/``)::

    PYTHONPATH=device_sims python device_sims/diagnostics/probe_H_scf_minus_bare_vs_phi.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics"
OZAKI_DIR = Path("/tmp/qatk_pn_ozaki_M64")

OPA = 10
HARTREE_TO_EV = 27.211386245988
ORBITAL_LABELS = [
    "s", "px", "py", "pz", "dxy", "dyz", "dzx", "dx2y2", "dz2", "s*",
]


def _k_weighted_average(Hk: np.ndarray, kweights: np.ndarray) -> np.ndarray:
    H_avg = np.zeros(Hk.shape[1:], dtype=np.complex128)
    for ik, w in enumerate(kweights):
        H_avg += float(w) * Hk[ik]
    return H_avg


def _per_atom_onsite(H_real: np.ndarray) -> np.ndarray:
    n_atoms = H_real.shape[0] // OPA
    out = np.zeros(n_atoms, dtype=float)
    for a in range(n_atoms):
        s, e = a * OPA, (a + 1) * OPA
        out[a] = np.trace(H_real[s:e, s:e]) / OPA
    return out


def _per_orbital_onsite(H_real: np.ndarray) -> np.ndarray:
    n_atoms = H_real.shape[0] // OPA
    out = np.zeros((n_atoms, OPA), dtype=float)
    for a in range(n_atoms):
        s, e = a * OPA, (a + 1) * OPA
        out[a, :] = np.diag(H_real[s:e, s:e]).real
    return out


def _linear_slope(x: np.ndarray, y: np.ndarray, *, ref: float) -> tuple[float, float]:
    mask = np.abs(x - ref) > 1.0e-2
    if mask.sum() < 5:
        return float("nan"), float("nan")
    dx = x[mask] - ref
    dy = y[mask] - ref
    slope = float(np.dot(dx, dy) / np.dot(dx, dx))
    resid = dy - slope * dx
    rms = float(np.sqrt(np.mean(resid ** 2)))
    return slope, rms


def _resolve_h_conv(path: Path | None) -> tuple[np.ndarray | None, str]:
    candidates: list[tuple[Path, str]] = []
    if path is not None:
        candidates.append((path, "cli"))
    candidates.append((OZAKI_DIR / "H_device_kstack_DM.npy", "ozaki_M64"))
    candidates.append((DATA_DIR / "H_device_kstack_converged.npy", "exported"))
    candidates.append((DATA_DIR / "H_device_kstack.npy", "H_device_kstack"))

    for p, tag in candidates:
        if not p.is_file():
            continue
        Hk = np.load(p)
        label = f"{p.name} ({tag})"
        if tag == "ozaki_M64":
            # Older Ozaki exports stored Hartree; values ~ bare/27 if mis-read.
            Hk = Hk.astype(np.complex128) * HARTREE_TO_EV
            label += ", Ha->eV"
        return Hk, label
    return None, ""


def _build_h_eff_from_phi(H_bare_k: np.ndarray, phi_atom: np.ndarray) -> np.ndarray:
    """H_eff = H_bare - phi_orb on diagonal (S=I on-site)."""
    H_eff = np.array(H_bare_k, dtype=np.complex128, copy=True)
    phi_orb = np.repeat(phi_atom, OPA)
    idx = np.arange(H_eff.shape[0])
    H_eff[idx, idx] -= phi_orb.astype(np.complex128)
    return H_eff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR,
        help="TB pn dataset directory (default: 2e19 equilibrium)",
    )
    parser.add_argument(
        "--h-conv", type=Path, default=None,
        help="Optional converged H(k) stack (eV)",
    )
    parser.add_argument(
        "--ref-atom", type=int, default=51,
        help="Reference atom index for delta/slope comparisons",
    )
    args = parser.parse_args()
    data_dir = args.data_dir

    print("=" * 76)
    print("H_scf - H_bare on-site diagnostic vs phi(z)  [%s]" % data_dir.name)
    print("=" * 76)

    H_bare_k = np.load(data_dir / "H_bare_kstack.npy")
    kweights = np.load(data_dir / "kweights_xy.npy").astype(float)
    phi = np.load(data_dir / "phi_qatk_atom_V.npy")
    z_atom = np.load(data_dir / "central_coords_angstrom.npy")[:, 2]

    n_k, n_orb, _ = H_bare_k.shape
    n_atoms = n_orb // OPA
    a_ref = int(args.ref_atom)
    print(f"  H_bare_k : {H_bare_k.shape}, n_atoms={n_atoms}, n_k={n_k}")
    print(f"  phi range: {phi.min():+.6f} .. {phi.max():+.6f} V")
    print(f"  Vbi      : {phi[-8:].mean() - phi[:8].mean():+.6f} V")

    H_bare_avg = _k_weighted_average(H_bare_k, kweights).real
    onsite_bare = _per_atom_onsite(H_bare_avg)

    H_dev_k = np.load(data_dir / "H_device_kstack.npy")
    max_bare_dev = float(np.max(np.abs(H_dev_k - H_bare_k)))
    print(f"  max|H_device_kstack - H_bare| = {max_bare_dev:.4e}  "
          f"({'identical' if max_bare_dev == 0 else 'DIFFER'})")

    cases: list[tuple[str, np.ndarray, str]] = []

    H_conv_k, conv_label = _resolve_h_conv(args.h_conv)
    if H_conv_k is not None:
        if H_conv_k.shape != H_bare_k.shape:
            raise ValueError(
                f"H_conv shape {H_conv_k.shape} != H_bare {H_bare_k.shape}")
        cases.append(("H_conv - H_bare", H_conv_k, conv_label))

    H_eff_k = np.stack(
        [_build_h_eff_from_phi(H_bare_k[ik], phi) for ik in range(n_k)], axis=0)
    cases.append((
        "H_eff(phi) - H_bare",
        H_eff_k,
        "H_bare - phi_orb on diag (SCF effective H)",
    ))

    fig, axes = plt.subplots(len(cases), 3, figsize=(14, 4.2 * len(cases)),
                             squeeze=False)
    summary_lines: list[str] = []

    for row, (title, H_case_k, source) in enumerate(cases):
        H_case_avg = _k_weighted_average(H_case_k, kweights).real
        delta_onsite = _per_atom_onsite(H_case_avg - H_bare_avg)
        delta_orb = _per_orbital_onsite(H_case_avg - H_bare_avg)

        slope_phi, rms_phi = _linear_slope(phi, delta_onsite, ref=phi[a_ref])
        slope_neg, rms_neg = _linear_slope(-phi, delta_onsite, ref=-phi[a_ref])
        resid_hartree = delta_onsite + phi
        resid_hartree -= resid_hartree.mean()

        print(f"\n  --- {title}  [{source}] ---")
        print(f"    delta onsite range : {delta_onsite.min():+.6f} .. "
              f"{delta_onsite.max():+.6f} eV")
        print(f"    slope d(delta)/d(phi) @ atom {a_ref}: {slope_phi:+.6f}  "
              f"rms={rms_phi:.4e} eV")
        print(f"    slope d(delta)/d(-phi)             : {slope_neg:+.6f}  "
              f"rms={rms_neg:.4e} eV")
        print(f"    max|delta + phi| (Hartree residual): "
              f"{np.max(np.abs(resid_hartree)):.4e} eV")
        print(f"    rms(delta + phi)                   : "
              f"{np.sqrt(np.mean(resid_hartree**2)):.4e} eV")

        summary_lines.append(
            f"{title}: slope_vs_phi={slope_phi:+.3f}, "
            f"rms(delta+phi)={np.sqrt(np.mean(resid_hartree**2)):.4f} eV")

        ax0, ax1, ax2 = axes[row]

        for o in range(OPA):
            ax0.plot(z_atom, delta_orb[:, o], ".-", ms=3, lw=0.8,
                     label=ORBITAL_LABELS[o])
        ax0.set_ylabel(r"$\Delta H_{\mu\mu}$ (eV)")
        ax0.set_title(f"{title}\nper-orbital on-site shift vs z")
        ax0.grid(alpha=0.3)
        ax0.legend(fontsize=6, ncol=5, loc="best")

        ax1.plot(z_atom, delta_onsite, "C0.-", ms=4, label=r"$\langle\Delta H\rangle$")
        ax1.plot(z_atom, -phi, "C3--", ms=3, lw=1.2, label=r"$-\phi(z)$")
        ax1.set_ylabel("eV")
        ax1.set_title(r"Per-atom $\langle\Delta H\rangle$ vs $-\phi$")
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=8)

        ax2.plot(z_atom, resid_hartree * 1e3, "C2.-", ms=4)
        ax2.axhline(0.0, color="k", lw=0.8, alpha=0.5)
        ax2.set_ylabel("meV")
        ax2.set_xlabel("z (Å)")
        ax2.set_title(r"Residual $\langle\Delta H\rangle + \phi$  "
                      f"(slope={slope_phi:+.3f})")
        ax2.grid(alpha=0.3)

    fig.suptitle(
        f"{data_dir.name}: on-site H shift vs Hartree  |  "
        + "  |  ".join(summary_lines),
        fontsize=10, y=1.01,
    )
    fig.tight_layout()
    out_png = OUT_DIR / f"probe_H_scf_minus_bare_vs_phi_{data_dir.name}.png"
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Plot -> {out_png}")


if __name__ == "__main__":
    main()
