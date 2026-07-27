#!/usr/bin/env python3
"""Compare Berkeley electrode bulk SCF against QATK reference export.

Berkeley path (QATK ``RepeatedElectrode`` analogue):
  ``solve_lead_bulk_scf`` with ``negf_ozaki`` on principal-layer blocks
  ``H00(k)``, ``V01(k)``. Density evaluated on the middle PL of a 3-PL
  periodic segment so the bulk Mulliken is free of Sigma-edge artifacts.

QATK reference modes:
  1. **Full isolated-bulk SCF** (from ``qatk_dump_electrode_bulk_scf.py``):
     per-side ``L/`` and ``R/`` subdirs with ``phi_bulk_V.npy``,
     ``mulliken_per_atom.npy``, ``NdNa_per_atom.npy``, lead k-stacks, and
     optional ``density_matrix_kstack.npy``. This is the clean comparison.
  2. **Blocks-only dump** (from ``qatk_dump_lead_principal.py``): flat
     directory with H/V/S/SV lead k-stacks only. Berkeley uses these clean
     bulk blocks; the QATK phi/n comparison values fall back to the device
     extension reference at ``data/TB_pn_junction_2e19``.
  3. **No ``--qatk-dir``**: both blocks and reference come from the device
     TB export. The L lead blocks carry a small SCF gradient from the
     device endpoint.

Run::

    # Full QATK isolated-bulk dump (requires atkpython on a QATK machine):
    atkpython scripts/qatk/qatk_dump_electrode_bulk_scf.py \\
        --output-dir /tmp/qatk_electrode_bulk_scf \\
        --kpoints-npy data/TB_pn_junction_2e19/kpoints_xy.npy
    PYTHONPATH=. python tests/diagnostics/probe_electrode_bulk_scf_vs_qatk.py \\
        --qatk-dir /tmp/qatk_electrode_bulk_scf

    # Blocks-only (when only the H/V/S/SV dump is available):
    PYTHONPATH=. python tests/diagnostics/probe_electrode_bulk_scf_vs_qatk.py \\
        --qatk-dir /tmp/qatk_lead_principal

    # Device-extension fallback (no QATK dir at all):
    PYTHONPATH=. python tests/diagnostics/probe_electrode_bulk_scf_vs_qatk.py
"""
from __future__ import annotations

import argparse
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
DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics"
PLOT_DIR = OUT_DIR / "plots"


def _load_side_blocks(side_dir: Path, side: str):
    """Load principal-layer k-stacks from a QATK side export directory.

    Accepts either the per-side layout used by ``qatk_dump_electrode_bulk_scf``
    (``<dir>/L/H_lead_L_kstack.npy``) or the flat layout used by
    ``qatk_dump_lead_principal`` (``<dir>/H_lead_L_kstack.npy``). When
    ``kweights_xy.npy`` is missing, uniform weights are used.
    """
    tag = "L" if side.upper().startswith("L") else "R"
    H00 = np.load(side_dir / f"H_lead_{tag}_kstack.npy")
    H01 = np.load(side_dir / f"V_lead_{tag}_kstack.npy")
    S00 = np.load(side_dir / f"S_lead_{tag}_kstack.npy")
    S01 = np.load(side_dir / f"SV_lead_{tag}_kstack.npy")
    kw_path = side_dir / "kweights_xy.npy"
    if not kw_path.is_file():
        kw_path = side_dir.parent / "kweights_xy.npy"
    if kw_path.is_file():
        kw = np.load(kw_path).astype(float)
        if kw.ndim == 2:
            kw = np.full(kw.shape[0], 1.0 / kw.shape[0])
    else:
        kw = np.full(H00.shape[0], 1.0 / H00.shape[0])
    kw = kw / kw.sum()
    H10 = np.conjugate(np.swapaxes(H01, -1, -2))
    S10 = np.conjugate(np.swapaxes(S01, -1, -2))
    return H00, H01, H10, S00, S01, S10, kw


def _load_device_lead_blocks(data, side: str):
    from si_data import lead_principal_layer_blocks_kresolved

    kres = lead_principal_layer_blocks_kresolved(data)
    if kres is None:
        raise SystemExit("Device TB export has no k-resolved lead blocks.")
    blocks, kw = kres
    tag = "L" if side.upper().startswith("L") else "R"
    H00, H01, H10, S00, S01, S10 = blocks[tag]
    kw = np.asarray(kw, dtype=float)
    kw = kw / kw.sum()
    return H00, H01, H10, S00, S01, S10, kw


def _qatk_reference_for_side(qatk_dir: Path | None, side: str, data) -> dict:
    """Return QATK reference scalars and optional per-atom Mulliken.

    Three modes:
      * Full QATK isolated-bulk SCF dump (per-side ``L/`` and ``R/`` subdirs
        with ``phi_bulk_V.npy``, ``mulliken_per_atom.npy``, ``NdNa_per_atom.npy``,
        and lead H/V/S/SV k-stacks): clean comparison on every axis.
      * Blocks-only QATK dump (flat or per-side, only H/V/S/SV k-stacks):
        Berkeley uses the clean bulk blocks, comparison values fall back to
        the device extension (this still removes any device SCF contamination
        from the lead Hamiltonian).
      * No QATK dir: both blocks and comparison fall back to the device TB
        export. Berkeley's L blocks then carry a small SCF gradient from
        the device endpoint.
    """
    tag = "L" if side.upper().startswith("L") else "R"
    if qatk_dir is not None:
        per_side_dir = qatk_dir / tag
        flat_block = qatk_dir / f"H_lead_{tag}_kstack.npy"
        scf_dir = per_side_dir if (per_side_dir / "phi_bulk_V.npy").is_file() else None
        if scf_dir is not None:
            phi = float(np.load(scf_dir / "phi_bulk_V.npy")[0])
            mull = np.load(scf_dir / "mulliken_per_atom.npy")
            NdNa = float(np.load(scf_dir / "NdNa_per_atom.npy")[0])
            return {
                "source": str(scf_dir),
                "phi_bulk_V": phi,
                "mulliken_per_atom": mull,
                "n_mean": float(mull.mean()),
                "NdNa_per_atom": NdNa,
                "has_dm": (scf_dir / "density_matrix_kstack.npy").is_file(),
                "side_dir": scf_dir,
            }
        blocks_dir = (per_side_dir if (per_side_dir / f"H_lead_{tag}_kstack.npy").is_file()
                      else (qatk_dir if flat_block.is_file() else None))
        if blocks_dir is not None:
            phi_atom = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
            mull = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
            NdNa = float(data.metadata["doping_compensation_per_atom"][
                "p_type" if tag == "L" else "n_type"])
            sl = slice(0, 8) if tag == "L" else slice(-8, None)
            return {
                "source": f"{blocks_dir} (blocks only; phi/n from device ext)",
                "phi_bulk_V": float(phi_atom[sl].mean()),
                "mulliken_per_atom": mull[sl],
                "n_mean": float(mull[sl].mean()),
                "NdNa_per_atom": NdNa,
                "has_dm": False,
                "side_dir": blocks_dir,
            }

    phi_atom = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    mull = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
    meta = data.metadata
    NdNa = float(meta["doping_compensation_per_atom"][
        "p_type" if tag == "L" else "n_type"])
    sl = slice(0, 8) if tag == "L" else slice(-8, None)
    return {
        "source": "device extension (TB export)",
        "phi_bulk_V": float(phi_atom[sl].mean()),
        "mulliken_per_atom": mull[sl],
        "n_mean": float(mull[sl].mean()),
        "NdNa_per_atom": NdNa,
        "has_dm": False,
        "side_dir": None,
    }


def _run_berkeley_side(
    *,
    side: str,
    blocks,
    kw,
    NdNa: float,
    Ef: float,
    density_method: str,
    semicircle_dir: Path | None,
):
    from lead_bulk_scf import (
        _atom_block_sum,
        _atom_offsets_for,
        _equilibrium_contour_for_method,
        lead_negf_dm_kstack_at_phi,
        solve_lead_bulk_scf,
    )
    from negf_functions import KT
    from negf_si import mulliken_atom_from_kweighted_dm

    H00, H01, H10, S00, S01, S10 = blocks
    n_lead = int(np.asarray(H00).shape[-1])
    opa = 10

    common = dict(
        H00=H00, S00=S00, H01=H01, S01=S01, H10=H10, S10=S10,
        NdNa_per_atom=NdNa,
        mu_lead_eV=Ef,
        KT_eV=KT,
        kweights=kw,
        side=side,
        orbs_per_atom=opa,
        phi_bracket=(-2.5, 2.5),
        xtol=1.0e-4,
        density_method=density_method,
        ozaki_n_poles=64,
    )
    if density_method.startswith("negf_semicircle") and semicircle_dir is not None:
        common["semicircle_dump_dir"] = semicircle_dir

    t0 = time.perf_counter()
    res = solve_lead_bulk_scf(**common)
    elapsed = time.perf_counter() - t0

    cE, cw, baseline, hermitise = _equilibrium_contour_for_method(
        density_method,
        mu_lead_eV=Ef,
        KT_eV=KT,
        ozaki_n_poles=64,
        semicircle_dump_dir=semicircle_dir,
    )

    n_orb_q, P_q = lead_negf_dm_kstack_at_phi(
        res.phi_bulk_V,
        H00_k=H00, H01_k=H01, H10_k=H10,
        S00_k=S00, S01_k=S01, S10_k=S10,
        kweights=kw, contour_E=cE, contour_W=cw,
        baseline_per_orbital=baseline, hermitise=hermitise,
    )
    offs = _atom_offsets_for(n_lead, None, opa)
    n_atom_spin = _atom_block_sum(n_orb_q, offs)
    n_atom_total = 2.0 * n_atom_spin

    return {
        "result": res,
        "elapsed_s": elapsed,
        "n_atom_total": n_atom_total,
        "P_kstack": P_q,
        "contour": (cE, cw, baseline, hermitise),
        "mulliken_from_dm": mulliken_atom_from_kweighted_dm(
            P_q, S00, kw, orbs_per_atom=opa) * 2.0,
    }


def _compare_dm_at_phi(
    phi_V: float,
    blocks,
    kw,
    qatk_side_dir: Path,
    contour_state,
):
    from lead_bulk_scf import lead_negf_dm_kstack_at_phi
    from negf_si import mulliken_atom_from_kweighted_dm

    H00, H01, H10, S00, S01, S10, _kw = blocks
    cE, cw, baseline, hermitise = contour_state

    _, P_berk = lead_negf_dm_kstack_at_phi(
        phi_V,
        H00_k=H00, H01_k=H01, H10_k=H10,
        S00_k=S00, S01_k=S01, S10_k=S10,
        kweights=kw, contour_E=cE, contour_W=cw,
        baseline_per_orbital=baseline, hermitise=hermitise,
    )

    P_qatk = np.load(qatk_side_dir / "density_matrix_kstack.npy")
    S_qatk = np.load(qatk_side_dir / "S_unit_kstack.npy")
    n_k = P_qatk.shape[0]
    P_qatk_kw = sum(float(kw[ik]) * P_qatk[ik] for ik in range(n_k))
    P_berk_kw = sum(float(kw[ik]) * P_berk[ik] for ik in range(n_k))

    # QATK unit cell = 4 atoms (40 orb); Berkeley PL = 8 atoms (80 orb).
    n_unit = P_qatk.shape[-1]
    P_berk_unit = P_berk_kw[:n_unit, :n_unit]
    S_berk_unit = np.asarray(S00)[0, :n_unit, :n_unit]

    diff_P = 2.0 * P_berk_unit - P_qatk_kw
    frob = float(np.linalg.norm(diff_P))
    frob_ref = max(float(np.linalg.norm(P_qatk_kw)), 1.0e-30)

    n_q = mulliken_atom_from_kweighted_dm(
        P_qatk, S_qatk, kw, orbs_per_atom=10)
    n_b = mulliken_atom_from_kweighted_dm(
        P_berk[:, :n_unit, :n_unit], S_qatk, kw, orbs_per_atom=10) * 2.0

    return {
        "phi_V": float(phi_V),
        "frob_P": frob,
        "frob_P_rel": frob / frob_ref,
        "max_n_me": float(np.max(np.abs(n_b - n_q)) * 1000.0),
        "n_qatk_unit": n_q.tolist(),
        "n_berk_unit": n_b.tolist(),
    }


def _plot_comparison(side_results: dict, out_png: Path, *, qatk_dir: Path | None):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), squeeze=False)
    sides = ("L", "R")
    for col, side in enumerate(sides):
        r = side_results[side]
        q = r["qatk"]
        b = r["berkeley"]
        z = np.arange(q["mulliken_per_atom"].size, dtype=float)

        ax0 = axes[0, col]
        ax0.axhline(q["phi_bulk_V"], color="k", ls="-", lw=1.5,
                    label=f"QATK phi={q['phi_bulk_V']*1000:+.1f} mV")
        ax0.axhline(b["result"].phi_bulk_V, color="C2", ls="--", lw=1.5,
                    label=f"Berkeley phi={b['result'].phi_bulk_V*1000:+.1f} mV")
        ax0.set_title(f"{side} electrode: bulk phi")
        ax0.set_ylabel("phi (V)")
        ax0.legend(fontsize=8)
        ax0.grid(alpha=0.3)

        ax1 = axes[1, col]
        ax1.plot(z, q["mulliken_per_atom"], "k.-", ms=5,
                 label="QATK Mulliken")
        ax1.plot(z, b["n_atom_total"][: z.size], "C2o--", ms=4,
                 label="Berkeley @ phi*")
        if b.get("n_at_qatk_phi") is not None:
            ax1.plot(z, b["n_at_qatk_phi"][: z.size], "C3s:", ms=3,
                     label="Berkeley @ QATK phi")
        ax1.set_xlabel("atom index (unit / ext)")
        ax1.set_ylabel("n (e/atom, total)")
        ax1.set_title(
            f"{side}: max|n diff| @ phi* = {r['max_n_me_at_phi_star']:.2f} me")
        ax1.legend(fontsize=7)
        ax1.grid(alpha=0.3)

    src = qatk_dir if qatk_dir else "device extension"
    fig.suptitle(
        f"Electrode bulk SCF: Berkeley vs QATK  |  ref={src}",
        fontsize=11, y=1.02)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qatk-dir", type=Path, default=None,
        help="QATK export from qatk_dump_electrode_bulk_scf.py")
    parser.add_argument(
        "--density-method", default="negf_ozaki",
        choices=["negf_ozaki", "negf_semicircle", "band_sum"],
        help="Berkeley electrode bulk density evaluator")
    parser.add_argument(
        "--semicircle-dir", type=Path,
        default=Path("/tmp/qatk_semicircle_dump"),
        help="QATK SemiCircle dump (negf_semicircle only)")
    parser.add_argument(
        "--out-json", type=Path,
        default=OUT_DIR / "electrode_bulk_scf_vs_qatk.json")
    parser.add_argument(
        "--out-png", type=Path,
        default=PLOT_DIR / "electrode_bulk_scf_vs_qatk.png")
    args = parser.parse_args()

    from si_data import load_pn_junction_data

    print("=" * 76)
    print("Berkeley electrode bulk SCF vs QATK reference")
    print("=" * 76)

    data = load_pn_junction_data(str(DATA_DIR))
    Ef = float(data.fermi_level_eV)
    print(f"  Ef              : {Ef:+.6f} eV")
    print(f"  density method  : {args.density_method}")
    if args.qatk_dir:
        print(f"  QATK export     : {args.qatk_dir}")
        if (args.qatk_dir / "metadata.json").is_file():
            with open(args.qatk_dir / "metadata.json", encoding="utf-8") as f:
                qmeta = json.load(f)
            for side, sm in qmeta.get("sides", {}).items():
                print(f"    QATK {side}: phi={sm['phi_bulk_V']*1000:+.2f} mV, "
                      f"n={sm['mulliken_mean']:.6f}")
    else:
        print("  QATK export     : (none — using device extension reference)")

    side_results = {}
    summary = {"Ef_eV": Ef, "density_method": args.density_method, "sides": {}}

    for side in ("L", "R"):
        print(f"\n--- Side {side} ---")
        qref = _qatk_reference_for_side(args.qatk_dir, side, data)
        print(f"  QATK ref        : {qref['source']}")
        print(f"  QATK phi_bulk   : {qref['phi_bulk_V']*1000:+.3f} mV")
        print(f"  QATK n_mean     : {qref['n_mean']:.6f} e/atom")

        if qref["side_dir"] is not None:
            blocks = _load_side_blocks(qref["side_dir"], side)
        else:
            blocks = _load_device_lead_blocks(data, side)
        H00, H01, H10, S00, S01, S10, kw = blocks

        berk = _run_berkeley_side(
            side=side,
            blocks=(H00, H01, H10, S00, S01, S10),
            kw=kw,
            NdNa=qref["NdNa_per_atom"],
            Ef=Ef,
            density_method=args.density_method,
            semicircle_dir=args.semicircle_dir,
        )
        res = berk["result"]
        print(f"  Berkeley phi*   : {res.phi_bulk_V*1000:+.3f} mV  "
              f"({berk['elapsed_s']:.1f}s, {res.iters} brentq evals)")
        print(f"  Berkeley n*     : {res.achieved_n_per_atom * 2:.6f} e/atom "
              f"(target {res.target_n_per_atom * 2:.6f})")
        print(f"  dphi            : "
              f"{(res.phi_bulk_V - qref['phi_bulk_V'])*1000:+.2f} mV")

        n_star = berk["n_atom_total"]
        n_qatk_len = qref["mulliken_per_atom"].size
        max_n_me = float(
            np.max(np.abs(n_star[:n_qatk_len] - qref["mulliken_per_atom"]))
            * 1000.0)

        dm_info = None
        n_at_qatk_phi = None
        if qref["has_dm"] and qref["side_dir"] is not None:
            dm_star = _compare_dm_at_phi(
                res.phi_bulk_V,
                (H00, H01, H10, S00, S01, S10, kw),
                kw, qref["side_dir"], berk["contour"])
            dm_qatk = _compare_dm_at_phi(
                qref["phi_bulk_V"],
                (H00, H01, H10, S00, S01, S10, kw),
                kw, qref["side_dir"], berk["contour"])
            print(f"  DM @ phi*       : ||dP||={dm_star['frob_P']:.3e}  "
                  f"max|n|={dm_star['max_n_me']:.2f} me/atom")
            print(f"  DM @ QATK phi   : ||dP||={dm_qatk['frob_P']:.3e}  "
                  f"max|n|={dm_qatk['max_n_me']:.2f} me/atom")
            dm_info = {"at_phi_star": dm_star, "at_qatk_phi": dm_qatk}
            from lead_bulk_scf import (
                _atom_block_sum, _atom_offsets_for, lead_negf_dm_kstack_at_phi,
            )
            cE, cw, baseline, hermitise = berk["contour"]
            n_orb_qphi, _ = lead_negf_dm_kstack_at_phi(
                qref["phi_bulk_V"],
                H00_k=H00, H01_k=H01, H10_k=H10,
                S00_k=S00, S01_k=S01, S10_k=S10,
                kweights=kw, contour_E=cE, contour_W=cw,
                baseline_per_orbital=baseline, hermitise=hermitise,
            )
            offs = _atom_offsets_for(H00.shape[-1], None, 10)
            n_at_qatk_phi = 2.0 * _atom_block_sum(n_orb_qphi, offs)

        berk["n_at_qatk_phi"] = n_at_qatk_phi
        side_results[side] = {
            "qatk": qref,
            "berkeley": berk,
            "max_n_me_at_phi_star": max_n_me,
            "dm": dm_info,
        }
        summary["sides"][side] = {
            "phi_qatk_mV": qref["phi_bulk_V"] * 1000.0,
            "phi_berkeley_mV": res.phi_bulk_V * 1000.0,
            "dphi_mV": (res.phi_bulk_V - qref["phi_bulk_V"]) * 1000.0,
            "n_qatk_mean": qref["n_mean"],
            "n_berkeley_mean": float(res.achieved_n_per_atom * 2),
            "max_n_me_at_phi_star": max_n_me,
            "dm": dm_info,
        }

    vbi_q = (side_results["R"]["qatk"]["phi_bulk_V"]
             - side_results["L"]["qatk"]["phi_bulk_V"])
    vbi_b = (side_results["R"]["berkeley"]["result"].phi_bulk_V
             - side_results["L"]["berkeley"]["result"].phi_bulk_V)
    print(f"\n  Vbi QATK        : {vbi_q*1000:+.2f} mV")
    print(f"  Vbi Berkeley    : {vbi_b*1000:+.2f} mV")
    print(f"  dVbi            : {(vbi_b - vbi_q)*1000:+.2f} mV")
    summary["Vbi_qatk_mV"] = vbi_q * 1000.0
    summary["Vbi_berkeley_mV"] = vbi_b * 1000.0

    _plot_comparison(side_results, args.out_png, qatk_dir=args.qatk_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Plot -> {args.out_png}")
    print(f"  JSON -> {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
