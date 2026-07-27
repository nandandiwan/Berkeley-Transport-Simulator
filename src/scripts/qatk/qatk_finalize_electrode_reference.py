#!/usr/bin/env python3
"""Build metadata.json from a partial qatk_extract_electrode_reference run.

Use when the main script crashed after writing semicircle/ and electrode/
but before metadata.json (e.g. lead H export failed).

    python qatk_scripts/qatk_finalize_electrode_reference.py \
        --output-dir /tmp/qatk_electrode_reference
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    root = Path(args.output_dir)
    semidir = root / "semicircle"
    elecdir = root / "electrode"

    sc_meta = {}
    probe = semidir / "qatk_semicircle_probe.json"
    if probe.is_file():
        with open(probe) as f:
            sc_meta = json.load(f)

    fermi_eV = sc_meta.get("mu_eV")
    if fermi_eV is None or abs(float(fermi_eV)) < 1e-6:
        meta_candidates = [
            Path(__file__).resolve().parents[1]
            / "DFT_data" / "TB_pn_junction_2e19" / "metadata.json",
        ]
        for mp in meta_candidates:
            if mp.is_file():
                with open(mp) as f:
                    fermi_eV = float(json.load(f)["fermi_level_eV"])
                sc_meta["mu_eV_corrected"] = fermi_eV
                break

    phi_meta = {}
    for key, fname in (
        ("phi_bulk_L_extension_V", "phi_ext_L_atom_V.npy"),
        ("phi_bulk_R_extension_V", "phi_ext_R_atom_V.npy"),
        ("phi_bulk_L_central_contact_V", "phi_central_contact_L_atom_V.npy"),
        ("phi_bulk_R_central_contact_V", "phi_central_contact_R_atom_V.npy"),
    ):
        path = elecdir / fname
        if path.is_file():
            phi_meta[key] = float(np.mean(np.load(path)))

    if "phi_bulk_L_extension_V" in phi_meta and "phi_bulk_R_extension_V" in phi_meta:
        phi_meta["Vbi_extension_V"] = (
            phi_meta["phi_bulk_R_extension_V"] - phi_meta["phi_bulk_L_extension_V"])
    if ("phi_bulk_L_central_contact_V" in phi_meta
            and "phi_bulk_R_central_contact_V" in phi_meta):
        phi_meta["Vbi_central_contact_V"] = (
            phi_meta["phi_bulk_R_central_contact_V"]
            - phi_meta["phi_bulk_L_central_contact_V"])

    meta = {
        "source": "qatk_finalize_electrode_reference.py",
        "fermi_level_eV": fermi_eV,
        "semicircle": sc_meta,
        "electrode_phi": phi_meta,
        "berkeley_load_hints": {
            "semicircle_dump_dir": str(semidir),
            "electrode_phi_dir": str(elecdir),
        },
    }
    out = root / "metadata.json"
    with open(out, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {out}")
    if phi_meta:
        print(f"  Vbi (extension) = {phi_meta.get('Vbi_extension_V', 0)*1000:+.2f} mV")


if __name__ == "__main__":
    main()
