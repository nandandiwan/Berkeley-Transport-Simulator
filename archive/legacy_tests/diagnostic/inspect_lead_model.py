"""Inspect whether a lead NPZ can provide complex-energy self-energies."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from lead_self_energy import load_lead_model_npz


REQUIRED_SANCHO_KEYS = ("E_grid", "H00_L", "H01_L", "H00_R", "H01_R")
OPTIONAL_OVERLAP_KEYS = (
    "H10_L", "H10_R",
    "S00_L", "S01_L", "S10_L",
    "S00_R", "S01_R", "S10_R",
)


def inspect_npz(path):
    path = Path(path).resolve()
    with np.load(path, allow_pickle=True) as data:
        keys = tuple(data.files)
        shapes = {
            key: (tuple(data[key].shape), str(data[key].dtype))
            for key in keys
        }

    missing = tuple(key for key in REQUIRED_SANCHO_KEYS if key not in keys)
    optional_present = tuple(key for key in OPTIONAL_OVERLAP_KEYS if key in keys)
    cache_like = "sigma_L" in keys and "sigma_R" in keys
    legacy_cache_like = "SL" in keys and "SR" in keys

    supports_complex = False
    load_error = None
    try:
        lead_model = load_lead_model_npz(path)
        supports_complex = bool(getattr(lead_model, "supports_complex_energy", False))
    except Exception as exc:  # pragma: no cover - diagnostic path
        load_error = f"{type(exc).__name__}: {exc}"

    return {
        "path": str(path),
        "keys": keys,
        "shapes": shapes,
        "supports_complex_energy": supports_complex,
        "missing_sancho_keys": missing,
        "optional_overlap_keys_present": optional_present,
        "looks_like_real_axis_sigma_cache": bool(cache_like or legacy_cache_like),
        "load_error": load_error,
    }


def print_report(report):
    print(f"path={report['path']}")
    print(f"supports_complex_energy={report['supports_complex_energy']}")
    print(
        "looks_like_real_axis_sigma_cache="
        f"{report['looks_like_real_axis_sigma_cache']}")
    if report["missing_sancho_keys"]:
        print(
            "missing_sancho_keys="
            + ",".join(report["missing_sancho_keys"]))
    else:
        print("missing_sancho_keys=none")
    if report["optional_overlap_keys_present"]:
        print(
            "optional_overlap_keys_present="
            + ",".join(report["optional_overlap_keys_present"]))
    else:
        print("optional_overlap_keys_present=none")
    if report["load_error"]:
        print(f"load_error={report['load_error']}")
    print("arrays:")
    for key in report["keys"]:
        shape, dtype = report["shapes"][key]
        print(f"  {key}: shape={shape} dtype={dtype}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="Lead cache/model NPZ path")
    parser.add_argument(
        "--require-contour-ready",
        action="store_true",
        help="Exit nonzero if the NPZ cannot provide Sigma(z).",
    )
    args = parser.parse_args(argv)
    report = inspect_npz(args.path)
    print_report(report)
    if args.require_contour_ready and not report["supports_complex_energy"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
