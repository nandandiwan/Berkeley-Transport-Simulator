"""Shared helpers for biased PN junction voltage sweeps."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_CONC = 2.0e19
INTRINSIC_CONC = 0.0
SWEEP_ROOT = ROOT / "simulations" / "plots" / "bias_sweep"
INTRINSIC_ROOT = ROOT / "tests" / "diagnostics" / "intrinsic_berkeley"

# Presentation order requested by user (V=0 excluded — use limit of finite bias).
DEFAULT_VOLTAGES_V = [
    -0.1, -0.25, -0.5, -1.0, 0.1, 0.25, 0.5,
]


def voltages_for_sweep(
    voltages: list[float],
    *,
    skip_v0: bool = True,
) -> list[float]:
    """Drop V=0 when ``skip_v0``; preserve caller order otherwise."""
    out = [float(v) for v in voltages]
    if not skip_v0:
        return out
    return [v for v in out if abs(v) > 1.0e-12]

def conc_str(concentration_cm3: float = DEFAULT_CONC) -> str:
    return "{:g}".format(float(concentration_cm3)).replace("+", "")


def bias_tag(vbias_V: float) -> str:
    """Folder tag matching QATK export naming, e.g. ``Vbias_p0p1000V``."""
    sign = "p" if float(vbias_V) >= 0.0 else "n"
    amp = "{:.4f}".format(abs(float(vbias_V))).replace(".", "p")
    return f"Vbias_{sign}{amp}V"


def data_dir_for_bias(
    vbias_V: float,
    concentration_cm3: float = DEFAULT_CONC,
    *,
    root: Path | None = None,
) -> Path:
    """Return ``data/`` folder for a bias point.

    Every voltage (including V=0) uses the ``qatk_PN_junction_bias.py``
    export tag, e.g. ``TB_pn_junction_2e19_Vbias_p0p0000V``, so Berkeley
    sees the same gauge / ``mu_L``/``mu_R`` metadata layout as finite bias.
    """
    root = root or ROOT
    return root / "data" / (
        f"TB_pn_junction_{conc_str(concentration_cm3)}_{bias_tag(vbias_V)}"
    )


def sweep_run_dir(
    vbias_V: float,
    *,
    sweep_root: Path | None = None,
) -> Path:
    return (sweep_root or SWEEP_ROOT) / bias_tag(vbias_V)


def berkeley_output_dir(vbias_V: float, *, sweep_root: Path | None = None) -> Path:
    return sweep_run_dir(vbias_V, sweep_root=sweep_root) / "berkeley"


def qatk_output_dir(vbias_V: float, *, sweep_root: Path | None = None) -> Path:
    return sweep_run_dir(vbias_V, sweep_root=sweep_root) / "qatk"


def intrinsic_data_dir(
    vbias_V: float = 0.0,
    *,
    root: Path | None = None,
) -> Path:
    """Undoped export dir — same ``qatk_PN_junction_bias.py`` layout as doped."""
    return data_dir_for_bias(vbias_V, concentration_cm3=INTRINSIC_CONC, root=root)


def intrinsic_run_dir(vbias_V: float = 0.0) -> Path:
    return INTRINSIC_ROOT / bias_tag(vbias_V)


def qatk_export_complete(data_dir: Path) -> bool:
    """True when the bias-script export artifacts Berkeley expects are present."""
    data_dir = Path(data_dir)
    required = (
        "H_device_kstack.npy",
        "S_device_kstack.npy",
        "Sigma_L_kstack.npy",
        "Sigma_R_kstack.npy",
        "phi_qatk_atom_V.npy",
        "mulliken_qatk_per_atom.npy",
        "kpoints_xy.npy",
        "metadata.json",
    )
    return data_dir.is_dir() and all((data_dir / n).is_file() for n in required)
