"""Driver for CH-GNR coherent transport (Caroli T(E) + Landauer I(V)) with
Berkeley's own non-orthogonal Sancho-Rubio self-energies. 16-worker parallel.

Rungs (see memory next-ch-gnr-transport-and-negf-slim):
  1  engine    : uniform ribbon tiled from the lead's own principal-layer blocks
                 -> T(E) must equal the integer propagating-channel count from the
                 lead H(k) bands (conductance quantization; QATK-Huckel-referenced).
                 Also cross-checks the lead bands vs QATK bands_undoped_eV.
  2  eq-junction: T(E) from QATK's converged H_device at V=0 (given-H). Shows the
                 PN built-in-potential transport gap under the rung-1 channel ceiling.

  PYTHONPATH=src ~/.conda/envs/negf_env/bin/python \\
      simulations/ch_gnr/ch_gnr_transport.py [--dop 0.004] [--rung 1|2|all]
      [--ne 601] [--emax 3.5] [--workers 16]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
for _p in (_SRC, _SRC / "negf", str(_HERE)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ch_gnr_transmission import (build_leads, transmission_curve, transmission_at,
                                 lead_bands, channel_count, _blk)

PLOTS = _HERE / "plots"


def _load(dop):
    D = _SRC / "data" / f"TB_ch_gnr_pn_{dop}"
    meta = json.loads((D / "metadata.json").read_text())
    return D, meta, int(meta["n_lead_orbitals"]), float(meta["fermi_level_eV"])


def _tile_uniform(Hb, Sb, b):
    """Uniform device: nb copies of the LEFT-lead principal layer."""
    nb = Hb.shape[0] // b
    H00, H01 = _blk(Hb, 0, 0, b), _blk(Hb, 1, 0, b)
    S00, S01 = _blk(Sb, 0, 0, b), _blk(Sb, 1, 0, b)
    N = nb * b; Hu = np.zeros((N, N), complex); Su = np.zeros((N, N), complex)
    for i in range(nb):
        Hu[i*b:(i+1)*b, i*b:(i+1)*b] = H00; Su[i*b:(i+1)*b, i*b:(i+1)*b] = S00
        if i < nb - 1:
            Hu[i*b:(i+1)*b, (i+1)*b:(i+2)*b] = H01.conj().T
            Hu[(i+1)*b:(i+2)*b, i*b:(i+1)*b] = H01
            Su[i*b:(i+1)*b, (i+1)*b:(i+2)*b] = S01.conj().T
            Su[(i+1)*b:(i+2)*b, i*b:(i+1)*b] = S01
    return Hu, Su


def rung1(dop, ne, emax, workers):
    D, meta, b, Ef = _load(dop)
    Hb = np.load(D / "H_bare_kstack.npy").astype(complex)[0]
    Sb = np.load(D / "S_bare_kstack.npy").astype(complex)[0]
    Hu, Su = _tile_uniform(Hb, Sb, b)
    E = np.linspace(Ef - emax, Ef + emax, ne)
    T = transmission_curve(E, Hu, Su, b, eta=1e-5, n_workers=workers)
    _, bands = lead_bands(Hu, Su, b, nk=801)
    N = channel_count(E, bands)
    dev = np.abs(T - np.round(N))
    print(f"[rung1] uniform tiled ribbon  ne={ne}  workers={workers}")
    print(f"        max|T - round(Nchan)| = {dev.max():.4f}   "
          f"mean = {dev.mean():.4f}   (should be ~0: conductance quantized)")
    # QATK band cross-check (rigid shift to undoped bands, DOS-edge alignment)
    _qatk_band_crosscheck(D, Ef, bands)
    _plot_TN(E - Ef, T, N, f"CH-GNR uniform ribbon (dop={dop}) — T(E) vs channel count",
             PLOTS / f"ch_gnr_rung1_quantization_{dop}.png")
    PLOTS.mkdir(exist_ok=True)
    np.savez(PLOTS / f"ch_gnr_rung1_{dop}.npz", E=E, Ef=Ef, T=T, Nchan=N)
    return dev.max()


def _qatk_band_crosscheck(D, Ef, bands):
    f = D / "bands_undoped_eV.npy"
    if not f.exists():
        print("        (no QATK bands_undoped_eV.npy to cross-check)"); return
    qb = np.load(f)                       # (nk, nbands), QATK relative frame (Ef~0)
    # gap edges: valence max / conduction min around the respective Fermi levels
    mine = bands.ravel()
    vmax_m = mine[mine < Ef].max(); cmin_m = mine[mine > Ef].min()
    vmax_q = qb[qb < 0].max(); cmin_q = qb[qb > 0].min()
    print(f"        gap edges  mine(rel Ef): [{vmax_m-Ef:+.3f}, {cmin_m-Ef:+.3f}] eV "
          f"(gap {cmin_m-vmax_m:.3f})")
    print(f"        gap edges  QATK(rel Ef): [{vmax_q:+.3f}, {cmin_q:+.3f}] eV "
          f"(gap {cmin_q-vmax_q:.3f})")


def rung2(dop, ne, emax, workers):
    D, meta, b, Ef = _load(dop)
    H = np.load(D / "H_device.npy").astype(complex)
    S = np.load(D / "S_device.npy").astype(complex)
    E = np.linspace(Ef - emax, Ef + emax, ne)
    T = transmission_curve(E, H, S, b, eta=1e-4, n_workers=workers)
    # channel ceiling from the device boundary (lead) blocks
    _, bands = lead_bands(H, S, b, nk=801)
    N = channel_count(E, bands)
    over = np.maximum(T - np.round(N), 0.0)
    print(f"[rung2] QATK H_device, V=0  ne={ne}  workers={workers}")
    print(f"        T(Ef) = {transmission_at(Ef, H, S, *build_leads(H, S, b), b, 1e-4):.4e}")
    print(f"        max(T - ceiling) = {over.max():.4f}  (should be ~0: T <= Nchan)")
    _plot_TN(E - Ef, T, N,
             f"CH-GNR PN junction (dop={dop}) — equilibrium T(E) vs channel ceiling",
             PLOTS / f"ch_gnr_rung2_junction_{dop}.png")
    PLOTS.mkdir(exist_ok=True)
    np.savez(PLOTS / f"ch_gnr_rung2_{dop}.npz", E=E, Ef=Ef, T=T, Nchan=N)


def _plot_TN(Erel, T, N, title, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.fill_between(Erel, 0, N, step="mid", color="0.85", label="channel count (lead ceiling)")
    ax.plot(Erel, T, color="tab:blue", lw=1.6, label="T(E)  (Berkeley Caroli)")
    ax.axvline(0, color="0.6", lw=0.8, ls="--"); ax.set_xlabel("E - E_F (eV)")
    ax.set_ylabel("Transmission"); ax.set_title(title); ax.legend(loc="upper center")
    ax.set_ylim(bottom=0); fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=140)
    print(f"        figure -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dop", default="0.004")
    ap.add_argument("--rung", default="all", choices=["1", "2", "all"])
    ap.add_argument("--ne", type=int, default=601)
    ap.add_argument("--emax", type=float, default=3.5)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.rung in ("1", "all"):
        rung1(a.dop, a.ne, a.emax, a.workers)
    if a.rung in ("2", "all"):
        rung2(a.dop, a.ne, a.emax, a.workers)


if __name__ == "__main__":
    main()
