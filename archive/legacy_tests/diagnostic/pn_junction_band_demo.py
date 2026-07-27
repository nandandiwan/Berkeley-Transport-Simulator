"""Equilibrium PN-junction band-diagram sanity check.

This is intentionally simpler than the atomistic Si nanowire NEGF path.  It
uses a local two-band gapped Hamiltonian,

    H0 = diag(-Eg/2, +Eg/2),
    H(x) = H0 - phi(x) I,

and solves the 1D equilibrium Poisson-Boltzmann problem for a smooth abrupt
PN junction.  The resulting eigenvalues are the local valence/conduction band
edges.  This gives a controlled reference for the expected standard band
diagram before adding a full atomistic NEGF density loop.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np


Q_E = 1.602176634e-19
EPS_0 = 8.8541878128e-12
KB_EV = 8.617333262145e-5
T_K = 300.0
VT = KB_EV * T_K


def _cm3_to_m3(value):
    return float(value) * 1.0e6


def smooth_pn_doping(x_m, length_m, nd_m3, na_m3, junction_width_m):
    """Return ionized donor/acceptor densities for a smooth PN junction."""
    transition = np.tanh((x_m - 0.5 * length_m) / junction_width_m)
    acceptor_weight = 0.5 * (1.0 - transition)
    donor_weight = 0.5 * (1.0 + transition)
    nd = nd_m3 * donor_weight
    na = na_m3 * acceptor_weight
    return nd, na


def solve_equilibrium_pn(
    length_nm=200.0,
    points=401,
    nd_cm3=1.0e18,
    na_cm3=1.0e18,
    ni_cm3=1.0e10,
    eps_r=11.7,
    junction_width_nm=2.0,
):
    """Solve the 1D equilibrium PN Poisson-Boltzmann problem."""
    from scipy.integrate import solve_bvp

    length_m = float(length_nm) * 1.0e-9
    x = np.linspace(0.0, length_m, int(points))
    nd_m3 = _cm3_to_m3(nd_cm3)
    na_m3 = _cm3_to_m3(na_cm3)
    ni_m3 = _cm3_to_m3(ni_cm3)
    eps = float(eps_r) * EPS_0
    junction_width_m = float(junction_width_nm) * 1.0e-9

    phi_p = -VT * np.log(na_m3 / ni_m3)
    phi_n = VT * np.log(nd_m3 / ni_m3)

    def rhs(x_eval, y):
        phi = np.clip(y[0], -2.0, 2.0)
        nd, na = smooth_pn_doping(
            x_eval, length_m, nd_m3, na_m3, junction_width_m)
        n = ni_m3 * np.exp(np.clip(phi / VT, -100.0, 100.0))
        p = ni_m3 * np.exp(np.clip(-phi / VT, -100.0, 100.0))
        rho = Q_E * (p - n + nd - na)
        return np.vstack((y[1], -rho / eps))

    def bc(ya, yb):
        return np.array([ya[0] - phi_p, yb[0] - phi_n])

    y_guess = np.zeros((2, x.size))
    y_guess[0] = np.linspace(phi_p, phi_n, x.size)
    y_guess[1] = (phi_n - phi_p) / length_m

    sol = solve_bvp(
        rhs,
        bc,
        x,
        y_guess,
        tol=1.0e-4,
        max_nodes=max(5000, 10 * int(points)),
    )
    if not sol.success:
        raise RuntimeError(f"PN solve failed: {sol.message}")

    phi = sol.sol(x)[0]
    nd, na = smooth_pn_doping(x, length_m, nd_m3, na_m3, junction_width_m)
    n = ni_m3 * np.exp(np.clip(phi / VT, -100.0, 100.0))
    p = ni_m3 * np.exp(np.clip(-phi / VT, -100.0, 100.0))
    rho = Q_E * (p - n + nd - na)

    return {
        "x_nm": x * 1.0e9,
        "phi_V": phi,
        "n_m3": n,
        "p_m3": p,
        "Nd_m3": nd,
        "Na_m3": na,
        "rho_C_m3": rho,
        "phi_p_V": float(phi_p),
        "phi_n_V": float(phi_n),
        "built_in_V": float(phi_n - phi_p),
        "solve_nodes": int(sol.x.size),
        "solve_rms_residual": float(np.max(sol.rms_residuals)),
    }


def local_two_band_edges(phi_V, eg_eV=1.12, midgap_eV=0.0):
    """Eigenvalues of H(x)=diag(Ev0, Ec0)-phi I for a gapped model."""
    phi = np.asarray(phi_V, dtype=float)
    ec0 = float(midgap_eV) + 0.5 * float(eg_eV)
    ev0 = float(midgap_eV) - 0.5 * float(eg_eV)
    ec = ec0 - phi
    ev = ev0 - phi
    return ev, ec


def plot_pn_result(result, save_dir, eg_eV=1.12, midgap_eV=0.0):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib.pyplot as plt

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    x = result["x_nm"]
    phi = result["phi_V"]
    ev, ec = local_two_band_edges(phi, eg_eV=eg_eV, midgap_eV=midgap_eV)

    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    ax.plot(x, ec, label="$E_c$")
    ax.plot(x, ev, label="$E_v$")
    ax.axhline(0.0, color="k", ls="--", lw=1.0, label="$E_F$")
    ax.set_xlabel("position along junction (nm)")
    ax.set_ylabel("energy (eV)")
    ax.set_title("Equilibrium PN junction band diagram")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.savefig(save_dir / "pn_band_diagram.png", dpi=180, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
    ax.plot(x, phi)
    ax.set_xlabel("position along junction (nm)")
    ax.set_ylabel("electrostatic potential (V)")
    ax.set_title("Electrostatic potential")
    ax.grid(alpha=0.25)
    fig.savefig(save_dir / "pn_potential.png", dpi=180, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
    ax.semilogy(x, result["p_m3"] * 1.0e-6, label="p")
    ax.semilogy(x, result["n_m3"] * 1.0e-6, label="n")
    ax.semilogy(x, result["Na_m3"] * 1.0e-6, "k--", label="$N_A$")
    ax.semilogy(x, result["Nd_m3"] * 1.0e-6, "k-.", label="$N_D$")
    ax.set_xlabel("position along junction (nm)")
    ax.set_ylabel("density (cm$^{-3}$)")
    ax.set_title("Carrier and doping profiles")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.savefig(save_dir / "pn_density.png", dpi=180, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
    ax.plot(x, result["rho_C_m3"])
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel("position along junction (nm)")
    ax.set_ylabel("charge density (C m$^{-3}$)")
    ax.set_title("Space charge density")
    ax.grid(alpha=0.25)
    fig.savefig(save_dir / "pn_charge.png", dpi=180, bbox_inches="tight")

    metadata = {
        "built_in_V": result["built_in_V"],
        "left_phi_p_V": result["phi_p_V"],
        "right_phi_n_V": result["phi_n_V"],
        "band_gap_eV": float(eg_eV),
        "midgap_energy_eV": float(midgap_eV),
        "solve_nodes": result["solve_nodes"],
        "solve_rms_residual": result["solve_rms_residual"],
        "band_model": "local two-band H(x)=diag(Ev0, Ec0)-phi(x)I",
    }
    (save_dir / "pn_metadata.txt").write_text(
        "\n".join(f"{key}: {value}" for key, value in metadata.items()) + "\n",
        encoding="utf-8",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-dir", default="outputs/pn_junction_demo")
    parser.add_argument("--length-nm", type=float, default=200.0)
    parser.add_argument("--points", type=int, default=401)
    parser.add_argument("--nd-cm3", type=float, default=1.0e18)
    parser.add_argument("--na-cm3", type=float, default=1.0e18)
    parser.add_argument("--ni-cm3", type=float, default=1.0e10)
    parser.add_argument("--eps-r", type=float, default=11.7)
    parser.add_argument("--junction-width-nm", type=float, default=2.0)
    parser.add_argument("--eg-eV", type=float, default=1.12)
    parser.add_argument("--midgap-eV", type=float, default=0.0)
    args = parser.parse_args(argv)

    result = solve_equilibrium_pn(
        length_nm=args.length_nm,
        points=args.points,
        nd_cm3=args.nd_cm3,
        na_cm3=args.na_cm3,
        ni_cm3=args.ni_cm3,
        eps_r=args.eps_r,
        junction_width_nm=args.junction_width_nm,
    )
    plot_pn_result(
        result, args.save_dir, eg_eV=args.eg_eV, midgap_eV=args.midgap_eV)
    print(f"built_in_V={result['built_in_V']:.6f}")
    print(f"phi_left_right_V=({result['phi_p_V']:.6f}, {result['phi_n_V']:.6f})")
    print(f"solve_nodes={result['solve_nodes']}")
    print(f"solve_rms_residual={result['solve_rms_residual']:.3e}")
    print(f"outputs={Path(args.save_dir).resolve()}")


if __name__ == "__main__":
    main()
