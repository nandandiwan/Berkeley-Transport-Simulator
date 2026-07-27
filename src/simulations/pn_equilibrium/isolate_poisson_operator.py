"""Isolating test: does Berkeley's 3-D FEM Poisson operator reproduce QATK's
phi(z), and what effective dielectric does QATK use?

Rationale (verified upstream): in this mid-gap orthogonal-TB junction the
electronic density is phi-invariant, so the device is fully depleted and the
net Poisson charge is just the fixed ionized dopant (rho_fixed = NdNa, n=p=0).
The built-in potential is therefore a pure electrostatics result. This script
solves ONE 3-D FEM Poisson of that dopant charge with a Dirichlet-0 left
contact and a Neumann (zero-field) right contact, so Vbi floats out as
phi_R - phi_L, sweeps the relative permittivity, and compares phi(z) to QATK's
converged phi_qatk_atom_V.npy.

Run (dolfinx env)::

    PYTHONPATH=.:negf:poisson ~/.conda/envs/negf_env/bin/python \\
        simulations/pn_equilibrium/isolate_poisson_operator.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[2]
for p in (_SRC, _SRC / "negf", _SRC / "poisson"):
    sys.path.insert(0, str(p))

from si_data import load_pn_junction_data, doping_profile_from_tb_data
from atomistic_device import atomistic_device_from_tb_data
from doping import doping_profile_to_cells
from fem_mesh import build_device_box_spaces
from atom_fem_translator import AtomFEMTranslator
from poisson_si import PoissonFE3D, alpha_from_density_scale
from negf_functions import V0

DATA_DIR = _SRC / "data" / "TB_pn_junction_2e19"
OZAKI_DIR = _SRC / "data" / "TB_pn_junction_2e19_ozakiM64"
CONCENTRATION_CM3 = 2.0e19
MESH_RES = (4, 4, 280)


def main():
    geom_fb = DATA_DIR if not (DATA_DIR / "H_bare_kstack.npy").is_file() else None
    data = load_pn_junction_data(DATA_DIR, geometry_fallback=geom_fb)
    device = atomistic_device_from_tb_data(data)
    contact_axis = int(data.contact_axis)
    opa = int(data.orbs_per_atom or 10)

    profile = doping_profile_from_tb_data(data, concentration_cm3=CONCENTRATION_CM3)
    atom_vol_m3 = float(data.metadata["atom_volume_angstrom3"]) * 1.0e-30

    fem = build_device_box_spaces(device.extent, MESH_RES)
    translator = AtomFEMTranslator(
        device.coords_mesh, fem.domain, device.n_orbitals,
        orbs_per_atom=opa, physical_atom_volume_m3=atom_vol_m3, verbose=False)
    cell_coords = translator.cell_mids + np.asarray(device.origin)
    NdNa_cells = doping_profile_to_cells(profile, cell_coords, density_scale_m3=1.0e24)

    alpha = alpha_from_density_scale(length_unit_m=1.0e-10, density_scale_m3=1.0e24)
    poisson = PoissonFE3D(fem.domain, fem.V, fem.Q, translator,
                          eps_face=1e-6, anderson_depth=5, contact_axis=contact_axis)

    # QATK target phi(z), mapped to this atom order via z-sort
    phi_qatk = np.load(OZAKI_DIR / "phi_qatk_atom_V.npy").ravel()
    z_atom = translator.coords[:, contact_axis] + device.origin[contact_axis]
    order = np.argsort(z_atom)
    z_s = z_atom[order]
    phiq_s = phi_qatk[np.argsort(np.load(OZAKI_DIR / "central_coords_angstrom.npy")[:, contact_axis])]
    Vbi_qatk = float(phiq_s[-1] - phiq_s[0])

    zero = np.zeros(translator.n_cells, dtype=np.float64)

    def solve_at_epsr(eps_r):
        poisson.make_problem(alpha, float(eps_r), 0.0, None, prefix="iso_")
        poisson.set_density_inputs(n_cells=zero, p_cells=zero, J_cells=zero,
                                   rho_fixed_cells=NdNa_cells)
        for _ in range(6):
            poisson.solve_mixed_step(1.0)
        phi = poisson.get_phi_atom() * V0
        phi_s = phi[order]
        phi_s = phi_s - phi_s[0]
        return phi_s

    print(f"QATK Vbi = {Vbi_qatk:.4f} V; sweeping eps_r ...")
    print(f"{'eps_r':>7} {'Vbi(V)':>10} {'max|dphi|(mV)':>15}")
    rows = []
    for eps_r in (10.0, 11.7, 13.0, 15.0, 16.9, 18.0, 20.0):
        phi_s = solve_at_epsr(eps_r)
        Vbi = float(phi_s[-1] - phi_s[0])
        # normalize-magnitude residual (best-scaled) to separate shape from scale
        dmax = float(np.max(np.abs(phi_s - phiq_s + phiq_s[0]))) * 1000.0
        rows.append((eps_r, Vbi, dmax))
        print(f"{eps_r:>7.1f} {Vbi:>10.4f} {dmax:>15.2f}")

    # interpolate eps_r that matches QATK Vbi (Vbi ~ 1/eps_r)
    eps_arr = np.array([r[0] for r in rows]); vbi_arr = np.array([r[1] for r in rows])
    eps_fit = float(np.interp(1.0 / Vbi_qatk, 1.0 / vbi_arr[::-1], eps_arr[::-1])) \
        if np.all(np.diff(1.0 / vbi_arr[::-1]) > 0) else \
        float(eps_arr[np.argmin(np.abs(vbi_arr - Vbi_qatk))])
    print(f"\neps_r fit (Vbi match) ~ {eps_fit:.3f}")
    phi_fit = solve_at_epsr(eps_fit)
    resid = (phi_fit - (phiq_s - phiq_s[0])) * 1000.0
    print(f"at eps_r={eps_fit:.3f}: Vbi={phi_fit[-1]-phi_fit[0]:.4f} V "
          f"(QATK {Vbi_qatk:.4f}); max|phi-phi_qatk|={np.max(np.abs(resid)):.2f} mV, "
          f"rms={np.sqrt(np.mean(resid**2)):.2f} mV")
    print("\n  z(A)   phi_fit   phi_qatk   diff(mV)")
    for i in range(0, len(z_s), max(1, len(z_s) // 12)):
        print(f"  {z_s[i]:6.1f}  {phi_fit[i]:+.4f}  {phiq_s[i]-phiq_s[0]:+.4f}  {resid[i]:+.1f}")

    # ---- Decisive: feed QATK's ACTUAL converged charge (not a sharp step) ----
    # Source convention: rho = rho_fixed(NdNa) - n + p, with n = (n_qatk - (4+NdNa)).
    # Bulk (n_qatk = 4+NdNa) -> n=0 -> rho=NdNa; the junction gets QATK's smooth
    # electronic transition instead of a sharp step.
    from doping import doping_profile_to_atoms
    NdNa_atom = doping_profile_to_atoms(
        profile, translator.coords + device.origin, atom_vol_m3)
    n_qatk_atom = np.load(OZAKI_DIR / "mulliken_qatk_per_atom.npy").ravel()
    # map n_qatk (in its own coord order) to translator atom order via z-sort
    zq = np.load(OZAKI_DIR / "central_coords_angstrom.npy")[:, contact_axis]
    n_qatk_dev = np.empty_like(n_qatk_atom)
    n_qatk_dev[np.argsort(z_atom)] = n_qatk_atom[np.argsort(zq)]
    n_dev_cells = translator.atom_to_fem_density(
        n_qatk_dev - (4.0 + NdNa_atom))
    poisson.make_problem(alpha, eps_fit, 0.0, None, prefix="isoq_")
    poisson.set_density_inputs(n_cells=n_dev_cells, p_cells=zero, J_cells=zero,
                               rho_fixed_cells=NdNa_cells)
    for _ in range(6):
        poisson.solve_mixed_step(1.0)
    phi_q = poisson.get_phi_atom() * V0
    phi_q = phi_q[order]; phi_q = phi_q - phi_q[0]
    resid_q = (phi_q - (phiq_s - phiq_s[0])) * 1000.0
    print(f"\n>>> QATK ACTUAL charge @ eps_r={eps_fit:.3f}: Vbi={phi_q[-1]-phi_q[0]:.4f} V, "
          f"max|phi-phi_qatk|={np.max(np.abs(resid_q)):.2f} mV, "
          f"rms={np.sqrt(np.mean(resid_q**2)):.2f} mV")


if __name__ == "__main__":
    main()
