"""Extract the LEAD's principal-cell H + V at one (kx, ky), via FFT in kz.

For each transverse k-point, we:
  1. Sample H_lead(kx, ky, kz) over a uniform 16-pt kz grid.
  2. Fourier back-transform: H_R(R_z) = (1/N_z) sum_kz exp(-2 pi i kz R_z) H_kz
  3. Truncate to NN coupling: H_R0 (on-site, 40x40), H_R1 (inter-cell, 40x40).
  4. Build 80x80 principal cell:
       alpha = [[H_R0, H_R1], [H_R1^dag, H_R0]]
       beta  = [[0, 0], [H_R1, 0]]   (principal-cell-to-next coupling)

This gives a TRULY translation-invariant lead H for Sancho-Rubio.

Output: /tmp/qatk_lead_principal/{H_lead_L_kstack.npy, V_lead_L_kstack.npy,
                                   H_lead_R_kstack.npy, V_lead_R_kstack.npy}
"""
from __future__ import absolute_import

import os
import sys
import numpy as np
from NanoLanguage import *


_LATTICE_A_ANG = 3.8400140859116654
_LATTICE_C_ELECTRODE_ANG = 5.4306
_N_ATOMS_ELECTRODE = 4
_LATTICE_C_CENTRAL_ANG = 141.19559999999998
_N_CENTRAL_ATOMS = 104


def _build_central_coords():
    coords = []
    z_start = 0.678825
    dz = 1.357650
    for i in range(_N_CENTRAL_ATOMS):
        z = z_start + i * dz
        sub = i % 4
        if sub == 0:
            xy = (1.920007042956, 0.0)
        elif sub == 1:
            xy = (1.920007042956, 1.920007042956)
        elif sub == 2:
            xy = (0.0, 1.920007042956)
        else:
            xy = (0.0, 0.0)
        coords.append([xy[0], xy[1], z])
    return np.asarray(coords, dtype=float)


def _build_electrode_coords():
    return np.asarray([
        [1.920007042956, 0.0, 0.678825],
        [1.920007042956, 1.920007042956, 2.036475],
        [0.0, 1.920007042956, 3.394125],
        [0.0, 0.0, 4.751775],
    ], dtype=float)


def _to_numpy_eV(arr):
    return np.array(arr.inUnitsOf(eV))


def _build_device():
    cm3 = 1.0e-24
    atom_volume_cm3 = (_LATTICE_A_ANG**2 * _LATTICE_C_ELECTRODE_ANG /
                       _N_ATOMS_ELECTRODE) * cm3
    doping_per_atom = float(2.0e19 * atom_volume_cm3)

    a_vec = [_LATTICE_A_ANG, 0.0, 0.0] * Angstrom
    b_vec = [0.0, _LATTICE_A_ANG, 0.0] * Angstrom
    c_elec = [0.0, 0.0, _LATTICE_C_ELECTRODE_ANG] * Angstrom
    c_cen = [0.0, 0.0, _LATTICE_C_CENTRAL_ANG] * Angstrom

    central_coords = _build_central_coords()
    elec_coords = _build_electrode_coords()
    p_atoms = list(range(0, 52))
    n_atoms = list(range(52, 104))
    si4 = [Silicon] * _N_ATOMS_ELECTRODE
    si_central = [Silicon] * len(central_coords)

    L = BulkConfiguration(
        bravais_lattice=UnitCell(a_vec, b_vec, c_elec),
        elements=si4,
        cartesian_coordinates=elec_coords * Angstrom,
    )
    L.addTags("p_type", list(range(_N_ATOMS_ELECTRODE)))
    L.setExternalPotential(
        AtomicCompensationCharge([("p_type", -doping_per_atom)]))

    R = BulkConfiguration(
        bravais_lattice=UnitCell(a_vec, b_vec, c_elec),
        elements=si4,
        cartesian_coordinates=elec_coords * Angstrom,
    )
    R.addTags("n_type", list(range(_N_ATOMS_ELECTRODE)))
    R.setExternalPotential(
        AtomicCompensationCharge([("n_type", +doping_per_atom)]))

    central = BulkConfiguration(
        bravais_lattice=UnitCell(a_vec, b_vec, c_cen),
        elements=si_central,
        cartesian_coordinates=central_coords * Angstrom,
    )
    central.addTags("p_type", p_atoms)
    central.addTags("n_type", n_atoms)
    central.setExternalPotential(AtomicCompensationCharge([
        ("p_type", -doping_per_atom),
        ("n_type", +doping_per_atom),
    ]))

    device = DeviceConfiguration(
        central, [L, R],
        equivalent_electrode_lengths=[10.8612, 10.8612000000001] * Angstrom,
        transverse_electrode_repetitions=[[1, 1], [1, 1]],
    )
    device.addTags("p_type", p_atoms)
    device.addTags("n_type", n_atoms)

    hp = SlaterKosterHamiltonianParametrization(basis_set=Bassani.Si_Basis)
    nap = NumericalAccuracyParameters(
        k_point_sampling=MonkhorstPackGrid(4, 4, 1))
    icp = IterationControlParameters(max_steps=200, tolerance=1e-5)
    eq_contour = OzakiContour(number_of_poles=64)
    cpars = ContourParameters(equilibrium_contour=eq_contour,
                               method=SingleContour())
    dap = DeviceAlgorithmParameters(
        self_energy_calculator_real=RecursionSelfEnergy(),
        self_energy_calculator_complex=RecursionSelfEnergy(),
        equilibrium_method=GreensFunction(),
        store_grids=None,
    )
    calc = DeviceSemiEmpiricalCalculator(
        hamiltonian_parametrization=hp,
        numerical_accuracy_parameters=nap,
        iteration_control_parameters=icp,
        device_algorithm_parameters=dap,
        contour_parameters=cpars,
        checkpoint_handler=NoCheckpointHandler,
    )
    device.setCalculator(calc)
    print("Running device SCF...")
    device.update()
    print("  device SCF done.")
    return device


def main():
    device = _build_device()

    kpts = np.load("/home/nandan_diwan/Desktop/NEGF_project/"
                   "Berkeley-Transport-Simulator/src/DFT_data/"
                   "TB_pn_junction_2e19/kpoints_xy.npy")
    n_k = kpts.shape[0]
    nz = 16
    kz_grid = np.arange(nz) / float(nz)

    n_per = 40   # 4 atoms x 10 orbitals
    n_principal = 80   # 2 unit cells

    out = {}
    for side, contrib in [("L", Left), ("R", Right)]:
        H_lead_kstack = np.zeros((n_k, n_principal, n_principal),
                                  dtype=np.complex128)
        V_lead_kstack = np.zeros((n_k, n_principal, n_principal),
                                  dtype=np.complex128)
        S_lead_kstack = np.zeros((n_k, n_principal, n_principal),
                                  dtype=np.complex128)
        SV_lead_kstack = np.zeros((n_k, n_principal, n_principal),
                                   dtype=np.complex128)

        for ik in range(n_k):
            kx = float(kpts[ik, 0])
            ky = float(kpts[ik, 1])
            H_at_kz = np.zeros((nz, n_per, n_per), dtype=np.complex128)
            S_at_kz = np.zeros((nz, n_per, n_per), dtype=np.complex128)
            for iz, kz in enumerate(kz_grid):
                kpt = (kx, ky, kz)
                Hobj, Sobj = calculateElectrodeHamiltonianAndOverlap(
                    device, contribution=contrib, kpoint=kpt)
                Harr = _to_numpy_eV(Hobj)
                Sarr = np.array(Sobj)
                if Harr.ndim == 3:
                    Harr = Harr[0] if Harr.shape[0] in (1, 2) else Harr[..., 0]
                if Sarr.ndim == 3:
                    Sarr = Sarr[0] if Sarr.shape[0] in (1, 2) else Sarr[..., 0]
                H_at_kz[iz] = Harr
                S_at_kz[iz] = Sarr
            H_R0 = H_at_kz.mean(axis=0)
            phase = np.exp(-2j*np.pi*kz_grid)[:, None, None]
            H_R1 = (H_at_kz * phase).mean(axis=0)
            S_R0 = S_at_kz.mean(axis=0)
            S_R1 = (S_at_kz * phase).mean(axis=0)

            alpha = np.zeros((n_principal, n_principal), dtype=np.complex128)
            alpha[:n_per, :n_per] = H_R0
            alpha[n_per:, n_per:] = H_R0
            alpha[:n_per, n_per:] = H_R1
            alpha[n_per:, :n_per] = H_R1.conj().T
            beta = np.zeros((n_principal, n_principal), dtype=np.complex128)
            beta[n_per:, :n_per] = H_R1
            S_alpha = np.zeros((n_principal, n_principal), dtype=np.complex128)
            S_alpha[:n_per, :n_per] = S_R0
            S_alpha[n_per:, n_per:] = S_R0
            S_alpha[:n_per, n_per:] = S_R1
            S_alpha[n_per:, :n_per] = S_R1.conj().T
            S_beta = np.zeros((n_principal, n_principal), dtype=np.complex128)
            S_beta[n_per:, :n_per] = S_R1

            H_lead_kstack[ik] = alpha
            V_lead_kstack[ik] = beta
            S_lead_kstack[ik] = S_alpha
            SV_lead_kstack[ik] = S_beta

            if ik == 0:
                print(f"\n[{side}] k={kpts[ik]}:")
                print(f"  H_R0 diag: {np.real(np.diag(H_R0))[:5]} ...")
                print(f"  ||H_R1|| = {np.linalg.norm(H_R1):.4e}")
                print(f"  alpha[0:40,0:40] - alpha[40:80,40:80] = "
                      f"{np.linalg.norm(alpha[:40,:40] - alpha[40:,40:]):.4e}  "
                      f"(should be 0)")

        out[f"H_lead_{side}_kstack"] = H_lead_kstack
        out[f"V_lead_{side}_kstack"] = V_lead_kstack
        out[f"S_lead_{side}_kstack"] = S_lead_kstack
        out[f"SV_lead_{side}_kstack"] = SV_lead_kstack

    out_dir = "/tmp/qatk_lead_principal"
    os.makedirs(out_dir, exist_ok=True)
    for name, arr in out.items():
        np.save(os.path.join(out_dir, f"{name}.npy"), arr)
    np.save(os.path.join(out_dir, "kpoints_xy.npy"), kpts)
    print(f"\nSaved -> {out_dir}")


if __name__ == "__main__":
    sys.exit(main() or 0)
