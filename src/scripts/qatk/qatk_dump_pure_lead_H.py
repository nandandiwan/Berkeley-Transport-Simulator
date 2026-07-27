"""Extract the PURE-BULK lead Hamiltonian (no central-region Hartree
relaxation tail).

H_left_kstack stored in DFT_data was extracted via
``calculateElectrodeHamiltonianAndOverlap(device, contribution=Left)``,
which returns the lead-as-extended-into-the-device.  This includes a
~3 mV Hartree relaxation tail from the central region, breaking
translational invariance: cell 0 != cell 1.

For Sancho-Rubio, the principal-cell Hamiltonian must be translation-
invariant (the iteration assumes H[i,i] is the SAME for every i).

Here we build a pure-bulk lead by:
    1. Building just the L electrode BulkConfiguration (4 atoms,
       p-type AtomicCompensationCharge, no central region attached).
    2. Running its SCF in isolation.
    3. Calling calculateHamiltonianAndOverlap on it.
    4. Tiling to the principal-cell size (8 atoms = 80 orbs) by
       reusing the calculator's k-grid.

Output:
    /tmp/qatk_pure_lead_L/H_lead_L_kstack.npy   (n_k, 80, 80)
    /tmp/qatk_pure_lead_L/V_lead_L_kstack.npy   (n_k, 80, 80)
        the inter-cell coupling at each k (lead bulk only)
"""
from __future__ import absolute_import

import os
import sys
import numpy as np
from NanoLanguage import *


_LATTICE_A_ANG = 3.8400140859116654
_LATTICE_C_ELECTRODE_ANG = 5.4306
_N_ATOMS_ELECTRODE = 4

_ELEC_COORDS = [
    [1.920007042956, 0.0, 0.678825],
    [1.920007042956, 1.920007042956, 2.036475],
    [0.0, 1.920007042956, 3.394125],
    [0.0, 0.0, 4.751775],
]


def _to_numpy_eV(arr):
    return np.array(arr.inUnitsOf(eV))


def _build_lead(doping_per_atom, tag):
    a_vec = [_LATTICE_A_ANG, 0.0, 0.0] * Angstrom
    b_vec = [0.0, _LATTICE_A_ANG, 0.0] * Angstrom
    c_vec = [0.0, 0.0, _LATTICE_C_ELECTRODE_ANG] * Angstrom
    si4 = [Silicon] * _N_ATOMS_ELECTRODE
    elec = BulkConfiguration(
        bravais_lattice=UnitCell(a_vec, b_vec, c_vec),
        elements=si4,
        cartesian_coordinates=np.asarray(_ELEC_COORDS) * Angstrom,
    )
    elec.addTags(tag, list(range(_N_ATOMS_ELECTRODE)))
    elec.setExternalPotential(
        AtomicCompensationCharge([(tag, doping_per_atom)]))
    return elec


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--side", choices=["L", "R"], required=True)
    p.add_argument("--concentration", type=float, default=2.0e19)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    cm3 = 1.0e-24
    atom_volume_cm3 = (_LATTICE_A_ANG**2 * _LATTICE_C_ELECTRODE_ANG /
                       _N_ATOMS_ELECTRODE) * cm3
    doping_per_atom = float(args.concentration * atom_volume_cm3)
    if args.side == "L":
        doping = -doping_per_atom
        tag = "p_type"
    else:
        doping = +doping_per_atom
        tag = "n_type"

    if processIsMaster():
        print(f"Pure lead {args.side} bulk SCF, doping = {doping:+.4e} e/atom")

    elec = _build_lead(doping, tag)
    hp = SlaterKosterHamiltonianParametrization(basis_set=Bassani.Si_Basis)
    nap = NumericalAccuracyParameters(
        k_point_sampling=MonkhorstPackGrid(4, 4, 100))
    icp = IterationControlParameters(max_steps=200, tolerance=1e-5)
    calc = LCAOCalculator(
        hamiltonian_parametrization=hp,
        numerical_accuracy_parameters=nap,
        iteration_control_parameters=icp,
        checkpoint_handler=NoCheckpointHandler,
    )
    elec.setCalculator(calc)
    elec.update()
    if processIsMaster():
        print("  bulk SCF done.")

    # Read the central-region's transverse k-grid
    kpts = np.load("/home/nandan_diwan/Desktop/NEGF_project/"
                   "Berkeley-Transport-Simulator/src/DFT_data/"
                   "TB_pn_junction_2e19/kpoints_xy.npy")
    n_k = kpts.shape[0]

    # The lead's principal cell = 2 z-unit-cells of the electrode's bulk
    # H_lead per principal cell at (kx,ky,kz=0): we need the BULK H + V
    # Use kz=0.0 for the on-site (alpha) and kz=0.5 for V/V^dag pieces:
    # For a 1D periodic chain, H(kz) = alpha + V e^{i kz} + V^dag e^{-i kz}
    # So alpha = (H(kz=0) + H(kz=0.5)) / 2 - V*cos(0) terms... too complex.
    # Simpler: use Bloch theorem to extract H[0,0] (4-atom on-site) and V[4,0]
    # by Fourier transform over kz on a fine grid.

    # We simply call calculateHamiltonianAndOverlap at multiple kz values
    # and Fourier-back-transform to get the real-space bulk matrix elements.
    nz = 16
    kz_grid = np.arange(nz) / nz   # kz fractional coords in [0, 1)
    # H_per_unit (4-atom = 40-orb) at each (kx, ky) is the on-site for the
    # 4-atom unit cell; the 'principal cell' (8-atom) is 2 stacked along z.

    n_per = 40   # 4 atoms x 10 orbs
    n_principal = 80  # 2 unit cells

    H_lead_kstack = np.zeros((n_k, n_principal, n_principal),
                              dtype=np.complex128)
    V_lead_kstack = np.zeros((n_k, n_principal, n_principal),
                              dtype=np.complex128)

    for ik in range(n_k):
        kx, ky = float(kpts[ik, 0]), float(kpts[ik, 1])
        # Sample H at multiple kz, Fourier back-transform to get the real-space
        # 4x4 (in cells) lead matrix elements
        H_at_kz = np.zeros((nz, n_per, n_per), dtype=np.complex128)
        for iz, kz in enumerate(kz_grid):
            kpt = (kx, ky, kz)
            H_arr, _ = calculateHamiltonianAndOverlap(elec, kpoint=kpt)
            H_arr = _to_numpy_eV(H_arr)
            if H_arr.ndim == 3:
                H_arr = H_arr[0] if H_arr.shape[0] in (1, 2) else H_arr[..., 0]
            H_at_kz[iz] = H_arr
        # FFT to real-space cells: H(R) = (1/N) sum_kz H(kz) exp(-2 pi i kz R)
        # only need R = 0 (on-site) and R = 1 (NN) for principal-cell construction
        H_R0 = H_at_kz.mean(axis=0)
        H_R1 = (H_at_kz * np.exp(-2j*np.pi*kz_grid[:, None, None])).mean(axis=0)
        # principal cell (80-orb) is 2 stacked unit cells:
        # alpha_principal[0:40,0:40]   = H_R0
        # alpha_principal[0:40,40:80]  = H_R1
        # alpha_principal[40:80,0:40]  = H_R1.conj().T
        # alpha_principal[40:80,40:80] = H_R0
        # V_principal is the principal-cell-to-next-principal-cell coupling:
        # in real space H[2,0] = 0 (NN only), H[2,1] = 0, so V = 0 ?
        # For NN coupling between unit cells, principal cell <-> next has only
        # the H_R1 term: V[40:80, 0:40] = H_R1, rest zero.
        alpha = np.zeros((n_principal, n_principal), dtype=np.complex128)
        alpha[:n_per, :n_per] = H_R0
        alpha[n_per:, n_per:] = H_R0
        alpha[:n_per, n_per:] = H_R1
        alpha[n_per:, :n_per] = H_R1.conj().T
        Vp = np.zeros((n_principal, n_principal), dtype=np.complex128)
        Vp[n_per:, :n_per] = H_R1   # principal-cell-to-next coupling
        H_lead_kstack[ik] = alpha
        V_lead_kstack[ik] = Vp

    if processIsMaster():
        np.save(os.path.join(args.output_dir, f"H_lead_{args.side}_kstack.npy"),
                H_lead_kstack)
        np.save(os.path.join(args.output_dir, f"V_lead_{args.side}_kstack.npy"),
                V_lead_kstack)
        print(f"  Saved -> {args.output_dir}")
        print(f"  H_lead shape: {H_lead_kstack.shape}")


if __name__ == "__main__":
    sys.exit(main() or 0)
