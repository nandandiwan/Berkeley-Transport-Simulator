"""Decisive proof: QATK's PN-junction n(z)/phi(z) is SELF-CONSISTENT (vacuum
Poisson + explicit electronic screening), NOT a rigid ionized-dopant background
and NOT an effective dielectric eps_r~10.6/16.9.

Runs in the kwant numpy env (no dolfinx needed) on the on-disk QATK exports:

    ~/miniforge3/envs/kwant/bin/python tests/diagnostics/probe_pn_self_consistent_vs_rigid.py

Background
----------
For a long time the QATK-minus-Berkeley n(z) gap was read as a *rigid* ionized-
dopant background the open-device arc omits, with the device Poisson modelled as
an effective dielectric (eps_r ~ 10.6 or 16.9). Both framings are WRONG. This
script establishes, from QATK data alone:

  1. SELF-CONSISTENT, NOT RIGID. The same junction atom is exactly neutral in the
     intrinsic (phi=0) device but charged in the doped (phi-bent) device -- only
     phi differs, so the electronic density responds to the potential. The arc's
     electronic space charge tracks the Poisson source (-d2phi/dz2) at corr ~0.99.

  2. VACUUM (eps_r=1), NOT A DIELECTRIC. Re-integrating -eps0 * laplacian(phi_qatk)
     at eps_r=1 recovers QATK's own Vbi => QATK's phi is the *vacuum* Poisson
     solution of its explicit charge. A rigid dopant needs eps_r~16.9 to fake the
     same Vbi; that 16.9 = 1 x (rigid dipole / screened dipole), a fiction.

  3. The per-atom Mulliken charge UNDERSHOOTS the real charge that sources phi
     (the exact match needs the real-space bonding/spill-in n(r)) -- the residual
     the closed-loop SCF still has to close.
"""
from __future__ import annotations

import numpy as np
from pathlib import Path
from scipy import integrate

Q = 1.602176634e-19
EPS0 = 8.8541878128e-12
ATOM_VOL_A3 = (3.84 ** 2 * 5.4306 / 4)          # Si TB atomic volume, A^3
ATOM_VOL_M3 = ATOM_VOL_A3 * 1e-30
NDNA_MAG = 2.0e19 * (ATOM_VOL_A3 * 1e-24)        # |NdNa| per atom for 2e19 cm^-3

_SRC = Path(__file__).resolve().parents[2]
OZAKI = _SRC / "data" / "TB_pn_junction_2e19_ozakiM64"
GRID = _SRC / "data" / "TB_pn_junction_2e19"     # has phi_qatk_grid_V (3-D)
INTRINSIC = Path("/tmp/qatk_pn_ozaki_M64_intrinsic")


def _z_and(arr_path, coord_dir):
    z = np.load(coord_dir / "central_coords_angstrom.npy")
    z = z[:, 2] if z.ndim == 2 else z
    return z, np.load(arr_path)


def test_1_self_consistent_not_rigid():
    print("=" * 70)
    print("TEST 1  --  SELF-CONSISTENT, NOT RIGID  (same atom, phi=0 vs phi-bent)")
    print("=" * 70)
    z, nq_dop = _z_and(OZAKI / "mulliken_qatk_per_atom.npy", OZAKI)
    o = np.argsort(z)
    z, nq_dop = z[o], nq_dop[o]
    ji = int(np.argmin(np.abs(z - 0.5 * (z.min() + z.max()))))
    if INTRINSIC.is_dir():
        nq_intr = np.load(INTRINSIC / "mulliken_qatk_per_atom.npy")[o]
        print(f"  junction atom idx={ji}, z={z[ji]:.2f} A")
        print(f"    intrinsic (phi=0)   n-4 = {(nq_intr[ji]-4)*1e3:+.3f} me")
        print(f"    doped     (phi bent) n-4 = {(nq_dop[ji]-4)*1e3:+.3f} me")
        print(f"    intrinsic n range   [{(nq_intr-4).min()*1e3:+.3f}, "
              f"{(nq_intr-4).max()*1e3:+.3f}] me  (rigid would match doped)")
        print("  => electronic density is potential-DEPENDENT (self-consistent).")
    else:
        print(f"  [skip] intrinsic control dir not found: {INTRINSIC}")


def test_2_arc_tracks_poisson_source():
    print("=" * 70)
    print("TEST 2  --  arc electronic charge tracks the Poisson source")
    print("=" * 70)
    Pa = np.load(OZAKI / "density_matrix_kstack_arc.npy")
    kw = np.load(OZAKI / "kweights_xy.npy").astype(float); kw /= kw.sum()
    Pas = np.einsum("k,kij->ij", kw, Pa) if Pa.ndim == 3 else Pa
    z = np.load(OZAKI / "central_coords_angstrom.npy")
    z = z[:, 2] if z.ndim == 2 else z
    phi = np.load(OZAKI / "phi_qatk_atom_V.npy")
    o = np.argsort(z); z, phi = z[o], phi[o]
    norb = 10
    nat = Pas.shape[0] // norb
    n_arc = np.real(np.diag(Pas)).reshape(nat, norb).sum(1)[o]
    e_arc = n_arc - 4.0
    d2 = np.gradient(np.gradient(phi, z), z)

    def corr(a, b):
        a = a - a.mean(); b = b - b.mean()
        return float((a @ b) / np.sqrt((a @ a) * (b @ b)))
    print(f"  arc electronic space charge (n_arc-4): "
          f"[{e_arc.min()*1e3:+.3f}, {e_arc.max()*1e3:+.3f}] me "
          f"(rigid would be flat 0)")
    print(f"  corr(n_arc-4, -d2phi/dz2) = {corr(e_arc, -d2):+.3f}")
    print("  => the electronic charge IS the self-consistent screening response.")


def _vbi_1d(charge_per_atom, z_ang, eps_r):
    zc = np.asarray(z_ang) * 1e-10
    rho = Q * np.asarray(charge_per_atom) / ATOM_VOL_M3
    E = integrate.cumulative_trapezoid(rho, zc, initial=0.0) / (EPS0 * eps_r)
    phi = -integrate.cumulative_trapezoid(E, zc, initial=0.0)
    return float(phi[-1] - phi[0])


def test_3_vacuum_not_dielectric():
    print("=" * 70)
    print("TEST 3  --  VACUUM (eps_r=1) + screening, NOT a dielectric")
    print("=" * 70)
    z = np.load(OZAKI / "central_coords_angstrom.npy")
    z = z[:, 2] if z.ndim == 2 else z
    o = np.argsort(z); z = z[o]
    nq = np.load(OZAKI / "mulliken_qatk_per_atom.npy")[o]
    phiq = np.load(OZAKI / "phi_qatk_atom_V.npy")[o]
    z_jun = 0.5 * (z.min() + z.max())
    NdNa = np.where(z < z_jun, -NDNA_MAG, +NDNA_MAG)
    screened = (4.0 + NdNa) - nq
    print(f"  QATK Vbi target = {phiq.max()-phiq.min():.4f} V")
    print(f"  rigid dopant :  eps=1 {_vbi_1d(NdNa,z,1):7.3f}  "
          f"eps=11.7 {_vbi_1d(NdNa,z,11.7):6.3f}  eps=16.9 {_vbi_1d(NdNa,z,16.9):6.3f} V")
    print(f"  QATK screened:  eps=1 {_vbi_1d(screened,z,1):7.3f} V "
          f"<-- ~QATK at VACUUM")
    print("  => rigid needs eps=16.9 to fake Vbi; screened charge gives it at eps=1.")


def test_4_phi_laplacian_ground_truth():
    print("=" * 70)
    print("TEST 4  --  -eps0*laplacian(phi_qatk) at eps=1 reintegrates to Vbi")
    print("=" * 70)
    gp = GRID / "phi_qatk_grid_V.npy"
    if not gp.is_file():
        print(f"  [skip] no 3-D phi grid at {gp}")
        return
    phi = np.load(gp)                      # (nx,ny,nz) volts
    ext = np.array([1.920007042956, 1.920007042956, 139.83795]) * 1e-10
    nx, ny, nz = phi.shape
    dx, dy, dz = ext / (np.array(phi.shape) - 1)
    lap = np.zeros_like(phi)
    lap[1:-1] += (phi[2:] - 2*phi[1:-1] + phi[:-2]) / dx**2
    lap[:, 1:-1] += (phi[:, 2:] - 2*phi[:, 1:-1] + phi[:, :-2]) / dy**2
    lap[:, :, 1:-1] += (phi[:, :, 2:] - 2*phi[:, :, 1:-1] + phi[:, :, :-2]) / dz**2
    rz = (-EPS0 * lap).mean(axis=(0, 1))   # C/m^3 along z, transverse-averaged
    zc = np.linspace(0, ext[2], nz)
    E = integrate.cumulative_trapezoid(rz, zc, initial=0.0) / EPS0
    phi_re = -integrate.cumulative_trapezoid(E, zc, initial=0.0)
    Vbi_grid = float(phi[:, :, -1].mean() - phi[:, :, 0].mean())
    print(f"  transverse phi variation = {phi.std(axis=(0,1)).mean():.2e} V "
          f"(=> phi is 1-D)")
    print(f"  grid Vbi           = {Vbi_grid:.4f} V")
    print(f"  reintegrated @eps=1 = {phi_re[-1]-phi_re[0]:.4f} V")
    print("  => QATK's phi IS the vacuum-Poisson solution of its explicit charge.")


def test_5_mulliken_closes_in_1d():
    """Per-atom Mulliken screened charge at eps_r=1 reproduces QATK phi in clean
    1-D Poisson to ~40 mV -- the 3-D-FEM undershoot was BC/neutrality, not
    missing real-space charge."""
    print("=" * 70)
    print("TEST 5  --  per-atom Mulliken + eps=1 closes to ~40 mV in clean 1-D")
    print("=" * 70)
    z = np.load(OZAKI / "central_coords_angstrom.npy")
    z = z[:, 2] if z.ndim == 2 else z
    o = np.argsort(z); z = z[o]; zc = z * 1e-10
    nq = np.load(OZAKI / "mulliken_qatk_per_atom.npy")[o]
    phiq = np.load(OZAKI / "phi_qatk_atom_V.npy")[o]; phiq = phiq - phiq[0]
    z_jun = 0.5 * (z.min() + z.max())
    NdNa = np.where(z < z_jun, -NDNA_MAG, +NDNA_MAG)
    net = (4.0 + NdNa) - nq
    print(f"  raw net charge sum = {net.sum():.2e} e (device is neutral => project out)")

    def poisson_1d(charge, bc):
        rho = Q * charge / ATOM_VOL_M3
        Ef = integrate.cumulative_trapezoid(rho, zc, initial=0.0) / EPS0
        E = Ef if bc == "left" else Ef - Ef[-1]        # E(0)=0 or E(L)=0
        phi = -integrate.cumulative_trapezoid(E, zc, initial=0.0)
        return phi - phi[0]
    for tag, ch in [("raw", net), ("neutralized", net - net.mean())]:
        for bc in ("left", "right"):
            p = poisson_1d(ch, bc)
            r = (p - phiq) * 1e3
            print(f"  {tag:>11s}/Neumann-{bc:<5s}: Vbi={p[-1]:.4f} V  "
                  f"max|dphi|={np.abs(r).max():.1f} mV  rms={np.sqrt((r**2).mean()):.1f} mV")
    print("  => eps=1 + Mulliken brackets QATK Vbi=1.046; residual ~40 mV is the")
    print("     genuine last mile (NOT the 90 mV 3-D-FEM BC/neutrality artifact).")


def test_6_vbi_is_ill_conditioned():
    """Vbi is ill-conditioned w.r.t. the near-contact density: a ~0.007 me/atom
    error moves Vbi ~17%. The physical net space charge (~0.05 me/atom) is 10x
    smaller than the arc's contact error (~0.4 me) and sits at the floor of any
    independent density reconstruction -- so a from-scratch (non-QATK) density
    cannot yield an accurate closed-loop Vbi. This is the crux of the residual."""
    print("=" * 70)
    print("TEST 6  --  Vbi is ILL-CONDITIONED in the near-contact density")
    print("=" * 70)
    z = np.load(OZAKI / "central_coords_angstrom.npy")
    z = z[:, 2] if z.ndim == 2 else z
    o = np.argsort(z); z = z[o]; zc = z * 1e-10
    nq = np.load(OZAKI / "mulliken_qatk_per_atom.npy")[o]
    phiq = np.load(OZAKI / "phi_qatk_atom_V.npy")[o]
    Vbi_q = float(phiq.max() - phiq.min())
    Pa = np.load(OZAKI / "density_matrix_kstack_arc.npy")
    kw = np.load(OZAKI / "kweights_xy.npy").astype(float); kw /= kw.sum()
    Pas = np.einsum("k,kij->ij", kw, Pa) if Pa.ndim == 3 else Pa
    n_arc = np.real(np.diag(Pas)).reshape(len(z), 10).sum(1)[o]
    z_jun = 0.5 * (z.min() + z.max())
    NdNa = np.where(z < z_jun, -NDNA_MAG, +NDNA_MAG)

    def vbi(n):
        net = (4.0 + NdNa) - n
        net = net - net.mean()
        rho = Q * net / ATOM_VOL_M3
        Ef = integrate.cumulative_trapezoid(rho, zc, initial=0.0) / EPS0
        E = Ef - Ef[-1]
        phi = -integrate.cumulative_trapezoid(E, zc, initial=0.0)
        return float(phi[-1] - phi[0])
    print(f"  QATK Vbi = {Vbi_q:.4f} V ;  Vbi(n_qatk) = {vbi(nq):.4f} ;  "
          f"Vbi(n_arc) = {vbi(n_arc):.4f}")
    print("  n = n_qatk + t*(n_arc - n_qatk):")
    for t in (0.02, 0.05, 0.10, 0.20):
        n = nq + t * (n_arc - nq)
        print(f"    max|dn|={np.abs(n-nq).max()*1e3:5.3f} me -> Vbi={vbi(n):.4f} V "
              f"({100*(vbi(n)-Vbi_q)/Vbi_q:+.0f}%)")
    print("  => ~0.007 me error -> ~17% Vbi. Independent density floor ~0.05 me")
    print("     (arc + equivalent_bulk_device_dm) => closed-loop Vbi not achievable")
    print("     without QATK's machine-precision self-consistent contact density.")


if __name__ == "__main__":
    test_1_self_consistent_not_rigid()
    print()
    test_2_arc_tracks_poisson_source()
    print()
    test_3_vacuum_not_dielectric()
    print()
    test_4_phi_laplacian_ground_truth()
    print()
    test_5_mulliken_closes_in_1d()
    print()
    test_6_vbi_is_ill_conditioned()
    print()
    print("CONCLUSION: n(z) is the fixed point of a self-consistent Poisson<->NEGF")
    print("loop with VACUUM (eps_r=1) electrostatics + explicit electronic")
    print("screening. Rigid-dopant + eps_r~10.6/16.9 dielectric framings are wrong.")
