"""QATK-style isolated electrode Poisson + NEGF SCF (RepeatedElectrode analogue).

Matches QuantumATK's ``_electrodeSCFLoopFunction`` workflow at the Berkeley
TB level:

  1. Build a periodic principal-layer electrode (8 Si atoms, uniform
     ``AtomicCompensationCharge`` = ``NdNa_per_atom``).
  2. Gummel loop: contour NEGF density (Ozaki / SemiCircle + Sancho-Rubio
     Sigma on a 2-PL periodic segment) coupled to a 1-D Poisson solve along
     the transport axis.
  3. Poisson source (same convention as the device driver):
         rho_fixed = NdNa,  n_input = n_total - (4 + NdNa)
     with ``n_total = 2 * sum_orbitals`` (both spins).

Unlike scalar ``solve_lead_bulk_scf`` brentq, this allows a spatial ``phi(z)``
to develop self-consistently. The converged ``phi_bulk_V`` is the mean
electrostatic potential over the principal layer (extension-averaged, as QATK
reports for ``phi(z)`` in the electrode).

Gauge: ``phi(z_min) = 0`` (left-electrode reference). For the right device
electrode, pass ``side='R'``; the converged mean phi is reported in the same
absolute gauge.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.linalg import solve_banded

from scipy.optimize import brentq

from lead_bulk_scf import (
    LeadBulkSCFResult,
    _atom_block_sum,
    _atom_offsets_for,
    _equilibrium_contour_for_method,
    _lead_negf_density_at_phi,
    _promote_lead_block_stacks,
    lead_negf_density_at_phi_orb,
)
from scf import SCFConfig, run_negf_poisson_scf

# QATK Si electrode unit cell (qatk_dump_pure_lead_H.py), tiled to 1 PL (8 atoms).
_LATTICE_A_ANG = 3.8400140859116654
_ELEC_COORDS_4 = np.asarray([
    [1.920007042956, 0.0, 0.678825],
    [1.920007042956, 1.920007042956, 2.036475],
    [0.0, 1.920007042956, 3.394125],
    [0.0, 0.0, 4.751775],
], dtype=float)

EPS_0 = 8.8541878128e-12   # F/m
# QATK's atomistic electrode bulk SCF solves the *vacuum* Poisson equation
# (div grad phi = -rho/eps0, eps_r = 1); it does NOT insert a phenomenological
# dielectric. Any effective screening emerges from the self-consistent
# electronic response. The periodic bulk electrode is charge-neutral by
# construction (AtomicCompensationCharge background exactly cancels the ionized
# dopant), so phi_bulk = 0 at the fixed point independent of eps_r -- but the
# faithful QATK replication uses vacuum. (11.7 is kept only as the legacy
# device-continuum value; do not use it for the electrode.)
EPS_R_VACUUM = 1.0
EPS_R = 11.7  # legacy device value; electrode SCF uses EPS_R_VACUUM
E_CHARGE = 1.602176634e-19


@dataclass
class IsolatedElectrodeSCFResult:
    """Converged isolated-electrode Poisson+NEGF state."""

    side: str
    phi_atom_V: np.ndarray
    phi_bulk_V: float
    n_atom_total: np.ndarray
    n_bulk_orb: np.ndarray
    n_bulk_atom_spin: np.ndarray
    target_n_total_per_atom: float
    achieved_n_total_per_atom: float
    NdNa_per_atom: float
    n_neutral_total_per_atom: float
    iters: int
    scf_history: dict = field(default_factory=dict)
    z_atom_angstrom: np.ndarray | None = None
    density_method: str = "negf_ozaki"

    def to_lead_bulk_result(self) -> LeadBulkSCFResult:
        """Adapter for ``LeadBulkBC`` / device drivers."""
        n0_spin = 0.5 * float(self.n_neutral_total_per_atom)
        target_spin = 0.5 * float(self.target_n_total_per_atom)
        achieved_spin = 0.5 * float(self.achieved_n_total_per_atom)
        return LeadBulkSCFResult(
            side=str(self.side),
            phi_bulk_V=float(self.phi_bulk_V),
            n_bulk_orb=np.asarray(self.n_bulk_orb, dtype=float),
            n_bulk_atom=np.asarray(self.n_bulk_atom_spin, dtype=float),
            target_n_per_atom=target_spin,
            achieved_n_per_atom=achieved_spin,
            iters=int(self.iters),
            bracket=(0.0, 0.0),
            eta=0.0,
            energy_window=(0.0, 0.0),
            n0_neutral_per_atom=n0_spin,
            NdNa_per_atom=float(self.NdNa_per_atom),
            n_neutral_orb=None,
        )


def principal_layer_coords_angstrom(n_cells: int = 2) -> np.ndarray:
    """Cartesian coords for ``n_cells`` stacked 4-atom electrode unit cells."""
    if n_cells < 1:
        raise ValueError("n_cells must be >= 1")
    c_len = 5.4306
    out = []
    for ic in range(n_cells):
        block = _ELEC_COORDS_4.copy()
        block[:, 2] += ic * c_len
        out.append(block)
    return np.vstack(out)


def _area_xy_m2_from_metadata(metadata: dict, n_atoms: int,
                               z_atom: np.ndarray) -> float:
    atom_volume_A3 = float(metadata["atom_volume_angstrom3"])
    extent_z = float(z_atom.max() - z_atom.min())
    if extent_z <= 0.0:
        raise ValueError("z_atom extent must be positive")
    area_xy_A2 = atom_volume_A3 * n_atoms / extent_z
    return area_xy_A2 * 1.0e-20


def solve_poisson_1d_electrode(
    z_atom: np.ndarray,
    n_atom_total: np.ndarray,
    NdNa_atom: np.ndarray,
    *,
    area_xy_m2: float,
    n_grid: int = 256,
    BC_L_V: float = 0.0,
    BC_R_V: float | None = None,
    periodic: bool = False,
    eps_r: float = EPS_R_VACUUM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1-D Poisson for the electrode slab.

    Source: ``dq = NdNa - (n_total - 4)`` electrons/atom (QATK convention),
    where ``n_total`` is the QATK-convention Mulliken population that already
    includes the rigid ``NdNa`` compensation electrons. At charge neutrality
    (``n_total = 4 + NdNa``) the source vanishes, so ``phi = 0``.

    ``eps_r`` defaults to vacuum (1.0), matching QATK's atomistic electrode
    Poisson. Open slab (``periodic=False``): Dirichlet at ``z_min`` = ``BC_L_V``;
    Dirichlet at ``z_max`` = ``BC_R_V`` when given, else Neumann ``dphi/dz=0``
    (open face toward the semi-infinite lead / device).
    Returns ``(phi_grid, z_grid, phi_atom)`` in volts.
    """
    z_atom = np.asarray(z_atom, dtype=float)
    n_atom_total = np.asarray(n_atom_total, dtype=float)
    NdNa_atom = np.asarray(NdNa_atom, dtype=float)
    if z_atom.shape[0] != n_atom_total.shape[0]:
        raise ValueError("z_atom and n_atom_total length mismatch")

    z_min, z_max = float(z_atom.min()), float(z_atom.max())
    if periodic:
        z_grid = np.linspace(z_min, z_max, int(n_grid), endpoint=False)
    else:
        z_grid = np.linspace(z_min, z_max, int(n_grid))
    dz = float(z_grid[1] - z_grid[0])

    dq_atom = NdNa_atom - (n_atom_total - 4.0)
    sigma = max(0.5 * float(np.median(np.diff(np.sort(z_atom)))), 0.3)
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma)
    norm = 1.0 / (np.sqrt(2.0 * np.pi) * sigma)
    rho_z = np.zeros(z_grid.shape[0], dtype=float)
    for ia in range(z_atom.size):
        rho_z += dq_atom[ia] * norm * np.exp(
            -(z_grid - z_atom[ia]) ** 2 * inv_2sig2)

    rho_Cm3 = -rho_z / area_xy_m2 * E_CHARGE / 1.0e-10
    dz_m = dz * 1.0e-10
    rhs = -dz_m * dz_m * rho_Cm3 / (EPS_0 * float(eps_r))

    if periodic:
        n = rhs.size
        k = 2.0 * np.pi * np.fft.fftfreq(n, d=dz_m)
        rho_k = np.fft.fft(rhs)
        phi_k = np.zeros(n, dtype=np.complex128)
        mask = np.abs(k) > 1.0e-30
        phi_k[mask] = rho_k[mask] / (k[mask] ** 2)
        phi_k[0] = 0.0
        phi_grid = np.real(np.fft.ifft(phi_k))
        phi_grid -= phi_grid[0]
    else:
        n = rhs.size
        ab = np.zeros((3, n))
        ab[0, 1:] = 1.0
        ab[1, :] = -2.0
        ab[2, :-1] = 1.0
        rhs = rhs.copy()
        # Left: Dirichlet phi = BC_L_V
        rhs[0] = float(BC_L_V)
        ab[1, 0] = 1.0
        ab[0, 1] = 0.0
        ab[2, 0] = 0.0
        if BC_R_V is not None:
            # Right: Dirichlet phi = BC_R_V
            rhs[-1] = float(BC_R_V)
            ab[1, -1] = 1.0
            ab[0, -1] = 0.0
            ab[2, -2] = 0.0
        else:
            # Right: Neumann dphi/dz = 0  =>  phi[n-1] - phi[n-2] = 0
            ab[1, -1] = -1.0
            ab[2, -2] = 1.0
            ab[0, -1] = 0.0
            rhs[-1] = 0.0
        phi_grid = solve_banded((1, 1), ab, rhs)

    phi_atom = np.interp(z_atom, z_grid, phi_grid)
    return phi_grid, z_grid, phi_atom


_QATK_SEMICIRCLE_DUMP = Path("/tmp/qatk_semicircle_dump")


def default_electrode_density_method() -> str:
    """QATK production electrode SCF uses SemiCircle; fall back to Ozaki."""
    if (_QATK_SEMICIRCLE_DUMP / "qatk_contour_E_eV.npy").is_file():
        return "negf_semicircle"
    return "negf_ozaki"


def electrode_blocks_for_side(
    side: str,
    blocks: dict,
    kweights: np.ndarray,
    pure_bulk_dir: str | Path | None = None,
):
    """Per-side principal-layer blocks (QATK equivalent-bulk Hamiltonian).

    When ``pure_bulk_dir`` is set, load the translation-invariant isolated
    electrode H from ``qatk_dump_pure_lead_H`` / ``qatk_dump_lead_principal``
    for that side (L for p-type, R for n-type). Otherwise use the device
    export for that lead.
    """
    tag = "L" if str(side).upper().startswith("L") else "R"
    if pure_bulk_dir is not None:
        return load_pure_bulk_blocks(tag, pure_bulk_dir)
    H00, H01, H10, S00, S01, S10 = blocks[tag]
    return (H00, H01, H10, S00, S01, S10), np.asarray(kweights, dtype=float)


def load_pure_bulk_blocks(side: str, pure_dir: str | Path = "/tmp/qatk_lead_principal"):
    """Load translation-invariant principal-cell blocks from QATK dump."""
    pure = Path(pure_dir)
    tag = "L" if str(side).upper().startswith("L") else "R"
    H00 = np.load(pure / f"H_lead_{tag}_kstack.npy")
    H01 = np.load(pure / f"V_lead_{tag}_kstack.npy")
    S00 = np.load(pure / f"S_lead_{tag}_kstack.npy")
    S01 = np.load(pure / f"SV_lead_{tag}_kstack.npy")
    kw = np.load(pure / "kpoints_xy.npy")
    if kw.ndim == 2:
        kw = np.full(kw.shape[0], 1.0 / kw.shape[0])
    H10 = np.conjugate(np.swapaxes(H01, -1, -2))
    S10 = np.conjugate(np.swapaxes(S01, -1, -2))
    return (H00, H01, H10, S00, S01, S10), kw


def _run_bulk_uniform_brentq(
    *,
    side,
    NdNa_per_atom,
    mu_lead_eV,
    H00_k, H01_k, H10_k, S00_k, S01_k, S10_k,
    kweights,
    z_atom,
    orbs_per_atom,
    n_lead,
    n_atoms,
    target_n_total,
    NdNa_atom,
    contour_E,
    contour_W,
    baseline,
    hermitise,
    density_method,
    phi_bracket,
    xtol,
    verbose,
) -> IsolatedElectrodeSCFResult:
    """Charge-neutral scalar phi via brentq (infinite periodic bulk electrode)."""
    offs = _atom_offsets_for(n_lead, None, orbs_per_atom)
    calls = {"n": 0}

    def residual(phi_V: float) -> float:
        calls["n"] += 1
        n_orb = _lead_negf_density_at_phi(
            float(phi_V),
            H00_k=H00_k, H01_k=H01_k, H10_k=H10_k,
            S00_k=S00_k, S01_k=S01_k, S10_k=S10_k,
            kweights=kweights,
            contour_E=contour_E,
            contour_W=contour_W,
            baseline_per_orbital=baseline,
            hermitise=hermitise,
        )[:n_lead]
        n_atom_spin = _atom_block_sum(n_orb, offs)
        n_atom_total = 2.0 * n_atom_spin
        return float(np.mean(n_atom_total) - target_n_total)

    phi_lo, phi_hi = float(phi_bracket[0]), float(phi_bracket[1])
    f_lo, f_hi = residual(phi_lo), residual(phi_hi)
    if f_lo * f_hi > 0.0:
        raise RuntimeError(
            f"phi bracket [{phi_lo}, {phi_hi}] V does not bracket neutrality "
            f"for NdNa={NdNa_per_atom:+.3e}/atom: "
            f"residual_lo={f_lo:+.3e}, residual_hi={f_hi:+.3e}")
    if verbose:
        print(f"  isolated electrode {side}: brentq on Ozaki NEGF "
              f"(NdNa={NdNa_per_atom:+.3e}/atom, target n={target_n_total:.6f})")
    phi_star = brentq(residual, phi_lo, phi_hi, xtol=float(xtol))
    n_orb = _lead_negf_density_at_phi(
        float(phi_star),
        H00_k=H00_k, H01_k=H01_k, H10_k=H10_k,
        S00_k=S00_k, S01_k=S01_k, S10_k=S10_k,
        kweights=kweights,
        contour_E=contour_E,
        contour_W=contour_W,
        baseline_per_orbital=baseline,
        hermitise=hermitise,
    )[:n_lead]
    n_atom_spin = _atom_block_sum(n_orb, offs)
    n_atom_total = 2.0 * n_atom_spin
    phi_atom = np.full(n_atoms, float(phi_star), dtype=float)
    if verbose:
        print(f"    phi_bulk = {phi_star*1000:+.2f} mV  "
              f"n = {np.mean(n_atom_total):.6f} e/atom  "
              f"brentq evals = {calls['n']}")
    return IsolatedElectrodeSCFResult(
        side=str(side),
        phi_atom_V=phi_atom,
        phi_bulk_V=float(phi_star),
        n_atom_total=n_atom_total,
        n_bulk_orb=n_orb,
        n_bulk_atom_spin=n_atom_spin,
        target_n_total_per_atom=target_n_total,
        achieved_n_total_per_atom=float(np.mean(n_atom_total)),
        NdNa_per_atom=float(NdNa_per_atom),
        n_neutral_total_per_atom=4.0,
        iters=int(calls["n"]),
        scf_history={"mode": "bulk_uniform_brentq"},
        z_atom_angstrom=z_atom,
        density_method=str(density_method),
    )


def _bulk_kz_band_density_orb(
    H00_k, H01_k, kweights, mu_eV, KT_eV, *, n_kz: int = 100,
    phi_shift_V: float = 0.0,
) -> np.ndarray:
    """Per-spin per-orbital electronic density of the *periodic bulk* electrode.

    This is exactly what QATK's electrode ``BulkConfiguration`` computes: the band
    occupation integrated over the full 3-D Brillouin zone,

        n_mu = sum_k w_k (1/N_kz) sum_kz sum_n f(eps_n(k,kz)) |<mu|psi_n(k,kz)>|^2 ,

    with H(k,kz) = H00(k) + H01(k) e^{i kz} + H01(k)^dag e^{-i kz} - phi_shift * I.
    No lead self-energy is needed (a periodic bulk is not an open device); the caller
    applies the spin factor of 2. Matches the QATK MonkhorstPack(4,4,100) transport-
    direction sampling used for the reference electrodes.
    """
    H00_k = np.asarray(H00_k)
    H01_k = np.asarray(H01_k)
    nk, N, _ = H00_k.shape
    kw = np.asarray(kweights, dtype=float)
    kw = kw / kw.sum()
    kzs = np.linspace(-np.pi, np.pi, int(n_kz), endpoint=False)
    phases = np.exp(1j * kzs)
    shift = float(phi_shift_V) * np.eye(N)
    n_orb = np.zeros(N, dtype=float)
    for ik in range(nk):
        h0 = H00_k[ik] - shift
        v = H01_k[ik]
        vh = v.conj().T
        acc = np.zeros(N, dtype=float)
        for ph in phases:
            Hk = h0 + v * ph + vh * ph.conjugate()
            Hk = 0.5 * (Hk + Hk.conj().T)
            w, V = np.linalg.eigh(Hk)
            f = 1.0 / (1.0 + np.exp(np.clip((w - mu_eV) / KT_eV, -40.0, 40.0)))
            acc += (np.abs(V) ** 2) @ f
        n_orb += kw[ik] * acc / len(kzs)
    return n_orb


def _run_qatk_bulk_rigid_compensation(
    *,
    side,
    NdNa_per_atom,
    mu_lead_eV,
    H00_k, H01_k,
    kweights,
    z_atom,
    orbs_per_atom,
    n_lead,
    n_atoms,
    NdNa_atom,
    KT_eV,
    n_kz,
    density_method,
    verbose,
) -> IsolatedElectrodeSCFResult:
    """QATK ``RepeatedElectrode`` electrode state: neutral periodic bulk at
    ``phi_bulk = 0`` with the ionized dopant added as a RIGID background.

    Verified against QATK ``/tmp/qatk_electrode_bulk_scf``: each isolated electrode
    converges to ``phi_bulk = 0`` (|phi| ~ 1e-32 V) with Mulliken ``n = 4 + NdNa``
    (p: 3.99960, n: 4.00040), and the QATK density-matrix trace/atom = ``4 + NdNa``.
    The electronic band density at ``phi = 0`` is exactly ``4.0`` e/atom and is
    ~phi-invariant in this mid-gap orthogonal TB model, so QATK does NOT (and cannot)
    reach ``4 + NdNa`` by band-filling / a phi root-find; the ``AtomicCompensationCharge``
    contributes ``NdNa`` electrons rigidly (donors add, acceptors remove). We reproduce
    that directly: electronic band occupation at ``phi = 0`` plus the rigid ``NdNa``.
    """
    offs = _atom_offsets_for(n_lead, None, orbs_per_atom)
    n_orb_spin = _bulk_kz_band_density_orb(
        H00_k, H01_k, kweights, mu_lead_eV, KT_eV, n_kz=n_kz)
    n_atom_spin = _atom_block_sum(n_orb_spin, offs)
    n_elec_total = 2.0 * n_atom_spin  # spin degeneracy
    dev = float(np.max(np.abs(n_elec_total - 4.0)))
    n_atom_total = n_elec_total + NdNa_atom  # rigid ionized-dopant background
    phi_atom = np.zeros(n_atoms, dtype=float)
    if verbose:
        print(f"  isolated electrode {side}: QATK bulk (rigid compensation), "
              f"phi_bulk = 0; electronic n = {np.mean(n_elec_total):.6f} e/atom "
              f"(neutral 4.0, dev {dev:.2e}); n = 4 + NdNa = "
              f"{np.mean(n_atom_total):.6f}")
    return IsolatedElectrodeSCFResult(
        side=str(side),
        phi_atom_V=phi_atom,
        phi_bulk_V=0.0,
        n_atom_total=n_atom_total,
        n_bulk_orb=n_orb_spin,
        n_bulk_atom_spin=n_atom_spin,
        target_n_total_per_atom=4.0 + float(NdNa_per_atom),
        achieved_n_total_per_atom=float(np.mean(n_atom_total)),
        NdNa_per_atom=float(NdNa_per_atom),
        n_neutral_total_per_atom=4.0,
        iters=1,
        scf_history={"mode": "qatk_bulk_rigid_compensation",
                     "electronic_dev_from_4": dev},
        z_atom_angstrom=z_atom,
        density_method=str(density_method),
    )


def run_isolated_electrode_scf(
    *,
    side: str = "L",
    NdNa_per_atom: float,
    mu_lead_eV: float,
    H00_k,
    H01_k,
    S00_k,
    S01_k,
    kweights: np.ndarray,
    H10_k=None,
    S10_k=None,
    n_kz: int = 100,
    z_atom_angstrom: np.ndarray | None = None,
    area_xy_m2: float | None = None,
    orbs_per_atom: int = 10,
    density_method: str = "negf_ozaki",
    ozaki_n_poles: int = 64,
    semicircle_dump_dir: str | Path | None = None,
    KT_eV: float = 0.025852,
    eps_r: float = EPS_R_VACUUM,
    poisson_periodic: bool = True,
    poisson_mode: str = "bulk_uniform",
    max_iter: int = 40,
    tol_phi: float = 1.0e-3,
    charge_tol: float = 1.0e-3,
    mix: float = 0.25,
    density_mix: float = 0.25,
    max_phi_step: float = 0.2,
    phi_bracket: tuple[float, float] = (-2.5, 2.5),
    verbose: bool = True,
) -> IsolatedElectrodeSCFResult:
    """Run isolated electrode Poisson + NEGF SCF (QATK RepeatedElectrode style).

    ``poisson_mode``:
      * ``bulk_uniform`` / ``brentq`` -- infinite periodic bulk (scalar phi).
      * ``equivalent_bulk`` / ``spatial_1d`` -- 8-atom PL, 1-D Poisson along z
        with spatial ``phi(z)`` in NEGF (QATK ``_electrodeSCFLoopFunction``).
      * ``1d_periodic`` -- periodic 1-D Poisson (infinite wire limit).
    """
    n_poisson_grid = 256
    H00_k, H01_k, H10_k, S00_k, S01_k, S10_k = _promote_lead_block_stacks(
        H00_k, H01_k, S00_k, S01_k, H10=H10_k, S10=S10_k)
    n_lead = int(H00_k.shape[1])
    n_atoms = n_lead // int(orbs_per_atom)
    if n_atoms * int(orbs_per_atom) != n_lead:
        raise ValueError("n_lead must be divisible by orbs_per_atom")

    if z_atom_angstrom is None:
        z_atom = principal_layer_coords_angstrom(n_cells=2)[:n_atoms, 2]
    else:
        z_atom = np.asarray(z_atom_angstrom, dtype=float)
        if z_atom.shape[0] != n_atoms:
            raise ValueError(
                f"z_atom_angstrom must have length {n_atoms}, got {z_atom.shape}")

    if area_xy_m2 is None:
        a0 = _LATTICE_A_ANG
        area_xy_m2 = 0.5 * a0 * a0 * 1.0e-20

    NdNa_atom = np.full(n_atoms, float(NdNa_per_atom), dtype=float)
    n_neutral_total = 4.0 + float(NdNa_per_atom)
    target_n_total = n_neutral_total

    contour_E, contour_W, baseline, hermitise = _equilibrium_contour_for_method(
        density_method,
        mu_lead_eV=mu_lead_eV,
        KT_eV=KT_eV,
        ozaki_n_poles=ozaki_n_poles,
        semicircle_dump_dir=semicircle_dump_dir,
    )

    poisson_mode = str(poisson_mode).lower()
    if poisson_mode in ("bulk_uniform", "qatk_bulk", "uniform"):
        # QATK RepeatedElectrode: neutral periodic bulk at phi_bulk = 0 with a
        # rigid ionized-dopant background (n = 4 + NdNa). No phi root-find --
        # the mid-gap electronic density is phi-invariant, so band-filling to
        # 4 + NdNa (the old "brentq" path) is unphysical for this TB model.
        return _run_qatk_bulk_rigid_compensation(
            side=side,
            NdNa_per_atom=NdNa_per_atom,
            mu_lead_eV=mu_lead_eV,
            H00_k=H00_k, H01_k=H01_k,
            kweights=kweights,
            z_atom=z_atom,
            orbs_per_atom=orbs_per_atom,
            n_lead=n_lead,
            n_atoms=n_atoms,
            NdNa_atom=NdNa_atom,
            KT_eV=KT_eV,
            n_kz=n_kz,
            density_method=density_method,
            verbose=verbose,
        )
    if poisson_mode in ("brentq",):  # legacy band-filling root-find (deprecated)
        return _run_bulk_uniform_brentq(
            side=side,
            NdNa_per_atom=NdNa_per_atom,
            mu_lead_eV=mu_lead_eV,
            H00_k=H00_k, H01_k=H01_k, H10_k=H10_k,
            S00_k=S00_k, S01_k=S01_k, S10_k=S10_k,
            kweights=kweights,
            z_atom=z_atom,
            orbs_per_atom=orbs_per_atom,
            n_lead=n_lead,
            n_atoms=n_atoms,
            target_n_total=target_n_total,
            NdNa_atom=NdNa_atom,
            contour_E=contour_E,
            contour_W=contour_W,
            baseline=baseline,
            hermitise=hermitise,
            density_method=density_method,
            phi_bracket=phi_bracket,
            xtol=tol_phi,
            verbose=verbose,
        )

    offs = _atom_offsets_for(n_lead, None, orbs_per_atom)
    state: dict = {
        "phi_atom": np.zeros(n_atoms, dtype=float),
        "phi_orb": np.zeros(n_lead, dtype=float),
        # QATK-convention Mulliken: neutral bands (4.0) + rigid NdNa
        # compensation electrons. Neutral start -> zero Poisson source.
        "n_atom": np.full(n_atoms, 4.0, dtype=float) + NdNa_atom,
        "phi_bulk": 0.0,
    }
    if poisson_mode in ("1d_periodic",):
        poisson_periodic = True
    elif poisson_mode in ("equivalent_bulk", "spatial_1d", "spatial"):
        poisson_periodic = False
    else:
        poisson_periodic = False

    _, _, phi_boot = solve_poisson_1d_electrode(
        z_atom, state["n_atom"], NdNa_atom,
        area_xy_m2=area_xy_m2,
        n_grid=n_poisson_grid,
        BC_L_V=0.0,
        BC_R_V=None,
        periodic=poisson_periodic,
        eps_r=eps_r,
    )
    state["phi_atom"] = phi_boot
    state["phi_orb"] = np.repeat(phi_boot, orbs_per_atom)
    state["phi_bulk"] = float(np.mean(phi_boot))

    def get_phi_orb():
        return np.asarray(state["phi_orb"], dtype=float)

    def compute_density(phi_orb):
        phi_orb = np.asarray(phi_orb, dtype=float)
        n_orb = lead_negf_density_at_phi_orb(
            phi_orb,
            H00_k=H00_k, H01_k=H01_k, H10_k=H10_k,
            S00_k=S00_k, S01_k=S01_k, S10_k=S10_k,
            kweights=kweights,
            contour_E=contour_E,
            contour_W=contour_W,
            baseline_per_orbital=baseline,
            hermitise=hermitise,
        )
        n_atom_spin = _atom_block_sum(n_orb, offs)
        # QATK convention: the AtomicCompensationCharge adds NdNa electrons
        # rigidly on top of the NEGF electronic band density (2 * spin). This
        # is what makes QATK's Mulliken = 4 + NdNa; with the matching +NdNa
        # background in the Poisson source, the net charge (and thus phi) is
        # zero at neutrality. Without this term the source would be a spurious
        # NdNa and phi would drift away from the QATK value of 0.
        n_atom_total = 2.0 * n_atom_spin + NdNa_atom
        return {
            "n_atom": n_atom_total,
            "n_orb": n_orb,
            "p_atom": np.zeros(n_atoms),
            "J_atom": np.zeros(n_atoms),
        }

    def set_poisson_inputs(density_dict):
        n_atom = np.asarray(density_dict["n_atom"], dtype=float)
        state["n_atom"] = n_atom
        return float(np.max(np.abs(n_atom - target_n_total)))

    def solve_poisson_step(mix_poisson, max_step):
        phi_old = state["phi_atom"].copy()
        _, _, phi_new = solve_poisson_1d_electrode(
            z_atom, state["n_atom"], NdNa_atom,
            area_xy_m2=area_xy_m2,
            n_grid=n_poisson_grid,
            BC_L_V=0.0,
            BC_R_V=None,
            periodic=poisson_periodic,
            eps_r=eps_r,
        )
        dphi = phi_new - phi_old
        if max_step is not None:
            scale = min(1.0, float(max_step) / max(
                float(np.max(np.abs(dphi))), 1.0e-30))
            dphi = dphi * scale
        phi_mix = ((1.0 - float(mix_poisson)) * phi_old
                   + float(mix_poisson) * (phi_old + dphi))
        state["phi_atom"] = phi_mix
        state["phi_orb"] = np.repeat(phi_mix, orbs_per_atom)
        state["phi_bulk"] = float(np.mean(phi_mix))
        return float(np.max(np.abs(phi_mix - phi_old)))

    def apply_density(density_dict):
        return density_dict

    cfg = SCFConfig(
        mix=mix,
        max_iter=max_iter,
        tol=tol_phi,
        charge_tol=charge_tol,
        verbose=verbose,
        density_mix=density_mix,
        max_phi_step=max_phi_step,
        adaptive_mix=True,
    )
    history = run_negf_poisson_scf(
        cfg,
        get_phi_orb,
        compute_density,
        set_poisson_inputs,
        solve_poisson_step,
        apply_density=apply_density,
    )

    n_orb_final = lead_negf_density_at_phi_orb(
        state["phi_orb"],
        H00_k=H00_k, H01_k=H01_k, H10_k=H10_k,
        S00_k=S00_k, S01_k=S01_k, S10_k=S10_k,
        kweights=kweights,
        contour_E=contour_E,
        contour_W=contour_W,
        baseline_per_orbital=baseline,
        hermitise=hermitise,
    )
    n_atom_spin = _atom_block_sum(n_orb_final, offs)
    # QATK-convention Mulliken (electronic bands + rigid NdNa compensation).
    n_atom_total = 2.0 * n_atom_spin + NdNa_atom
    phi_bulk = float(np.mean(state["phi_atom"]))

    return IsolatedElectrodeSCFResult(
        side=str(side),
        phi_atom_V=np.asarray(state["phi_atom"], dtype=float),
        phi_bulk_V=phi_bulk,
        n_atom_total=n_atom_total,
        n_bulk_orb=n_orb_final,
        n_bulk_atom_spin=n_atom_spin,
        target_n_total_per_atom=target_n_total,
        achieved_n_total_per_atom=float(np.mean(n_atom_total)),
        NdNa_per_atom=float(NdNa_per_atom),
        n_neutral_total_per_atom=4.0,
        iters=len(history.get("residual", [])),
        scf_history=history,
        z_atom_angstrom=z_atom,
        density_method=str(density_method),
    )


def solve_isolated_electrode_pair_vbi(
    *,
    data,
    Ef: float,
    blocks=None,
    kweights=None,
    pure_bulk_dir: str | Path | None = None,
    gauge_pin_left: bool = True,
    **kwargs,
) -> dict:
    """Run isolated SCF on p- and n-type electrodes; return Vbi = phi_R - phi_L.

  QATK ``RepeatedElectrode`` / ``equivalent_electrode_lengths`` workflow:
  each side uses its own translation-invariant bulk H (pure-bulk dump when
  available), contour NEGF density, and charge neutrality ``n = 4 + NdNa``.
  Device gauge: ``phi_L_bulk = 0`` (``gauge_pin_left``); ``Vbi = phi_R``.
    """
    from si_data import lead_principal_layer_blocks_kresolved

    if blocks is None or kweights is None:
        kres = lead_principal_layer_blocks_kresolved(data)
        if kres is None:
            raise ValueError("k-resolved lead blocks required")
        blocks, kweights = kres

    NdNa_L = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    NdNa_R = float(data.metadata["doping_compensation_per_atom"]["n_type"])

    meta = data.metadata
    coords = np.asarray(data.coords_all, dtype=float)
    n_lead = int(meta["n_lead_orbitals"])
    opa = int(meta.get("orbs_per_atom", 10))
    z_ext_L = coords[:n_lead // opa, 2]
    z_ext_R = coords[-n_lead // opa:, 2]
    area_xy = _area_xy_m2_from_metadata(meta, coords.shape[0], coords[:, 2])

    if "density_method" not in kwargs:
        kwargs = dict(kwargs, density_method=default_electrode_density_method())

    poisson_mode = str(kwargs.pop("poisson_mode", "bulk_uniform")).lower()

    blocks_R, kw_R = electrode_blocks_for_side(
        "R", blocks, kweights, pure_bulk_dir)
    H00_R, H01_R, H10_R, S00_R, S01_R, S10_R = blocks_R

    common = dict(
        mu_lead_eV=Ef,
        area_xy_m2=area_xy,
        orbs_per_atom=opa,
        poisson_mode=poisson_mode,
        **kwargs,
    )
    res_R = run_isolated_electrode_scf(
        side="R",
        NdNa_per_atom=NdNa_R,
        z_atom_angstrom=z_ext_R,
        H00_k=H00_R, H01_k=H01_R, H10_k=H10_R,
        S00_k=S00_R, S01_k=S01_R, S10_k=S10_R,
        kweights=kw_R,
        **common,
    )
    phi_R_raw = float(res_R.phi_bulk_V)

    res_L = None
    phi_L_raw = 0.0
    solve_left = bool(kwargs.get("solve_left_electrode", False))
    if solve_left or not gauge_pin_left:
        blocks_L, kw_L = electrode_blocks_for_side(
            "L", blocks, kweights, pure_bulk_dir)
        H00_L, H01_L, H10_L, S00_L, S01_L, S10_L = blocks_L
        res_L = run_isolated_electrode_scf(
            side="L",
            NdNa_per_atom=NdNa_L,
            z_atom_angstrom=z_ext_L,
            H00_k=H00_L, H01_k=H01_L, H10_k=H10_L,
            S00_k=S00_L, S01_k=S01_L, S10_k=S10_L,
            kweights=kw_L,
            phi_bracket=(-5.0, 5.0),
            **common,
        )
        phi_L_raw = float(res_L.phi_bulk_V)

    if gauge_pin_left:
        phi_L = 0.0
        phi_R = phi_R_raw
        Vbi = phi_R
    else:
        phi_L = phi_L_raw
        phi_R = phi_R_raw
        Vbi = phi_R - phi_L
    return {
        "L": res_L,
        "R": res_R,
        "Vbi_V": float(Vbi),
        "phi_bulk_L_V": float(phi_L),
        "phi_bulk_R_V": float(phi_R),
        "phi_isolated_L_V": phi_L_raw,
        "phi_isolated_R_V": phi_R_raw,
    }
