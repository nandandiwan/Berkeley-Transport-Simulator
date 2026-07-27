"""The CH-GNR PN junction: everything that knows this system is carbon, hydrogen,
Extended Huckel, and doped.

    H(phi)          SCC-DFTB response of the Hoffmann Extended-Huckel Hamiltonian
    charge widths   from the Hubbard U in huckel_params.json
    dopant_ions     ionised background from the metadata compensation
    layer map       principal layers from the orbital offsets

`core/` sees only the duck-typed interface at the bottom of `CHGNR` -- H(phi), S,
block, opa, layer_of_atom, n_layers, z, n_neutral, dopant_ions, Vbi, Ef, poisson.

INPUTS the from-scratch loop actually consumes (memory
`ch-gnr-neutral-baseline-is-bulk-input`):
  geometry + S + orbs_per_atom             (structure and basis)
  the NEUTRAL H and its Mulliken n         a BULK property -- tiling it reproduces
                                           the device to 0.85 meV, so it ranks with
                                           Vbi/Ef, not as a device-level crutch
  huckel_params.json                       IP, Wolfsberg K, Hubbard U
  two scalars Vbi and Ef                   from the isolated-electrode SCF
  the Poisson box shape and spacing        geometry, not QATK's potential values
QATK's converged doped H / n / phi are NEVER read here.
"""
import json
from pathlib import Path

import numpy as np

from core.constants import BOHR_A, HARTREE_eV
from core.poisson import RealSpacePoisson
from systems.qatk_export import load_device


# --------------------------------------------------------------- the H model
def dftb_perturb(H0, phi_atom, S, opa):
    """SCC-DFTB Hamiltonian response to a per-atom onsite potential phi_atom:

        H(phi) = H0 - 0.5 * (diag(p) S + S diag(p)),   p = repeat(phi, opa)

    i.e. onsite electron-energy shift -phi, spread to the off-diagonals through the
    overlap.  The OVERLAP TERM IS NOT OPTIONAL: a diagonal-only shift gives a 60%
    density residual under bias (vs 3.7%), and it hid for a long time because the
    equilibrium fixed point has dphi = 0.  Verified exact --
    H_doped == H_neutral - dftb_perturb(H_neutral, phi_exact, S, opa) to 1.4e-14 eV
    (memory `qatk-huckel-h-is-scc-dftb`).
    """
    p = np.repeat(phi_atom, opa)
    return H0 - 0.5 * (p[:, None] * S + S * p[None, :])


# ------------------------------------------- bare Extended-Huckel reconstruction
def load_huckel_params(data_dir):
    return json.loads((Path(data_dir) / "huckel_params.json").read_text())


def ip_per_orbital(Z, opa, params):
    """Vacuum ionization potential per orbital (eV), in basis order.  IP in the json
    is per shell; expand by 2l+1.  NOTE the QATK orbital ORDER within a shell is the
    real-spherical-harmonic m = -1, 0, +1, i.e. carbon is (2s, -py, pz, px) and NOT
    (s, px, py, pz) -- invisible on the diagonal, but it scrambles every cross-atom
    block (memory `qatk-basis-orbital-order`).  IP is m-independent, so this function
    is order-safe either way."""
    per_el = {}
    for el in params["elements"].values():
        ips = []
        for o in el["orbitals"]:
            ips += [o["ionization_potential_eV"]] * (2 * o["l"] + 1)
        per_el[el["Z"]] = np.asarray(ips, float)
    off = np.concatenate([[0], np.cumsum(opa)])
    ip = np.zeros(int(off[-1]))
    for a, z in enumerate(Z):
        block = per_el[int(z)]
        assert len(block) == opa[a], (z, len(block), opa[a])
        ip[off[a]:off[a + 1]] = block
    return ip


def wolfsberg_K(params):
    return float(next(iter(params["elements"].values()))["wolfsberg_helmholtz_K"])


def build_bare_H(S, ip, K):
    """Vacuum Extended-Huckel H0: H0_ij = 0.5*K*(IP_i+IP_j)*S_ij, IP on the diagonal.

    S_ii = 1 makes the formula give K*IP_i on the diagonal, which is NOT IP_i, so the
    diagonal is set explicitly.  Wolfsberg-Helmholtz always uses the FIXED vacuum IP,
    never the converged diagonal (that double-counts the shift by K and leaves a
    ~1.2 eV residual)."""
    H0 = 0.5 * K * (ip[:, None] + ip[None, :]) * S
    np.fill_diagonal(H0, ip)
    return H0


def onsite_shift_from_H(H, ip, opa):
    """Per-atom onsite shift v = va(diag(H) - IP) of a converged H.  With `ip` from
    the same params this inverts `dftb_perturb` exactly, which is what makes
    `phi_exact` well defined."""
    v = np.diag(H).real - ip
    off = np.concatenate([[0], np.cumsum(opa)])
    return np.array([v[off[a]:off[a + 1]].mean() for a in range(len(opa))])


# ------------------------------------------------------------- charge / doping
def gauss_charge_widths(Z, params):
    """Per-atom GAUSSIAN charge width sigma (A) for a POINT-sampled onsite readback.

    The potential at the nucleus of a normalised Gaussian is phi(0) = sqrt(2/pi)/sigma
    (a.u.); requiring that onsite response to equal the Hubbard U gives
    sigma = sqrt(2/pi)/U.  This is the point-readback analogue of DFTB2's tau = 3.2 U
    (the SHELL-AVERAGED Slater condition).  C: 1.1256 A, H: 0.8942 A.  Best kernel
    measured on both the doping response (1.35 mV vs phi_exact) and the neutral
    baseline (12.3 meV), and it needs nothing but huckel_params.json."""
    U = {int(e["Z"]): float(e["hubbard_U_eV"][0]) for e in params["elements"].values()}
    return np.array([(np.sqrt(2.0 / np.pi) / (U[int(z)] / HARTREE_eV)) * BOHR_A
                     for z in Z])


def dftb_charge_widths(Z, params):
    """Per-atom Slater-shell 1/e length (A), tau = 3.2*U (a.u.), w = 1/tau: the DFTB2
    gamma width whose self-Hartree energy is U.  Pair with readback='avg'."""
    U = {int(e["Z"]): float(e["hubbard_U_eV"][0]) for e in params["elements"].values()}
    return np.array([BOHR_A / (3.2 * (U[int(z)] / HARTREE_eV)) for z in Z])


def dopant_ion_per_atom(coords, Z, zj, comp):
    """Ionised-dopant charge per atom (units of e, + donor / - acceptor): C atoms with
    z >= zj get n_type, C atoms with z < zj get p_type, H is undoped.  The doped bulk
    is COMPENSATED -- neutral at phi = 0 with n = 4 + (Nd-Na) -- which is why the
    electrode extension contributes no net Poisson source (memory
    `electrode-scf-rigid-compensation`)."""
    z = np.asarray(coords)[:, 2]
    dop = np.zeros(len(z))
    isC = np.asarray(Z) == 6
    dop[isC & (z >= zj)] = float(comp["n_type"])
    dop[isC & (z < zj)] = float(comp["p_type"])
    return dop


# ------------------------------------------------------------------ the system
class CHGNR:
    """A doped C-H armchair-GNR PN junction, ready for `core.scf.solve_scf`."""

    KERNELS = {                     # widths fn, smear shape, onsite readback
        "gaussU": (gauss_charge_widths, "gauss", "point"),
        "shell3.2U": (dftb_charge_widths, "slater", "avg"),
        "monopole": (None, "slater", "point"),
    }

    def __init__(self, data_dir, neutral_dir, *, kernel="gaussU", lam_TF=2.0,
                 a_orb=3.0, Vbi=None, Ef=None):
        dev = load_device(data_dir)
        self.dev = dev
        self.dir = Path(data_dir)
        self.neutral_dir = Path(neutral_dir)
        self.params = load_huckel_params(data_dir)

        self.S = dev["S"]
        self.opa = dev["opa"]
        self.off = dev["off"]
        self.block = dev["block"]
        self.Z = dev["Z"]
        self.coords = dev["coords"]
        self.z = self.coords[:, 2]
        self.n_layers = self.S.shape[0] // self.block
        self.layer_of_atom = np.array([self.off[a] // self.block
                                       for a in range(len(self.opa))])

        # Neutral baseline: bulk-level input, not a device crutch.
        self.H_neutral = np.load(self.neutral_dir / "H_device.npy").astype(np.complex128)
        self.n_neutral = np.load(
            self.neutral_dir / "mulliken_qatk_per_atom.npy").astype(float)

        self.dopant_ions = dopant_ion_per_atom(self.coords, self.Z, dev["zj"],
                                               dev["comp"])
        self.Ef = float(dev["Ef"] if Ef is None else Ef)
        # Vbi = the end-to-end electrostatic drop of the isolated-electrode SCF.
        self.Vbi = float(np.mean(dev["phi_grid"][:, :, -1])
                         - np.mean(dev["phi_grid"][:, :, 0])) if Vbi is None \
            else float(Vbi)

        widths_fn, smear, readback = self.KERNELS[kernel]
        widths = None if widths_fn is None else widths_fn(self.Z, self.params)
        self.kernel = kernel
        self.poisson = RealSpacePoisson(dev["phi_grid"].shape, dev["dsp"],
                                        self.coords, widths=widths, a_orb=a_orb,
                                        lam_TF=lam_TF, smear=smear,
                                        readback=readback)

    # --------------------------------------------------------- core interface
    def H(self, phi_atom):
        return dftb_perturb(self.H_neutral, phi_atom, self.S, self.opa)

    # ------------------------------------------------------------- extras
    def bare_H(self):
        """The pure vacuum Extended-Huckel H0 (no charge), from the static params."""
        ip = ip_per_orbital(self.Z, self.opa, self.params)
        return build_bare_H(self.S, ip, wolfsberg_K(self.params))

    def onsite_shift(self, H):
        """Per-atom onsite shift of any H in this basis; `phi_exact` is the difference
        of two of these (see systems/ch_gnr_reference.phi_exact)."""
        return onsite_shift_from_H(H, ip_per_orbital(self.Z, self.opa, self.params),
                                   self.opa)

    def ramp_shape(self):
        """Normalised 0..1 ramp along z, for warm-starting a bias from a lower one."""
        return (self.z - self.z.min()) / (self.z.max() - self.z.min())
