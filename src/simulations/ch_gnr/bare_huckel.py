"""From-scratch reconstruction of QATK's Hoffmann Extended-Huckel Hamiltonian
and its self-consistent-charge (SCC-DFTB) update.

Verified EXACT against QATK W-2024.09 `H_device` (fro ~1e-13, neutral & doped):

    H0_ii = IP_i                              vacuum ionization potential (fixed)
    H0_ij = 0.5 * K * (IP_i + IP_j) * S_ij    Wolfsberg-Helmholtz from FIXED IP
    H_ij  = H0_ij + 0.5 * S_ij * (v_i + v_j)  SCC-DFTB 2nd-order Hamiltonian term

`v` is a PER-ATOM onsite shift (one potential per atom, broadcast to its orbitals).
In QATK it equals ~ -phi_diff (the electron energy shift from the difference-Hartree
potential); the on-site Hubbard U is folded into the diffuse-density Poisson
self-energy, NOT added as a separate U*dq term.  See memory
`qatk-huckel-h-is-scc-dftb`.

The off-diagonal is NOT WH on the converged diagonal (that double-counts the shift
by a factor K and leaves a ~1.2 eV residual) -- WH always uses the fixed vacuum IP.
"""
from __future__ import annotations
import json
import os
import numpy as np


def load_huckel_params(data_dir):
    with open(os.path.join(data_dir, "huckel_params.json")) as f:
        return json.load(f)


def ip_per_orbital(Z, orbs_per_atom, params):
    """Vacuum ionization potential for every orbital (eV), ordered as the basis:
    C -> [2s, 2px, 2py, 2pz], H -> [1s].  IP in json is per-shell; expand by 2l+1."""
    per_el = {}
    for sym, el in params["elements"].items():
        z = el["Z"]
        ips = []
        for o in el["orbitals"]:
            ips += [o["ionization_potential_eV"]] * (2 * o["l"] + 1)
        per_el[z] = np.asarray(ips, float)
    off = np.concatenate([[0], np.cumsum(orbs_per_atom)])
    ip = np.zeros(int(off[-1]))
    for a, z in enumerate(Z):
        block = per_el[int(z)]
        assert len(block) == orbs_per_atom[a], (z, len(block), orbs_per_atom[a])
        ip[off[a]:off[a + 1]] = block
    return ip


def hubbard_U_per_atom(Z, params):
    """Onsite Hubbard U per atom (eV)."""
    u = {el["Z"]: float(np.mean(el["hubbard_U_eV"])) for el in params["elements"].values()}
    return np.array([u[int(z)] for z in Z])


def wolfsberg_K(params):
    return float(next(iter(params["elements"].values()))["wolfsberg_helmholtz_K"])


def build_bare_H(S, ip, K):
    """Vacuum Extended-Huckel H0: IP on the diagonal, Wolfsberg-Helmholtz off-diag
    from the FIXED IP (H0_ij = 0.5*K*(IP_i+IP_j)*S_ij).  S_ii=1 => diagonal reduces
    to K*IP_i*S_ii which is NOT IP_i, so set the diagonal explicitly afterwards."""
    H0 = 0.5 * K * (ip[:, None] + ip[None, :]) * S
    np.fill_diagonal(H0, ip)
    return H0


def assemble_H(H0, v_atom, S, orbs_per_atom):
    """Add the SCC-DFTB second-order term for a per-atom onsite shift v_atom:
        H = H0 + 0.5 * (diag(v) @ S + S @ diag(v))
    (equivalently H_ij += 0.5*S_ij*(v_i+v_j)); diagonal picks up exactly v_i."""
    v = np.repeat(v_atom, orbs_per_atom)
    return H0 + 0.5 * (v[:, None] * S + S * v[None, :])


def onsite_shift_from_H(H, ip, orbs_per_atom):
    """Extract the per-atom onsite shift v_atom from a converged H (QATK ground
    truth): v_orb = diag(H) - IP, averaged within each atom (they are equal)."""
    v = np.diag(H).real - ip
    off = np.concatenate([[0], np.cumsum(orbs_per_atom)])
    return np.array([v[off[a]:off[a + 1]].mean() for a in range(len(orbs_per_atom))])


if __name__ == "__main__":
    # Gate G2a: exact reconstruction check against fresh W-2024.09 data.
    import sys
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for tag in ["0", "0.004"]:
        D = os.path.join(root, "data", f"TB_ch_gnr_pn_{tag}")
        H = np.load(f"{D}/H_device.npy").real
        S = np.load(f"{D}/S_device.npy").real
        opa = np.load(f"{D}/orbs_per_atom.npy")
        Z = np.load(f"{D}/atomic_numbers.npy")
        params = load_huckel_params(D)
        ip = ip_per_orbital(Z, opa, params)
        K = wolfsberg_K(params)
        H0 = build_bare_H(S, ip, K)
        v_atom = onsite_shift_from_H(H, ip, opa)
        Hrec = assemble_H(H0, v_atom, S, opa)
        err = Hrec - H
        offerr = err.copy(); np.fill_diagonal(offerr, 0.0)
        print(f"tag {tag}: |H_rec - H_qatk| max={np.abs(err).max():.2e} eV  "
              f"fro={np.linalg.norm(err):.2e}  (offdiag fro={np.linalg.norm(offerr):.2e})")
        print(f"   bare H0 diag range [{np.diag(H0).min():.2f},{np.diag(H0).max():.2f}] "
              f"v_atom range [{v_atom.min():.3f},{v_atom.max():.3f}] eV")
