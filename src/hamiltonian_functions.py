import numpy as np

# ====================================================================== #
#  HAMILTONIAN — swap this function to change the model                  #
# ====================================================================== #
def build_slice_square(W, t_hop=1.0):
    """Single-band square-lattice ribbon slice (metallic, no gap)."""
    H = np.zeros((W, W))
    V = np.zeros((W, W))
    for r in range(W - 1):
        H[r, r+1] = -t_hop; H[r+1, r] = -t_hop
    for r in range(W):
        V[r, r] = -t_hop
    return H, V


def build_slice_two_band(W, t_hop=1.0, Eg=2.0):
    """Two-band effective-mass TB slice with explicit band gap.

    Each site has 2 orbitals: conduction (index 2*r) and valence (2*r+1).
    On-site energies: Ec = +Eg/2, Ev = -Eg/2.
    Nearest-neighbor hopping -t within each band (no inter-band coupling).

    The resulting bands are:
      conduction: Ec(k) = +Eg/2 - 2t*cos(ky*a) - 2t*cos(kx*a)
      valence:    Ev(k) = -Eg/2 + 2t*cos(ky*a) + 2t*cos(kx*a)
    giving a direct gap of Eg at the Gamma point.

    Parameters
    ----------
    W : int
        Number of sites in the transverse direction.
    t_hop : float
        Hopping parameter (controls effective mass: m* ~ hbar^2/(2*t*a^2)).
    Eg : float
        Band gap in units of t_hop.

    Returns
    -------
    H_slice : (2W, 2W) intra-slice Hamiltonian
    V_slice : (2W, 2W) inter-slice coupling
    """
    n = 2 * W
    H_slice = np.zeros((n, n))
    V_slice = np.zeros((n, n))
    for r in range(W):
        H_slice[2*r, 2*r] = +Eg / 2.0
        H_slice[2*r+1, 2*r+1] = -Eg / 2.0
        V_slice[2*r, 2*r] = -t_hop
        V_slice[2*r+1, 2*r+1] = -t_hop
        if r + 1 < W:
            H_slice[2*r, 2*(r+1)] = -t_hop
            H_slice[2*(r+1), 2*r] = -t_hop
            H_slice[2*r+1, 2*(r+1)+1] = -t_hop
            H_slice[2*(r+1)+1, 2*r+1] = -t_hop
    return H_slice, V_slice


def build_device_H(H_slice, V_slice, L_slices):
    """Assemble block-tridiagonal device Hamiltonian from slice blocks."""
    n_per = H_slice.shape[0]
    N = L_slices * n_per
    H = np.zeros((N, N), dtype=complex)
    for s in range(L_slices):
        i0 = s * n_per; i1 = i0 + n_per
        H[i0:i1, i0:i1] = H_slice
        if s + 1 < L_slices:
            j0 = i1; j1 = j0 + n_per
            H[i0:i1, j0:j1] = V_slice
            H[j0:j1, i0:i1] = V_slice.conj().T
    return H

