"""Recursive Green function of a block-tridiagonal chain, batched over spectral points.

The chain is ``A(z) = z - H - Sigma`` with cells ``onsite[i]`` and couplings
``coupling[i] = H[i, i+1]`` (``H[i+1, i]`` is its conjugate transpose).  The same
functions serve electrons (H, energy) and phonons (dynamical matrix, squared frequency).
"""
import numpy as np


def _dagger(x):
    return np.conj(np.swapaxes(x, -1, -2))


def _eliminate(z, onsite, coupling, sigma, indices, transfers=None):
    """Embed a nonempty prefix or suffix into its adjacent cell."""
    for i in indices:
        block = z[:, None, None] * np.eye(len(onsite[i])) - onsite[i] - sigma
        w = coupling[i] if indices.step == 1 else _dagger(coupling[i - 1])
        t = np.linalg.solve(block, np.broadcast_to(w, (len(z), *w.shape[-2:])))
        if transfers is not None:
            transfers[i] = t
        sigma = _dagger(w) @ t
    return block, sigma


def _right_boundary(z, onsite, coupling, sigma_left, sigma_right):
    n = len(onsite)
    transfers = [None] * (n - 1)
    if n > 1:
        _, sigma_left = _eliminate(z, onsite, coupling, sigma_left, range(n - 1), transfers)
    block = z[:, None, None] * np.eye(len(onsite[-1])) - onsite[-1] - sigma_left
    return np.linalg.inv(block - sigma_right), transfers


def right_injection(z, onsite, coupling, sigma_left, sigma_right):
    """Only G[i,last], needed for drain injectivity and transmission."""
    last, column = _right_boundary(z, onsite, coupling, sigma_left, sigma_right)
    column.append(last)
    for i in range(len(column) - 2, -1, -1):
        column[i] = column[i] @ column[i + 1]
    return column


def integrated_injection(z, weights, onsite, coupling, sigma_left, sigma_right):
    """Right injectivity and transmission, allowing rectangular intercell hoppings.

    Unequal cell sizes return a list of density blocks instead of a stacked array.
    """
    g, transfers = _right_boundary(z, onsite, coupling, sigma_left, sigma_right)
    uniform = all(len(h) == len(onsite[0]) for h in onsite)
    spectral = g@broadening(sigma_right)@_dagger(g)
    rho = np.empty(np.shape(onsite), complex) if uniform else [None]*len(onsite)
    for i in range(len(onsite)-1, -1, -1):
        rho[i] = np.einsum("e,eij->ij", weights, spectral)
        if i:
            t = transfers.pop()
            spectral = t@spectral@_dagger(t)
    transmission = np.einsum("eij,eji->e", broadening(sigma_left), spectral).real
    return rho, transmission


def split_injection(energies, weights, onsite, coupling, sigma_left, sigma_right, split,
                    *, embedding=None):
    """Integrate the remote contact's injectivity on each side of a cut.

    Weights include (f_left - f_right)/(2 pi). Subtract right injection
    from left equilibrium before the cut and add left injection to right
    equilibrium after it. All dissipation must be in the contacts. Optionally
    save the drain self-energy at the cut for local energy refinement.
    """
    n = len(onsite)
    if not 0 < split < n or np.any(np.imag(energies)):
        raise ValueError("split injection needs an interior cut and real device energies")
    e = np.real(energies)
    transfers = [None] * n
    a, into_right = _eliminate(e, onsite, coupling, sigma_left, range(split), transfers)
    b, into_left = _eliminate(e, onsite, coupling, sigma_right, range(n - 1, split - 1, -1), transfers)
    if embedding is not None:
        embedding[:] = into_left
    rho = [None] * n

    def propagate(block, sigma, indices, sign):
        g = np.linalg.inv(block - sigma)
        spectral = g @ broadening(sigma) @ _dagger(g)
        product = None
        for j, i in enumerate(indices):
            if j:
                t = transfers[i]
                # Across a widening, propagate from the last narrow cell without truncating A.
                if product is None and 2 * t.shape[-2] >= 3 * t.shape[-1]:
                    anchor, product = spectral, t
                elif product is not None and 2 * t.shape[-2] >= 3 * product.shape[-1]:
                    product = t @ product
                else:
                    product = None
                if product is None:
                    spectral = t @ spectral @ _dagger(t)
                else:
                    spectral = product @ anchor @ _dagger(product)
            transfers[i] = None
            rho[i] = np.einsum("e,eij->ij", sign * weights, spectral)
        return spectral

    left = propagate(a, into_left, range(split - 1, -1, -1), -1)
    propagate(b, into_right, range(split, n), 1)
    transmission = np.einsum("eij,eji->e", broadening(sigma_left), left).real
    return rho, transmission


def retarded(z, onsite, coupling, sigma_left, sigma_right, *, right_column=False, cells=None):
    """Return G[i,i] for a contiguous range of cells, or the whole chain by default.

    Both leads and all device cells contribute even for a partial diagonal.
    The optional last column requires the whole chain.
    """
    n = len(onsite)
    cells = range(n) if cells is None else cells
    if not isinstance(cells, range) or cells.step != 1 or not 0 <= cells.start < cells.stop <= n:
        raise ValueError("cells must be a nonempty increasing contiguous range")
    if right_column and len(cells) != n:
        raise ValueError("the last column requires the whole chain")
    if cells.start:
        _, sigma_left = _eliminate(z, onsite, coupling, sigma_left, range(cells.start))
    if cells.stop < n:
        tail = range(n - 1, cells.stop - 1, -1)
        _, sigma_right = _eliminate(z, onsite, coupling, sigma_right, tail)

    diagonal, transfers = [], []
    sigma = sigma_left
    for i in cells:
        block = z[:, None, None] * np.eye(len(onsite[i])) - onsite[i] - sigma
        if i == cells.stop - 1:
            diagonal.append(np.linalg.inv(block - sigma_right))
            break
        g = np.linalg.inv(block)
        diagonal.append(g)
        w = coupling[i]
        t = g @ w
        transfers.append(t)
        sigma = _dagger(w) @ t

    if right_column:
        column = [None] * (n - 1) + [diagonal[-1]]
    for j in range(len(diagonal) - 2, -1, -1):
        g, t = diagonal[j], transfers.pop()
        w = coupling[cells.start + j]
        # For reciprocal blocks W†g = (gW)ᵀ, with no conjugation of the retarded g.
        if np.isrealobj(w) and np.max(np.abs(g - g.swapaxes(-1, -2))) <= 1e-13:
            back = t.swapaxes(-1, -2)
        else:
            back = _dagger(w) @ g
        diagonal[j] = g + t @ diagonal[j + 1] @ back
        if right_column:
            column[j] = t @ column[j + 1]
    return (diagonal, column) if right_column else diagonal


def broadening(sigma):
    return 1j*(sigma-_dagger(sigma))


def transmission(z, onsite, coupling, sigma_left, sigma_right):
    """Caroli transmission ``Tr[Gamma_L G Gamma_R G^+]`` at each spectral point."""
    column = right_injection(z, onsite, coupling, sigma_left, sigma_right)
    return np.einsum("eil,eil->e", broadening(sigma_left)@column[0]@broadening(sigma_right),
                     column[0].conj()).real


def keldysh(energies, onsite, coupling, sigma_r, sigma_l):
    """Cell-diagonal ``G^r``, ``G^<`` and the current spectra between neighbouring cells.

    ``sigma_r[i]`` and ``sigma_l[i]`` are (E, m, m) total retarded and lesser
    self-energies of cell ``i`` (contacts and scattering).
    ``J[i, E] = 2 Re Tr[H[i, i+1] G^<[i+1, i]]`` is the spectral current from ``i`` to ``i+1``.
    """
    n = len(onsite)
    identity = {m: np.eye(m) for m in {len(h) for h in onsite}}
    # Store the left Schur complements. Form each full lesser block by
    # adding injections before inversion to avoid cancellation at surface poles.
    blocks, sources = [], []
    for i in range(n):
        zI = energies[:, None, None]*identity[len(onsite[i])]
        block = zI-onsite[i]-sigma_r[i]
        source = sigma_l[i]
        if i:
            w, wd = coupling[i-1], _dagger(coupling[i-1])
            transfer = wd@np.linalg.inv(blocks[-1])
            block = block-transfer@w
            source = source+transfer@sources[-1]@_dagger(transfer)
        blocks.append(block)
        sources.append(source)

    G, Gl = [None]*n, [None]*n
    J = np.empty((n-1, len(energies)))
    right_r = right_l = 0.
    for i in range(n-1, -1, -1):
        G[i] = np.linalg.inv(blocks[i]-right_r)
        Gl[i] = G[i]@(sources[i]+right_l)@_dagger(G[i])
        if i < n-1:
            J[i] = 2*(np.einsum("eij,eji->e", right_r, Gl[i])
                      +np.einsum("eij,eij->e", right_l, G[i].conj())).real
        if i:
            w = coupling[i-1]
            zI = energies[:, None, None]*identity[len(onsite[i])]
            transfer = w@np.linalg.inv(zI-onsite[i]-sigma_r[i]-right_r)
            right_r = transfer@_dagger(w)
            right_l = transfer@(sigma_l[i]+right_l)@_dagger(transfer)
    return G, Gl, J
