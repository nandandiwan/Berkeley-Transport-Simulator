"""Energy quadrature for equilibrium and bias-window populations."""
import numpy as np


def fermi(energy, mu, kt):
    return .5*(1-np.tanh((np.asarray(energy)-mu)/(2*kt)))


def complex_fermi(z, mu, kt):
    x = (z-mu)/kt
    positive = np.real(x) > 0
    e = np.exp(np.where(positive, -x, x))
    return np.where(positive, e/(1+e), 1/(1+e))


def population_nodes(mu_left, mu_right, kt, lower, *, poles=12, arc_points=96, line_points=48,
                     window_points=2001, tail=12.):
    """Nodes and weights for ``rho = (i/2 pi)(J - J^+) + sum_E wr G Gamma_R G^+``.

    ``J = sum wc G(zc)`` is the equilibrium part at ``mu_left``: an arc from below the
    spectrum (``lower``) to a line ``2 pi kT poles`` above the real axis, plus the Fermi
    poles enclosed.  ``(energies, wr)`` is the real-axis correction for states injected
    from the right lead.
    """
    mu = mu_left
    delta = 2*np.pi*kt*poles
    a = lower
    b = mu-30*kt+1j*delta
    center = (abs(b)**2-a**2)/(2*(b.real-a))
    radius = center-a
    end = np.angle(b-center)
    x, wx = np.polynomial.legendre.leggauss(arc_points)
    theta = .5*(end+np.pi)+.5*(end-np.pi)*x
    z1 = center+radius*np.exp(1j*theta)
    w1 = 1j*radius*np.exp(1j*theta)*.5*(end-np.pi)*wx
    x, wx = np.polynomial.legendre.leggauss(line_points)
    z2 = mu+30*kt*x+1j*delta
    w2 = 30*kt*wx
    zp = mu+1j*np.pi*kt*(2*np.arange(poles)+1)
    zc = np.concatenate([z1, z2, zp])
    wc = np.concatenate([w1*complex_fermi(z1, mu, kt), w2*complex_fermi(z2, mu, kt),
                         -2j*np.pi*kt*np.ones(poles)])
    if mu_left == mu_right:
        return zc, wc, np.zeros(0), np.zeros(0)
    energies = np.linspace(min(mu_left, mu_right)-tail*kt, max(mu_left, mu_right)+tail*kt,
                           window_points)
    wr = (fermi(energies, mu_right, kt)-fermi(energies, mu_left, kt))*(energies[1]-energies[0])/(2*np.pi)
    wr[0] *= .5
    wr[-1] *= .5
    return zc, wc, energies, wr
