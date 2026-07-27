"""Which TRANSVERSE boundary condition does QATK's device Poisson use?

With the source model and the readback now exact
([[qatk-charge-model-is-per-atom-spherical]], [[phi-exact-is-the-only-valid-reference]]),
the only remaining error is our Poisson operator/BC: feeding QATK's OWN edd grid, our
solve still differs from QATK's phi grid by 3.53 mV demeaned (neutral device).  The phi
residual in the converged loop has exactly a BC signature -- a smooth ramp decaying from
each contact into the interior, +ve on the left and -ve on the right.

`DeviationPoisson` uses NEUMANN transverse (x,y) + Dirichlet on the z faces.  But a QATK
DeviceConfiguration is PERIODIC in the transverse directions, with Dirichlet only at the
electrode boundaries.  Neumann and periodic are different operators.

Test with no charge model in the way: source = QATK's OWN edd grid, target = QATK's OWN
phi grid, neutral device (no Vbi ramp to confuse the comparison -- the doped case cannot
be used here because its phi contains the electrode-BC ramp that a homogeneous solve
cannot produce).  Whichever transverse BC reproduces QATK's phi is QATK's.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "16")
import sys
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SIM = _HERE.parent
_SRC = _SIM.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ch_gnr_equilibrium import load_device, DeviationPoisson, gauss_charge_widths

QE = 1.602176634e-19
EPS0 = 8.8541878128e-12
ANG = 1e-10
D0 = _SRC / "data" / "TB_ch_gnr_pn_0"

dev = load_device(D0)
dsp = dev["dsp"]
edd = np.load(D0 / "edd_qatk_grid_invA3.npy")
phg = np.load(D0 / "phi_qatk_grid_V.npy")
nx, ny, nz = edd.shape
dx, dy, dz = dsp * ANG
print(f"grid {edd.shape}  box {dsp*(np.array(edd.shape)-1)} A")
print(f"int edd = {edd.sum()*float(np.prod(dsp)):+.5f} e   "
      f"phi_qatk range [{phg.min():+.4f}, {phg.max():+.4f}] V")


def op_neumann(n, h):
    """-d2/dx2, Neumann (zero-gradient) at both ends -- what we use now."""
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = 2.0
        if i > 0:
            A[i, i - 1] = -1.0
        if i < n - 1:
            A[i, i + 1] = -1.0
    A[0, 0] = 1.0
    A[-1, -1] = 1.0
    return A / h ** 2


def op_periodic(n, h):
    """-d2/dx2 with PERIODIC wrap -- a QATK DeviceConfiguration is periodic in x,y."""
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = 2.0
        A[i, (i - 1) % n] -= 1.0
        A[i, (i + 1) % n] -= 1.0
    return A / h ** 2


def op_dirichlet_interior(n, h):
    """-d2/dx2 with Dirichlet phi=0 on both faces, solved on the n interior points."""
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = 2.0
        if i > 0:
            A[i, i - 1] = -1.0
        if i < n - 1:
            A[i, i + 1] = -1.0
    return A / h ** 2


def solve_with(bc_t):
    """Solve -lap phi = -e*edd/eps0 with the chosen transverse BC and Dirichlet in z."""
    if bc_t == "neumann":
        ox, oy = op_neumann(nx, dx), op_neumann(ny, dy)
        sx = sy = slice(None)
        mx, my = nx, ny
    elif bc_t == "periodic":
        ox, oy = op_periodic(nx, dx), op_periodic(ny, dy)
        sx = sy = slice(None)
        mx, my = nx, ny
    else:                                    # dirichlet on the transverse faces
        ox, oy = op_dirichlet_interior(nx - 2, dx), op_dirichlet_interior(ny - 2, dy)
        sx, sy = slice(1, -1), slice(1, -1)
        mx, my = nx - 2, ny - 2
    lz_op = op_dirichlet_interior(nz - 2, dz)
    lx, Vx = np.linalg.eigh(ox); ly, Vy = np.linalg.eigh(oy); lz, Vz = np.linalg.eigh(lz_op)
    den = lx[:, None, None] + ly[None, :, None] + lz[None, None, :]
    # periodic/Neumann have a zero mode (constant); pin it (the source is ~neutral)
    den[np.abs(den) < 1e-30] = np.inf
    b = ((-QE) * edd * 1e30 / EPS0)[sx, sy, 1:-1].copy()

    def ax(M, X, k):
        return np.moveaxis(np.tensordot(M, X, axes=([1], [k])), 0, k)

    B = ax(Vx.T, b, 0); B = ax(Vy.T, B, 1); B = ax(Vz.T, B, 2)
    B = B / den
    B = ax(Vx, B, 0); B = ax(Vy, B, 1); B = ax(Vz, B, 2)
    out = np.zeros_like(phg)
    out[sx, sy, 1:-1] = B
    return out


pois = DeviationPoisson(dev["phi_grid"], dsp, dev["coords"], lam_TF=0.0,
                        widths=gauss_charge_widths(dev), smear="gauss",
                        readback="point")
print(f"\n{'transverse BC':<14}{'corr(grid)':>12}{'slope':>9}"
      f"{'grid rms (mV)':>15}{'v rms vs -phi_q (meV)':>23}")
for bc in ("neumann", "periodic", "dirichlet"):
    ph = solve_with(bc)
    a_, b_ = ph.ravel(), phg.ravel()
    c = np.corrcoef(a_, b_)[0, 1]
    sl = float(np.dot(a_ - a_.mean(), b_ - b_.mean())
               / np.dot(a_ - a_.mean(), a_ - a_.mean()))
    rms = np.sqrt((((a_ - a_.mean()) - (b_ - b_.mean())) ** 2).mean()) * 1e3
    # and the quantity that actually matters: the per-atom onsite v
    v_ours = -pois.sample(ph)
    v_ref = -pois.sample(phg)
    d = (v_ours - v_ref) * 1e3
    d -= d.mean()
    print(f"  {bc:<12}{c:12.6f}{sl:9.4f}{rms:15.2f}{np.sqrt((d**2).mean()):23.3f}")
print("\nThe winner identifies QATK's transverse BC; 'v rms' is the column that matters")
print("(it is the onsite potential the SCF actually consumes).")
