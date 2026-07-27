"""Phase-1 calibration: does an ORBITAL-RESOLVED real-space Hartree reproduce the
true DFTB onsite shift phi_exact, breaking the ~50 mV per-atom-monopole floor?

Isolates the electrostatics (feeds QATK's EXACT doped Mulliken deviation, not an
SCF density).  Compares three onsite models, all sourced by the same 3D vacuum
Poisson of a smeared difference charge on QATK's grid:

  (A) monopole / point-sample     : phi_a = phi(r_a)         [the current loop]
  (B) shell-average, width=zeta   : phi_a = <g_a(r) phi(r)>  (wavefunction Slater)
  (C) shell-average, width=3.2 U   : phi_a = <g_a(r) phi(r)>  (DFTB2 gamma charge)

Target = phi_exact = v_neutral - v_doped, extracted per-atom from the H diagonals
(v = diag(H) - IP).  A model wins if corr>0.99, slope~1, de-sloped floor << 50 mV
on the interior (L2-L7).  The winner's (smear, average) pair becomes the loop's
new Poisson operator.
"""
import os, sys, json
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
from pathlib import Path
import numpy as np

_SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_SRC / "simulations" / "ch_gnr"))
for p in ("", "negf", "poisson"):
    sys.path.insert(0, str(_SRC / p))
from ch_gnr_equilibrium import load_device, dopant_ion_per_atom, ANG, QE, EPS0, _d2

BOHR_A = 0.52917721092
HARTREE_eV = 27.211386

Dd = _SRC / "data" / "TB_ch_gnr_pn_0.004"
D0 = _SRC / "data" / "TB_ch_gnr_pn_0"
dev = load_device(str(Dd))
S = dev["S"]; opa = dev["opa"]; off = dev["off"]; b = dev["block"]
Z = dev["Z"]; coords = dev["coords"]; dsp = dev["dsp"]
N = dev["H"].shape[0]; nb = N // b
lay = np.array([off[a] // b for a in range(len(opa))])
interior = (lay >= 2) & (lay <= nb - 3)

# ---- phi_exact = v_neutral - v_doped, per atom (from H diagonals - IP) ----
J = json.load(open(D0 / "huckel_params.json"))
def ipl(el):
    o = []
    for x in J["elements"][el]["orbitals"]:
        o += [x["ionization_potential_eV"]] * (2 * x["l"] + 1)
    return o
IPC = ipl("C"); IPH = ipl("H")
ip = np.concatenate([(IPC if Z[a] == 6 else IPH) for a in range(len(opa))])
H0 = np.load(D0 / "H_device.npy").real
Hd = np.load(Dd / "H_device.npy").real
v0 = np.diag(H0) - ip
vd = np.diag(Hd) - ip
va = lambda v: np.array([v[off[a]:off[a + 1]].mean() for a in range(len(opa))])
phi_exact = va(v0) - va(vd)                    # the true onsite shift, per atom

# ---- source charge = QATK doped Mulliken deviation - dopant ion ----
n_neutral = np.load(D0 / "mulliken_qatk_per_atom.npy").astype(float)
n_qatk = dev["n_ref"]
dop = dopant_ion_per_atom(dev)
src = (n_qatk - n_neutral) - dop               # net electron-equiv source charge

# ---- Poisson solver (device Dirichlet z-faces, Neumann transverse) ----
nx, ny, nz = dev["phi_grid"].shape
dx, dy, dz = dsp * ANG
Kz = nz - 2
lam_TF = 0.0                                    # calibration: pure vacuum, no screen
kappa2 = 0.0
lx, Vx = np.linalg.eigh(_d2(nx, dx, False))
ly, Vy = np.linalg.eigh(_d2(ny, dy, False))
lz, Vz = np.linalg.eigh(_d2(Kz, dz, True))
denom = lx[:, None, None] + ly[None, :, None] + lz[None, None, :] + kappa2
def _ax(M, X, ax):
    return np.moveaxis(np.tensordot(M, X, axes=([1], [ax])), 0, ax)
def solve(rho):                                 # rho on full grid (e/A^3) -> phi (V)
    bb = ((-QE) * rho * 1e30 / EPS0)[:, :, 1:-1]
    B = bb.reshape(nx, ny, Kz)
    B = _ax(Vx.T, B, 0); B = _ax(Vy.T, B, 1); B = _ax(Vz.T, B, 2)
    B = B / denom
    B = _ax(Vx, B, 0); B = _ax(Vy, B, 1); B = _ax(Vz, B, 2)
    phi = np.zeros((nx, ny, nz)); phi[:, :, 1:-1] = B
    return phi

gx = np.arange(nx) * dsp[0]; gy = np.arange(ny) * dsp[1]; gz = np.arange(nz) * dsp[2]
dvol = float(np.prod(dsp))

def build_stamps(width_per_atom, cut_mult=6.0):
    """Normalized exponential shell density exp(-r/w)/norm, per atom."""
    stamps = []
    for a, (x, y, zc) in enumerate(coords):
        w = width_per_atom[a]; cut = cut_mult * w
        ix = np.where(np.abs(gx - x) < cut)[0]
        iy = np.where(np.abs(gy - y) < cut)[0]
        iz = np.where(np.abs(gz - zc) < cut)[0]
        X, Y, Zc = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
        r = np.sqrt((X - x) ** 2 + (Y - y) ** 2 + (Zc - zc) ** 2)
        g = np.exp(-r / w)
        g /= g.sum() * dvol                     # grid-normalized: sum(g)*dvol = 1
        stamps.append((ix, iy, iz, g))
    return stamps

def smear(stamps, q):
    rho = np.zeros((nx, ny, nz))
    for (ix, iy, iz, g), qa in zip(stamps, q):
        rho[np.ix_(ix, iy, iz)] += qa * g
    return rho

def point_sample(phi):
    out = np.empty(len(coords))
    for a, (x, y, zc) in enumerate(coords):
        fi = np.clip(x / dsp[0], 0, nx - 1.001); fj = np.clip(y / dsp[1], 0, ny - 1.001)
        fk = np.clip(zc / dsp[2], 0, nz - 1.001)
        i0, j0, k0 = int(fi), int(fj), int(fk)
        ddx, ddy, ddz = fi - i0, fj - j0, fk - k0
        v = 0.0
        for u in (0, 1):
            for w2 in (0, 1):
                for t in (0, 1):
                    wt = (1 - ddx if u == 0 else ddx) * (1 - ddy if w2 == 0 else ddy) * (1 - ddz if t == 0 else ddz)
                    v += wt * phi[i0 + u, j0 + w2, k0 + t]
        out[a] = v
    return out

def shell_average(stamps, phi):
    out = np.empty(len(coords))
    for a, (ix, iy, iz, g) in enumerate(stamps):
        out[a] = float((g * phi[np.ix_(ix, iy, iz)]).sum() * dvol)
    return out

# the loop's imposed harmonic Vbi ramp (Dirichlet BC), added to the screening phi
zc = coords[:, 2]
Vbi = float(dev["phi_grid"][:, :, -1].mean() - dev["phi_grid"][:, :, 0].mean())
ramp_atom = Vbi * (zc - zc.min()) / (zc.max() - zc.min())

def score(name, phi_screen_sampled):
    pred = ramp_atom + phi_screen_sampled       # phi = ramp + screening (loop form)
    p = pred[interior]; t = phi_exact[interior]
    corr = np.corrcoef(p, t)[0, 1]
    rms = np.sqrt(((p - t) ** 2).mean()) * 1e3
    # screening residual only (both minus the common ramp), de-meaned
    ps = (p - ramp_atom[interior]); ts = (t - ramp_atom[interior])
    fine = np.sqrt((((ps - ps.mean()) - (ts - ts.mean())) ** 2).mean()) * 1e3
    print("  %-28s corr=%.5f  raw_rms(phi vs phi_exact)=%6.2f mV  screen_fine=%6.2f mV"
          % (name, corr, rms, fine))

# widths
U_C = J["elements"]["C"]["hubbard_U_eV"][0] / HARTREE_eV     # Hartree
U_H = J["elements"]["H"]["hubbard_U_eV"][0] / HARTREE_eV
tau_C = 3.2 * U_C; tau_H = 3.2 * U_H                         # 1/Bohr (DFTB2 gamma)
w_tauU = np.where(Z == 6, 1.0 / (tau_C / BOHR_A), 1.0 / (tau_H / BOHR_A))  # 1/e length (A)
zC = J["elements"]["C"]["orbitals"][0]["zeta_invBohr"][0]
zH = J["elements"]["H"]["orbitals"][0]["zeta_invBohr"][0]
# density ~ exp(-2 zeta r): 1/e length = 1/(2 zeta)
w_zeta = np.where(Z == 6, BOHR_A / (2 * zC), BOHR_A / (2 * zH))
w_aorb = np.full(len(Z), 3.0)                               # the loop's current a_orb=3 A

print("phi_exact interior: rms=%.2f mV  span=[%.1f, %.1f] mV"
      % (np.sqrt((phi_exact[interior]**2).mean())*1e3,
         phi_exact[interior].min()*1e3, phi_exact[interior].max()*1e3))
print("tau=3.2U  width(C)=%.3f A width(H)=%.3f A | zeta width(C)=%.3f A" %
      (w_tauU[Z==6][0], w_tauU[Z==1][0], w_zeta[Z==6][0]))
print("-" * 92)

for wname, w in [("a_orb=3.0", w_aorb), ("zeta", w_zeta), ("tau=3.2U", w_tauU)]:
    stamps = build_stamps(w)
    phi = solve(smear(stamps, src))
    score("point-sample   [%s]" % wname, point_sample(phi))
    score("shell-average  [%s]" % wname, shell_average(stamps, phi))
