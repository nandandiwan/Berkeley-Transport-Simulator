"""Calibrate the Poisson charge SOURCE against QATK at the frozen fixed point.

The SCF only needs the per-atom potential phi_i (smooth, long-range), not QATK's
full real-space edd. So instead of reproducing edd, ask directly: given QATK's
OWN converged Mulliken n_i, what atom-charge model + smearing makes the 3D vacuum
Poisson reproduce QATK's phi_qatk(z)? That is the n->phi map the SCF iterates, and
its fixed-point error is the achievable floor. We sweep the smearing shape/width.

    python tests/diagnostics/validate_gnr_source_calibration.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

_SRC = Path(__file__).resolve().parents[2]
for p in (_SRC, _SRC / "negf", _SRC / "poisson", _SRC / "tests" / "diagnostics"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from probe_gnr_scf3d import build_poisson    # reuse fast-diagonalization Poisson

DATA = _SRC / "data" / "TB_gnr_pn_0.004"
EPS0 = 8.8541878128e-12; QE = 1.602176634e-19; ANG = 1e-10


def main():
    meta = json.loads((DATA / "metadata.json").read_text())
    zj = float(meta["junction_z_angstrom"]); comp = meta["doping_compensation_per_atom"]
    coords = np.load(DATA / "central_coords_angstrom.npy"); z = coords[:, 2]
    mq = np.load(DATA / "mulliken_qatk_per_atom.npy")
    phi_q_grid = np.load(DATA / "phi_qatk_grid_V.npy")
    dsp = np.load(DATA / "grid_spacing_A.npy")
    phi_q_z = np.load(DATA / "phi_qatk_z_avg_V.npy"); phi_q_ax = np.load(DATA / "phi_qatk_axis_z_A.npy")
    phi_q_at = np.interp(z, phi_q_ax, phi_q_z)

    NdNa = np.where(z < zj - 1e-6, comp["p_type"], comp["n_type"])
    n_neutral = 1.0 + NdNa
    dn = mq - n_neutral                       # QATK fixed-point electron excess vs bg

    nx, ny, nz = phi_q_grid.shape
    Vbi = float(phi_q_grid[:, :, -1].mean() - phi_q_grid[:, :, 0].mean())
    solve, cz, Kz = build_poisson(nx, ny, nz, dsp, kappa2=0.0)   # bare Poisson (no screening)
    gx = np.arange(nx)*dsp[0]; gy = np.arange(ny)*dsp[1]; gz = np.arange(nz)*dsp[2]
    dvol = float(np.prod(dsp))

    def smear(dn, shape, w):
        # w scalar -> isotropic; w=(wx,wy,wz) -> anisotropic Gaussian
        wx, wy, wz = (w, w, w) if np.isscalar(w) else w
        rho = np.zeros((nx, ny, nz)); cut = 5*max(wx, wy, wz)
        for (x, y, zc), q in zip(coords, dn):
            ix = np.where(np.abs(gx-x) < cut)[0]; iy = np.where(np.abs(gy-y) < cut)[0]
            iz = np.where(np.abs(gz-zc) < cut)[0]
            X, Y, Z = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
            if shape == "aniso":
                g = np.exp(-0.5*(((X-x)/wx)**2 + ((Y-y)/wy)**2 + ((Z-zc)/wz)**2))
            else:
                r = np.sqrt((X-x)**2 + (Y-y)**2 + (Z-zc)**2)
                g = np.exp(-0.5*(r/wx)**2) if shape == "gauss" else np.exp(-r/wx)
            g /= g.sum()*dvol
            rho[np.ix_(ix, iy, iz)] += q*g
        return rho

    def phi_from(rho_e):
        rho_C = (-QE)*rho_e*1e30
        b = (rho_C/EPS0)[:, :, 1:-1].copy()
        b[:, :, 0] += cz*0.0; b[:, :, -1] += cz*Vbi
        phi = np.zeros((nx, ny, nz)); phi[:, :, -1] = Vbi
        phi[:, :, 1:-1] = solve(b.reshape(-1)).reshape(nx, ny, Kz)
        # sample at atoms (trilinear)
        out = np.empty(len(coords))
        for a, (x, y, zc) in enumerate(coords):
            fi=np.clip(x/dsp[0],0,nx-1.001); fj=np.clip(y/dsp[1],0,ny-1.001); fk=np.clip(zc/dsp[2],0,nz-1.001)
            i0,j0,k0=int(fi),int(fj),int(fk); dx,dy,dz=fi-i0,fj-j0,fk-k0
            v=0.0
            for a2 in (0,1):
                for b2 in (0,1):
                    for c2 in (0,1):
                        w_=(1-dx if a2==0 else dx)*(1-dy if b2==0 else dy)*(1-dz if c2==0 else dz)
                        v+=w_*phi[i0+a2,j0+b2,k0+c2]
            out[a]=v
        return out

    rms = lambda e: float(np.sqrt(np.mean(e**2)))
    print(f"Vbi={Vbi:.4f} V.  phi(z) from QATK n_i, various smearing vs phi_qatk:")
    print(f"{'shape':>7} {'w(Å)':>18} {'phi rms(mV)':>12} {'phi max(mV)':>12}")
    cfgs = [("slater",3.0), ("gauss",4.5),
            # anisotropic (wx,wy,wz): confine transverse ~edd x-decay, sweep z
            ("aniso",(1.0,1.5,1.0)), ("aniso",(1.0,1.5,1.5)), ("aniso",(1.0,1.5,2.0)),
            ("aniso",(1.5,2.0,1.5)), ("aniso",(1.5,2.5,2.0)), ("aniso",(2.0,3.0,2.0)),
            ("aniso",(1.0,3.7,1.5))]  # wy~half ribbon width
    for shape, w in cfgs:
        pb = phi_from(smear(dn, shape, w))
        e = (pb - phi_q_at)*1e3
        wl = f"{w}" if not np.isscalar(w) else f"{w:.2f}"
        print(f"{shape:>7} {wl:>18} {rms(e):12.2f} {np.abs(e).max():12.2f}")


if __name__ == "__main__":
    main()
