"""GNR PN junction self-consistent NEGF + dolfinx 3D vacuum Poisson vs QATK.

Runs bare_h_equilibrium_scf with poisson_mode='berkeley' (dolfinx PoissonFE3D) on
the GNR: FEM box = QATK cell (fem_box_lengths_angstrom), eps_r=1 (metadata),
per-atom NdNa smeared (ndna_mode='atoms'), QATK-frame (phi_ref='profile').
"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "8")
sys.path[:0] = ['.', 'negf', 'poisson', 'tests/diagnostics']
import numpy as np
from pathlib import Path
from bare_h_equilibrium_scf import BareHEquilibriumSCF, BareHEquilibriumSCFConfig

D = Path('data/TB_gnr_pn_0.004')
mi = int(sys.argv[1]) if len(sys.argv) > 1 else 20

def diag(st):
    n = np.asarray(st['density']['n_atom'])
    print("    n_tot=%.3f  n-1=[%.2f,%.2f] me" % (n.sum(), (n.min()-1)*1e3, (n.max()-1)*1e3), flush=True)

cfg = BareHEquilibriumSCFConfig(
    data_dir=D, reference_dir=D, sigma_dir=D, geometry_dir=D,
    concentration_cm3=0.0, poisson_mode='berkeley', poisson_contact_mode='dirichlet',
    phi_ref_mode='profile', vbi_V=None, mesh_resolution=(12, 16, 200),
    max_iter=mi, mix=0.3, density_mix=1.0, max_phi_step=2.0, tol=1e-4,
    equivalent_bulk_graft=False, n_workers=1, verbose=True, iter_callback=diag)
res = BareHEquilibriumSCF(cfg).run()

z = np.load(D/'central_coords_angstrom.npy')[:, 2]; o = np.argsort(z)
mq = np.load(D/'mulliken_qatk_per_atom.npy')[o]; nb = res.n_atom[o]; pb = res.phi_atom_V[o]
pq = np.interp(z[o], np.load(D/'phi_qatk_axis_z_A.npy'), np.load(D/'phi_qatk_z_avg_V.npy'))
dn = (nb-mq)*1e3
print("="*60)
print("GNR dolfinx NEGF-Poisson vs QATK")
print("  Vbi: Berkeley=%.4f QATK=%.4f" % (pb[-5:].mean()-pb[:5].mean(), pq[-5:].mean()-pq[:5].mean()))
print("  n(z) vs QATK: rms=%.4f me  max=%.4f me" % (np.sqrt(np.mean(dn**2)), np.abs(dn).max()))
print("  phi(z) vs QATK: rms=%.2f mV  max=%.2f mV" % (np.sqrt(np.mean(((pb-pq)*1e3)**2)), np.abs((pb-pq)*1e3).max()))
np.save(D/'berk_scf_n_atom.npy', res.n_atom); np.save(D/'berk_scf_phi_atom_V.npy', res.phi_atom_V)
