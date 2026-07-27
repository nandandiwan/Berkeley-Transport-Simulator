"""Diagnose the terminal-carbon residual in the C-H GNR forward pass.

Decomposes the terminal-atom Mulliken into bulk-arc / closure / spill-in pieces
and runs closure-asymptote and spill toggles, to localize where the ~0.35 me
residual on the outermost C dimer-lines comes from.  Uses QATK's exported Sigma.
"""
import json, numpy as np
from pathlib import Path
from energy_integration import OzakiContour
from negf_functions import KT
from recursion_self_energy import RecursionSelfEnergyLead

DATA = Path("data/TB_ch_gnr_pn_0.004")
meta = json.loads((DATA/"metadata.json").read_text())
Ef = float(meta["fermi_level_eV"]); b = int(meta["n_lead_orbitals"])
H = np.load(DATA/"H_device.npy").astype(complex); S = np.load(DATA/"S_device.npy").astype(complex)
mq = np.load(DATA/"mulliken_qatk_per_atom.npy").astype(float)
opa = np.load(DATA/"orbs_per_atom.npy").astype(int); Z = np.load(DATA/"atomic_numbers.npy")
N = H.shape[0]; nb = N//b
def blk(M,i,j): return M[i*b:(i+1)*b, j*b:(j+1)*b]
off = np.concatenate([[0], np.cumsum(opa)])
def to_atom(no): return np.array([no[off[a]:off[a+1]].sum() for a in range(len(opa))])

SL = np.load(DATA/"qatk_sigma_L.npy").astype(complex); SR = np.load(DATA/"qatk_sigma_R.npy").astype(complex)
if SL.ndim==4: SL,SR = SL[0],SR[0]
leadL = RecursionSelfEnergyLead(H00=blk(H,0,0),H01=blk(H,1,0),H10=blk(H,0,1),
    S00=blk(S,0,0),S01=blk(S,1,0),S10=blk(S,0,1),eta=0.0,max_iter=400,tol=1e-13)
leadR = RecursionSelfEnergyLead(H00=blk(H,nb-1,nb-1),H01=blk(H,nb-2,nb-1),H10=blk(H,nb-1,nb-2),
    S00=blk(S,nb-1,nb-1),S01=blk(S,nb-2,nb-1),S10=blk(S,nb-1,nb-2),eta=0.0,max_iter=400,tol=1e-13)
tauL = lambda z: z*blk(S,1,0)-blk(H,1,0)
tauR = lambda z: z*blk(S,nb-2,nb-1)-blk(H,nb-2,nb-1)

def compute(zbim=1e6):
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64); cE,cw = oc.points_and_weights()
    M = np.zeros((N,N),complex)
    MblL=np.zeros((b,b),complex);MlbL=np.zeros((b,b),complex)
    MblR=np.zeros((b,b),complex);MlbR=np.zeros((b,b),complex); eye=np.eye(N)
    for ip,z in enumerate(cE):
        A=z*S-H; A[:b,:b]-=SL[ip]; A[-b:,-b:]-=SR[ip]; G=np.linalg.solve(A,eye); M+=cw[ip]*G
        gL=leadL.surface_greens_function(z); gR=leadR.surface_greens_function(z)
        MblL+=cw[ip]*(-G[:b,:b]@tauL(z)@gL); MlbL+=cw[ip]*(-gL@tauL(np.conj(z)).conj().T@G[:b,:b])
        MblR+=cw[ip]*(-G[-b:,-b:]@tauR(z)@gR); MlbR+=cw[ip]*(-gR@tauR(np.conj(z)).conj().T@G[-b:,-b:])
    arc=(M.conj().T-M)/(2j*np.pi)
    zb=Ef+1j*zbim
    sLb=leadL.self_energy(zb,side="right"); sRb=leadR.self_energy(zb,side="right")
    A=zb*S-H; A[:b,:b]-=sLb; A[-b:,-b:]-=sRb; Gb=np.linalg.inv(A)
    Cinf=zb*Gb; Cinf=0.5*(Cinf+Cinf.conj().T)
    gLb=leadL.surface_greens_function(zb); gRb=leadR.surface_greens_function(zb)
    CblL=-zb*(Gb[:b,:b]@tauL(zb)@gLb); CblR=-zb*(Gb[-b:,-b:]@tauR(zb)@gRb)
    return dict(arc=arc,Cinf=Cinf,MblL=MblL,MlbL=MlbL,MblR=MblR,MlbR=MlbR,CblL=CblL,CblR=CblR)

def assemble(d, use_spill=True, use_cinf=True):
    P=2*d["arc"]+(d["Cinf"] if use_cinf else np.linalg.inv(S))
    n=np.real(np.diag(P@S)).copy()
    if use_spill:
        PblL=((d["MlbL"].conj().T-d["MblL"])/(1j*np.pi))+d["CblL"]
        PblR=((d["MlbR"].conj().T-d["MblR"])/(1j*np.pi))+d["CblR"]
        n[:b]+=np.real(np.diag(PblL@blk(S,0,1))); n[-b:]+=np.real(np.diag(PblR@blk(S,nb-1,nb-2)))
    return to_atom(n)

termL=[0,4,8,12]; termR=[345,349,353]
def show(tag,na):
    e=(na-mq)*1e3
    print(f"{tag:26s} rms={np.sqrt((e**2).mean()):.4f} max={np.abs(e).max():.4f} "
          f"| termL={e[termL].mean():+.3f} termR={e[termR].mean():+.3f}", flush=True)

d = compute(1e6)
show("base zbim=1e6", assemble(d))
show("NO spill (Cinf only)", assemble(d, use_spill=False))
show("NO Cinf (S^-1)", assemble(d, use_cinf=False))
show("NO spill, NO Cinf", assemble(d, use_spill=False, use_cinf=False))
for zbim in (1e4, 1e5, 1e7, 1e8):
    d2 = compute(zbim); show(f"zbim={zbim:.0e}", assemble(d2))
