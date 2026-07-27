"""Process-pool workers for parallelized bias-driver hot paths."""
from __future__ import annotations

import numpy as np

from lead_self_energy import SanchoRubioLead
from negf_si import (
    equilibrium_observables_one_k,
    upper_arc_equilibrium_population_recursive,
)

_SIGMA_CONTOUR_STATE: dict = {}
_NEGF_OZAKI_K_STATE: dict = {}


def _init_sigma_contour_worker(
    H00_phi_k, H01_phi_k, H10_phi_k, S00_k, S01_k, S10_k, contour_E,
):
    _SIGMA_CONTOUR_STATE.clear()
    _SIGMA_CONTOUR_STATE.update({
        "H00_phi_k": np.asarray(H00_phi_k, dtype=np.complex128),
        "H01_phi_k": np.asarray(H01_phi_k, dtype=np.complex128),
        "H10_phi_k": np.asarray(H10_phi_k, dtype=np.complex128),
        "S00_k": np.asarray(S00_k, dtype=np.complex128),
        "S01_k": np.asarray(S01_k, dtype=np.complex128),
        "S10_k": np.asarray(S10_k, dtype=np.complex128),
        "contour_E": np.asarray(contour_E, dtype=np.complex128),
    })


def sigma_contour_row_worker(ik: int):
    s = _SIGMA_CONTOUR_STATE
    ik = int(ik)
    lead = SanchoRubioLead(
        H00=s["H00_phi_k"][ik], H01=s["H01_phi_k"][ik],
        H10=s["H10_phi_k"][ik],
        S00=s["S00_k"][ik], S01=s["S01_k"][ik], S10=s["S10_k"][ik],
        eta=0.0, max_iter=400, tol=1.0e-12)
    row = np.zeros((s["contour_E"].size, s["H00_phi_k"].shape[1],
                    s["H00_phi_k"].shape[1]), dtype=np.complex128)
    for ip, z_pole in enumerate(s["contour_E"]):
        row[ip] = lead.self_energy(complex(z_pole), side="right")
    return ik, row


def _init_negf_ozaki_k_worker(
    H_dev_k, S_dev_k, qsigL, qsigR, cE, cw, baseline, kweights,
):
    _NEGF_OZAKI_K_STATE.clear()
    _NEGF_OZAKI_K_STATE.update({
        "H_dev_k": np.asarray(H_dev_k, dtype=np.complex128),
        "S_dev_k": np.asarray(S_dev_k, dtype=np.complex128),
        "qsigL": np.asarray(qsigL, dtype=np.complex128),
        "qsigR": np.asarray(qsigR, dtype=np.complex128),
        "cE": np.asarray(cE, dtype=np.complex128),
        "cw": np.asarray(cw, dtype=np.complex128),
        "baseline": float(baseline),
        "kweights": np.asarray(kweights, dtype=np.float64),
    })


def negf_ozaki_k_worker(args):
    ik, delta_phi_orb = args
    s = _NEGF_OZAKI_K_STATE
    ik = int(ik)
    delta_phi_orb = np.asarray(delta_phi_orb, dtype=np.complex128)
    H = s["H_dev_k"][ik].copy()
    diag = np.arange(H.shape[0])
    H[diag, diag] -= delta_phi_orb
    S = s["S_dev_k"][ik]
    n_orb_k = upper_arc_equilibrium_population_recursive(
        H, S,
        sigma_fn=lambda *a, **kw_: (_ for _ in ()).throw(
            RuntimeError("cache only")),
        contour_E=s["cE"],
        contour_weights=s["cw"],
        eta=0.0,
        population_model="mulliken",
        SL_arc_cache=s["qsigL"][ik],
        SR_arc_cache=s["qsigR"][ik],
        hermitise=True,
        baseline_per_orbital=s["baseline"],
    )
    return float(s["kweights"][ik]) * n_orb_k


def negf_ozaki_k_dm_worker(args):
    """Parallel task: weighted Mulliken + weighted ``P_k`` at one k-point."""
    ik, delta_phi_orb = args
    s = _NEGF_OZAKI_K_STATE
    ik = int(ik)
    n_orb_k, P_k = equilibrium_observables_one_k(
        s["H_dev_k"][ik], s["S_dev_k"][ik], delta_phi_orb,
        s["qsigL"][ik], s["qsigR"][ik], s["cE"], s["cw"],
        hermitise=True, baseline_per_orbital=s["baseline"])
    w = float(s["kweights"][ik])
    return w * n_orb_k, w * P_k


def kweighted_equilibrium_observables_pool(
    H_dev_k,
    S_dev_k,
    kweights,
    delta_phi_orb,
    qsigL,
    qsigR,
    cE,
    cw,
    *,
    baseline_per_orbital: float = 0.0,
    n_workers: int = 8,
):
    """k-weighted Mulliken + DM using the same process pool as SCF drivers."""
    from concurrent.futures import ProcessPoolExecutor

    from negf_si import kweighted_equilibrium_observables
    from parallel_pool import clamp_workers

    H_dev_k = np.asarray(H_dev_k, dtype=np.complex128)
    n_k, n_orb, _ = H_dev_k.shape
    delta_phi_orb = np.asarray(delta_phi_orb, dtype=np.complex128)
    nw = clamp_workers(n_workers, n_k)
    if nw <= 1:
        return kweighted_equilibrium_observables(
            H_dev_k, S_dev_k, kweights, delta_phi_orb, qsigL, qsigR,
            cE, cw, baseline_per_orbital=baseline_per_orbital)

    initargs = (
        H_dev_k, S_dev_k, qsigL, qsigR, cE, cw,
        float(baseline_per_orbital), kweights,
    )
    n_acc = np.zeros(n_orb, dtype=np.float64)
    P_acc = np.zeros((n_orb, n_orb), dtype=np.complex128)
    tasks = [(ik, delta_phi_orb) for ik in range(n_k)]
    with ProcessPoolExecutor(
            max_workers=nw,
            initializer=_init_negf_ozaki_k_worker,
            initargs=initargs) as pool:
        for n_part, P_part in pool.map(negf_ozaki_k_dm_worker, tasks, chunksize=1):
            n_acc += n_part
            P_acc += P_part
    return n_acc, P_acc


_TRANSPORT_K_STATE: dict = {}
_TRANSPORT_E_STATE: dict = {}


def _init_transport_energy_worker(
    H_dev_k, S_dev_k, SL_TE_kE, SR_TE_kE, E_grid_eV, energy_indices,
    delta_phi, kweights, transport_eta_eV,
):
    delta_arr = (None if delta_phi is None
                 else np.asarray(delta_phi, dtype=np.complex128))
    _TRANSPORT_E_STATE.clear()
    _TRANSPORT_E_STATE.update({
        "H_dev_k": np.asarray(H_dev_k, dtype=np.complex128),
        "S_dev_k": np.asarray(S_dev_k, dtype=np.complex128),
        "SL_TE_kE": np.asarray(SL_TE_kE, dtype=np.complex128),
        "SR_TE_kE": np.asarray(SR_TE_kE, dtype=np.complex128),
        "E_grid_eV": np.asarray(E_grid_eV, dtype=np.float64),
        "energy_indices": np.asarray(energy_indices, dtype=np.intp),
        "delta_phi": delta_arr,
        "kweights": np.asarray(kweights, dtype=np.float64),
        "transport_eta_eV": float(transport_eta_eV),
        "n_lead": int(np.asarray(SL_TE_kE).shape[-1]),
        "n_k": int(np.asarray(H_dev_k).shape[0]),
    })


def transport_energy_worker(idx: int):
    """k-summed T(E) for one energy index (parallel task)."""
    from caroli_kernel import caroli_T_at_kE

    s = _TRANSPORT_E_STATE
    idx = int(idx)
    iE = int(s["energy_indices"][idx])
    E_c = complex(float(s["E_grid_eV"][iE]), s["transport_eta_eV"])
    delta = s["delta_phi"]
    T_at_E = 0.0
    n_lead = s["n_lead"]
    for ik in range(s["n_k"]):
        H_k = s["H_dev_k"][ik]
        if delta is not None:
            H_k = H_k.copy()
            d = np.arange(H_k.shape[0])
            H_k[d, d] -= delta
        T_at_E += float(s["kweights"][ik]) * caroli_T_at_kE(
            H_k, s["S_dev_k"][ik],
            s["SL_TE_kE"][ik, iE], s["SR_TE_kE"][ik, iE],
            E_c, n_lead)
    return idx, T_at_E


def caroli_transmission_spectrum(
    H_dev_k,
    S_dev_k,
    SL_TE_kE,
    SR_TE_kE,
    E_grid_eV,
    kweights,
    *,
    delta_phi=None,
    transport_eta_eV=1.0e-4,
    energy_indices=None,
    n_workers=None,
    progress_interval: int = 0,
    progress_t_qatk=None,
):
    """Return T(E) on ``energy_indices`` via energy-parallel Caroli solves."""
    from concurrent.futures import ProcessPoolExecutor

    from parallel_pool import clamp_workers, default_transport_workers

    E_grid_eV = np.asarray(E_grid_eV, dtype=np.float64)
    n_E = int(E_grid_eV.size)
    if energy_indices is None:
        energy_indices = np.arange(n_E, dtype=np.intp)
    else:
        energy_indices = np.asarray(energy_indices, dtype=np.intp)
    n_eval = int(energy_indices.size)
    T_eval = np.zeros(n_eval, dtype=np.float64)

    nw = clamp_workers(default_transport_workers(n_workers), n_eval)
    init_args = (
        H_dev_k, S_dev_k, SL_TE_kE, SR_TE_kE, E_grid_eV, energy_indices,
        delta_phi, kweights, transport_eta_eV,
    )

    def _store(idx: int, T_val: float) -> None:
        T_eval[int(idx)] = float(T_val)

    if nw <= 1:
        _init_transport_energy_worker(*init_args)
        for idx in range(n_eval):
            _, T_val = transport_energy_worker(idx)
            _store(idx, T_val)
        return T_eval

    chunksize = max(1, n_eval // (nw * 4))
    with ProcessPoolExecutor(
            max_workers=nw,
            initializer=_init_transport_energy_worker,
            initargs=init_args) as pool:
        done = 0
        for idx, T_val in pool.map(
                transport_energy_worker, range(n_eval),
                chunksize=chunksize):
            _store(idx, T_val)
            done += 1
            if (progress_interval > 0
                    and (done % progress_interval == 0 or done == n_eval)):
                iE = int(energy_indices[idx])
                msg = (f"  E[{done:4d}/{n_eval}] = "
                       f"{E_grid_eV[iE]:+.3f} eV  T_B={T_val:.4f}")
                if progress_t_qatk is not None:
                    msg += f"  T_Q={float(progress_t_qatk[iE]):.4f}"
                print(msg, flush=True)
    return T_eval


def _init_transport_k_worker(
    H_dev_k, S_dev_k, SL_TE_kE, SR_TE_kE, E_grid_eV,
    delta_phi, mu_L_eV, mu_R_eV, kweights, inner_workers,
    transport_eta_eV=1.0e-4,
):
    _TRANSPORT_K_STATE.clear()
    _TRANSPORT_K_STATE.update({
        "H_dev_k": np.asarray(H_dev_k, dtype=np.complex128),
        "S_dev_k": np.asarray(S_dev_k, dtype=np.complex128),
        "SL_TE_kE": np.asarray(SL_TE_kE, dtype=np.complex128),
        "SR_TE_kE": np.asarray(SR_TE_kE, dtype=np.complex128),
        "E_grid_eV": np.asarray(E_grid_eV, dtype=np.float64),
        "delta_phi": np.asarray(delta_phi, dtype=np.complex128),
        "mu_L_eV": float(mu_L_eV),
        "mu_R_eV": float(mu_R_eV),
        "kweights": np.asarray(kweights, dtype=np.float64),
        "inner_workers": int(inner_workers),
        "transport_eta_eV": float(transport_eta_eV),
    })


def transport_k_worker(ik: int):
    """k-resolved T(E) via overlap-aware Caroli (validated vs QATK).

    Prefer ``caroli_transmission_spectrum`` for production; this helper
    remains for per-k diagnostics.
    """
    from caroli_kernel import caroli_T_at_kE

    s = _TRANSPORT_K_STATE
    ik = int(ik)
    H_eff_k = s["H_dev_k"][ik].copy()
    d = np.arange(H_eff_k.shape[0])
    H_eff_k[d, d] -= s["delta_phi"]
    S_k = s["S_dev_k"][ik]
    n_lead = int(s["SL_TE_kE"].shape[-1])
    eta = float(s["transport_eta_eV"])
    T_E_k = np.zeros(s["E_grid_eV"].size, dtype=np.float64)
    for iE, E_re in enumerate(s["E_grid_eV"]):
        T_E_k[iE] = caroli_T_at_kE(
            H_eff_k, S_k,
            s["SL_TE_kE"][ik, iE], s["SR_TE_kE"][ik, iE],
            complex(float(E_re), eta), n_lead)
    return float(s["kweights"][ik]) * T_E_k
