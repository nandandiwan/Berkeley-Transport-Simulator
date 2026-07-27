"""Unit tests for the stabilised Gummel loop in ``device_sims.scf``.

These tests exercise ``run_negf_poisson_scf`` with light-weight stub hooks so
the new density-mixing + adaptive trust-radius behaviour can be verified
without pulling in dolfinx, NEGF, or QuantumATK dependencies.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

DEVICE_SIM_DIR = Path(__file__).resolve().parents[1]
if str(DEVICE_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(DEVICE_SIM_DIR))

from scf import SCFConfig, run_negf_poisson_scf  # noqa: E402


def _make_logging_hooks(*, charge_sequence, residual_sequence,
                       density_factory=None):
    """Build deterministic stubs for ``run_negf_poisson_scf``.

    The stubs return a fixed sequence of ``charge_metric`` and
    ``residual`` values across iterations, while remembering the ``mix``
    and ``max_step`` arguments observed by ``solve_poisson_step``.
    """
    state = {"phi": np.zeros(3, dtype=float), "rejects": 0,
             "mix_observed": [], "step_observed": [],
             "density_observed": []}

    def get_phi_orb():
        return state["phi"]

    iter_idx = {"k": 0}

    def compute_density(_phi):
        k = iter_idx["k"]
        if density_factory is None:
            d = {"n_atom": np.full(3, float(k + 1)),
                 "p_atom": np.zeros(3),
                 "J_atom": np.ones(3)}
        else:
            d = density_factory(k)
        return d

    def set_poisson_inputs(density):
        state["density_observed"].append(
            {k: np.asarray(v).copy() for k, v in density.items()})
        k = iter_idx["k"]
        return charge_sequence[min(k, len(charge_sequence) - 1)]

    def solve_poisson_step(mix, max_step):
        state["mix_observed"].append(float(mix))
        state["step_observed"].append(
            None if max_step is None else float(max_step))
        k = iter_idx["k"]
        iter_idx["k"] += 1
        return float(residual_sequence[min(k, len(residual_sequence) - 1)])

    return state, get_phi_orb, compute_density, set_poisson_inputs, solve_poisson_step


def test_legacy_loop_is_backwards_compatible():
    state, get_phi, comp, setp, solve = _make_logging_hooks(
        charge_sequence=[1.0, 0.5, 0.25, 0.125],
        residual_sequence=[1.0, 0.5, 0.25, 1.0e-4],
    )
    history = run_negf_poisson_scf(
        SCFConfig(mix=0.4, max_iter=10, tol=1.0e-3, verbose=False),
        get_phi, comp, setp, solve,
    )
    assert history["residual"][-1] < 1.0e-3
    # Without ``adaptive_mix`` the Picard mix value is unchanged each iter.
    assert state["mix_observed"] == [0.4, 0.4, 0.4, 0.4]
    # No trust-radius adaptation when ``max_phi_step`` is not configured.
    assert all(s is None for s in state["step_observed"])


def test_adaptive_mix_shrinks_only_on_rejection():
    """``mix`` halves on rejection but ignores minor charge upticks.

    A locally-rising |rho| can be the right Newton direction (carriers
    redistribute on the way to convergence). Shrinking ``mix`` on every
    small uptick used to throttle the iteration into the trust-radius
    floor; the new policy only reacts to outright rejections.
    """
    state, get_phi, comp, setp, solve = _make_logging_hooks(
        charge_sequence=[1.0, 1.5, 4.0, 0.5],  # iter-3 trips rejection
        residual_sequence=[1.0, 1.0, 1.0, 1.0e-4],
    )
    cfg = SCFConfig(mix=0.4, max_iter=10, tol=1.0e-3, verbose=False,
                    adaptive_mix=True, min_mix=1.0e-3,
                    mix_shrink=0.5, mix_growth=1.25,
                    reject_grow_factor=2.0)
    run_negf_poisson_scf(cfg, get_phi, comp, setp, solve)
    mixes = state["mix_observed"]
    # Iter 1 uses the initial mix (no prior charge).
    assert mixes[0] == pytest.approx(0.4)
    # Iter 2: minor uptick (1 -> 1.5), mix unchanged.
    assert mixes[1] == pytest.approx(0.4)
    # Iter 3: outright rejection (1.5 -> 4.0 = 2.67x), mix halved.
    assert mixes[2] == pytest.approx(0.2)
    # Iter 4: charge shrank (4 -> 0.5), mix grows but capped at original.
    assert mixes[3] > mixes[2]
    assert mixes[3] <= 0.4 + 1.0e-12


def test_adaptive_trust_radius_shrinks_only_on_rejection():
    state, get_phi, comp, setp, solve = _make_logging_hooks(
        charge_sequence=[1.0, 1.5, 4.0, 0.5],
        residual_sequence=[1.0, 1.0, 1.0, 1.0e-4],
    )
    cfg = SCFConfig(mix=0.4, max_iter=10, tol=1.0e-3, verbose=False,
                    max_phi_step=0.04, min_phi_step=1.0e-3,
                    trust_shrink=0.5, trust_growth=1.5,
                    reject_grow_factor=2.0)
    run_negf_poisson_scf(cfg, get_phi, comp, setp, solve)
    steps = state["step_observed"]
    # First iter uses the configured ceiling.
    assert steps[0] == pytest.approx(0.04)
    # Iter 2: minor uptick (1 -> 1.5), trust radius unchanged.
    assert steps[1] == pytest.approx(0.04)
    # Iter 3: rejection (1.5 -> 4.0 ≥ 2.0x), trust radius halved.
    assert steps[2] == pytest.approx(0.02)
    # Iter 4: charge shrank (4 -> 0.5), trust radius grows back to ceiling.
    assert steps[3] > steps[2]
    assert steps[3] <= 0.04 + 1.0e-12


def test_rejection_path_invokes_on_reject_callback():
    rejects = {"n": 0}

    def _on_reject():
        rejects["n"] += 1

    state, get_phi, comp, setp, solve = _make_logging_hooks(
        charge_sequence=[1.0, 5.0, 0.5, 0.25],  # iter-2 grows by 5x
        residual_sequence=[1.0, 1.0, 1.0, 1.0e-4],
    )
    cfg = SCFConfig(mix=0.4, max_iter=10, tol=1.0e-3, verbose=False,
                    max_phi_step=0.04, min_phi_step=1.0e-4,
                    trust_shrink=0.5, trust_growth=1.5,
                    reject_grow_factor=2.0, on_reject=_on_reject)
    run_negf_poisson_scf(cfg, get_phi, comp, setp, solve)
    # iter-2 charge went 1 -> 5 (>= 2.0x). Expect exactly one rejection.
    assert rejects["n"] == 1
    # Trust radius is shrunk by the rejection branch.
    assert state["step_observed"][1] == pytest.approx(0.02)


def test_density_picard_mixing_blends_old_and_new_density():
    """``density_mix`` < 1 produces a damped charge fed to set_poisson_inputs."""
    seq = [
        {"n_atom": np.array([1.0, 1.0, 1.0]),
         "p_atom": np.zeros(3), "J_atom": np.ones(3)},
        {"n_atom": np.array([2.0, 2.0, 2.0]),
         "p_atom": np.zeros(3), "J_atom": np.ones(3)},
        {"n_atom": np.array([3.0, 3.0, 3.0]),
         "p_atom": np.zeros(3), "J_atom": np.ones(3)},
    ]

    state, get_phi, _comp, setp, solve = _make_logging_hooks(
        charge_sequence=[1.0, 0.5, 1.0e-4],
        residual_sequence=[1.0, 1.0, 1.0e-4],
        density_factory=lambda k: seq[k],
    )
    cfg = SCFConfig(mix=0.4, max_iter=10, tol=1.0e-3, verbose=False,
                    density_mix=0.25)

    def _comp_seq(_phi):
        return seq[len(state["density_observed"])]

    run_negf_poisson_scf(cfg, get_phi, _comp_seq, setp, solve)

    used = state["density_observed"]
    # Iter 1: no prior density, the Poisson sees the bare NEGF result.
    np.testing.assert_allclose(used[0]["n_atom"], 1.0)
    # Iter 2: 0.75 * 1.0 + 0.25 * 2.0 = 1.25
    np.testing.assert_allclose(used[1]["n_atom"], 1.25)
    # Iter 3: 0.75 * 1.25 + 0.25 * 3.0 = 1.6875
    np.testing.assert_allclose(used[2]["n_atom"], 1.6875)


def test_full_density_mix_one_recovers_legacy_behaviour():
    """``density_mix=1.0`` is the no-op path; the Poisson sees raw NEGF."""
    seq = [
        {"n_atom": np.array([1.0]), "p_atom": np.zeros(1), "J_atom": np.ones(1)},
        {"n_atom": np.array([7.0]), "p_atom": np.zeros(1), "J_atom": np.ones(1)},
    ]
    state, get_phi, _comp, setp, solve = _make_logging_hooks(
        charge_sequence=[1.0, 1.0e-4],
        residual_sequence=[1.0, 1.0e-4],
        density_factory=lambda k: seq[k],
    )
    cfg = SCFConfig(mix=0.4, max_iter=5, tol=1.0e-3, verbose=False,
                    density_mix=1.0)

    def _comp_seq(_phi):
        return seq[len(state["density_observed"])]

    run_negf_poisson_scf(cfg, get_phi, _comp_seq, setp, solve)
    used = state["density_observed"]
    np.testing.assert_allclose(used[0]["n_atom"], 1.0)
    np.testing.assert_allclose(used[1]["n_atom"], 7.0)
