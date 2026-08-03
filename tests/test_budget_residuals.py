"""Discrete mass- and energy-budget closure of the finite-volume solver.

These are the quantitative conservation tests for the primary solver:
each one takes the budgets the solver accumulates inside its time loop
(:class:`~gt_theory.solvers.column_fvm_permafoam.BudgetDiagnostics`) and
checks that the discrete balance closes at the level the numerics allow.

The tolerances are deliberately regime-dependent, because the residual is
not one error but three, and they do not have the same size:

* **Unfrozen, conduction only** -- the balances are linear, the Picard loop
  converges in a couple of iterations, and both budgets close to ~1e-6.
* **Freeze-thaw, scheme level** -- the apparent-heat-capacity PDE is what
  the solver actually discretises, so its residual is bounded by the
  Picard tolerance and the under-relaxation, not by the time step.
* **Freeze-thaw, enthalpy level** -- the conservative enthalpy balance is
  *not* what is discretised.  The apparent heat capacity is a chord
  approximation to dH/dT, so this residual is a genuine discretisation
  error of order the time step, percent-level at daily steps.  The test
  that matters here is that it *refines away* (``test_enthalpy_budget_
  residual_refines_with_dt``), which is what distinguishes a chord error
  from a sign error or a missing term.
"""

from __future__ import annotations

import numpy as np
import pytest

from gt_theory.solvers.column_fvm_permafoam import (
    BudgetDiagnostics,
    run_column_fvm_permafoam,
)

YEAR_S = 365.25 * 86400.0


def _hydrostatic(nz: int, dz: float) -> np.ndarray:
    return 1000.0 * 9.81 * (np.arange(nz) + 0.5) * dz


def _conduction_run(**overrides):
    """Warm, essentially impermeable column: pure conduction, no phase change."""
    kw = dict(
        depth_max_m=20.0,
        dz_m=0.2,
        duration_s=2.0 * YEAR_S,
        dt_s=86400.0,
        porosity=0.30,
        K_zz=1.0e-20,
        T_f=-50.0,  # far below any temperature reached: never freezes
        sat=10.0,
        T_init=0.0,
        bot_p_bc="neumann_hydrostatic",
        p_init=_hydrostatic(100, 0.2),
    )
    kw.update(overrides)
    return run_column_fvm_permafoam(**kw)


def _freeze_run(dt_s: float = 86400.0, **overrides):
    """Seasonal surface wave crossing the freezing point, 2 years."""
    duration = 2.0 * YEAR_S
    nt = int(round(duration / dt_s)) + 1
    t = np.arange(nt) * dt_s
    sat = -4.0 + 12.0 * np.sin(2.0 * np.pi * t / YEAR_S)
    kw = dict(
        depth_max_m=10.0,
        dz_m=0.1,
        duration_s=duration,
        dt_s=dt_s,
        porosity=0.35,
        K_zz=1.0e-15,
        T_f=0.0,
        dTc=1.0,
        sat=sat,
        T_init=-2.0,
        bot_p_bc="neumann_hydrostatic",
        p_init=_hydrostatic(100, 0.1),
    )
    kw.update(overrides)
    return run_column_fvm_permafoam(**kw)


# ---------------------------------------------------------------------------
# Wiring: the diagnostics exist, are shaped right, and are self-consistent.
# ---------------------------------------------------------------------------


def test_budgets_are_populated_and_well_shaped() -> None:
    res = _conduction_run()
    nsteps = res.t.size - 1
    for budget in (res.mass_budget, res.energy_budget_scheme, res.energy_budget_enthalpy):
        assert isinstance(budget, BudgetDiagnostics)
        assert budget.equation
        assert budget.units
        for arr in (budget.storage, budget.boundary_influx, budget.source, budget.residual):
            assert arr.shape == (nsteps,)
            assert np.all(np.isfinite(arr))
    for series in (
        res.mass_flux_top,
        res.mass_flux_bot,
        res.heat_flux_top,
        res.heat_flux_bot,
    ):
        assert series.shape == (nsteps,)
        assert np.all(np.isfinite(series))


def test_residual_is_the_stated_combination() -> None:
    """``residual = storage - (boundary_influx + source)`` exactly."""
    res = _freeze_run()
    for budget in (res.mass_budget, res.energy_budget_scheme, res.energy_budget_enthalpy):
        expected = budget.storage - (budget.boundary_influx + budget.source)
        np.testing.assert_allclose(budget.residual, expected, rtol=0.0, atol=0.0)


def test_source_is_the_sum_of_its_applied_terms() -> None:
    """The mass ``source`` group must equal exactly the terms the solver
    applies -- and must NOT silently include the omitted phase-change term."""
    res = _freeze_run()
    mb = res.mass_budget
    applied = (
        mb.terms["thermal_expansion"]
        + mb.terms["phase_change_applied"]
        + mb.terms["volumetric_source"]
    )
    np.testing.assert_allclose(mb.source, applied, rtol=0.0, atol=0.0)
    assert np.all(mb.terms["phase_change_applied"] == 0.0)  # flag off by default


# ---------------------------------------------------------------------------
# Closure.
# ---------------------------------------------------------------------------


def test_unfrozen_conduction_budgets_close() -> None:
    """No phase change: nothing distinguishes the enthalpy balance from the
    apparent-heat-capacity one, so both must close to solver precision."""
    res = _conduction_run()
    assert res.mass_budget.residual_normalized < 1.0e-4
    assert res.energy_budget_scheme.residual_normalized < 1.0e-5
    assert res.energy_budget_enthalpy.residual_normalized < 1.0e-5
    # With no freezing, the scheme and enthalpy storage terms coincide.
    np.testing.assert_allclose(
        res.energy_budget_scheme.storage,
        res.energy_budget_enthalpy.storage,
        rtol=1.0e-9,
    )


def test_freeze_thaw_scheme_budget_closes() -> None:
    """The PDE the solver actually discretises closes at Picard level even
    through freeze-thaw, where the enthalpy balance does not."""
    res = _freeze_run()
    assert res.mass_budget.residual_normalized < 1.0e-2
    assert res.energy_budget_scheme.residual_normalized < 1.0e-2


def test_enthalpy_budget_residual_refines_with_dt() -> None:
    """The apparent-heat-capacity chord error must shrink with the time step.

    A missing term or a sign error would not: it would stay put (or grow).
    Compare an 8-day step against a 12-hour step over the same 2-year
    freeze-thaw cycle and require a substantial, monotone-in-spirit drop.
    """
    coarse = _freeze_run(dt_s=8.0 * 86400.0)
    fine = _freeze_run(dt_s=0.5 * 86400.0)
    r_coarse = coarse.energy_budget_enthalpy.residual_normalized
    r_fine = fine.energy_budget_enthalpy.residual_normalized
    assert r_coarse > 1.0e-2, f"coarse-step chord error unexpectedly small: {r_coarse:.3e}"
    assert r_fine < 0.4 * r_coarse, f"chord error did not refine: {r_coarse:.3e} -> {r_fine:.3e}"


def test_enthalpy_gap_is_the_chord_error() -> None:
    """Through freeze-thaw the enthalpy budget must close *worse* than the
    scheme budget -- that gap is precisely the apparent-heat-capacity chord
    error, and reporting it is the point of carrying two energy budgets."""
    res = _freeze_run()
    assert (
        res.energy_budget_enthalpy.residual_normalized
        > 5.0 * res.energy_budget_scheme.residual_normalized
    )


# ---------------------------------------------------------------------------
# The omitted phase-change mass source.
# ---------------------------------------------------------------------------


def test_omitted_phase_change_source_is_measured_when_flag_is_off() -> None:
    """Default configuration: the term is not applied, but it *is* measured,
    and through a freeze-thaw cycle it dominates the mass balance."""
    res = _freeze_run()
    mb = res.mass_budget
    omitted = mb.terms["phase_change_omitted"]
    assert np.any(np.abs(omitted) > 0.0)
    assert np.all(mb.terms["phase_change_applied"] == 0.0)
    assert mb.term_fraction("phase_change_omitted") > 0.5


def test_no_phase_change_means_no_omitted_source() -> None:
    """A column that never freezes has nothing to omit."""
    res = _conduction_run()
    mb = res.mass_budget
    np.testing.assert_allclose(mb.terms["phase_change_omitted"], 0.0, atol=1.0e-12)
    assert mb.term_fraction("phase_change_omitted") == 0.0


def test_flag_on_moves_the_term_from_omitted_to_applied() -> None:
    """Enabling the flag must apply exactly the source that was measured as
    omitted, and the mass budget must still close."""
    off = _freeze_run()
    on = _freeze_run(include_phase_change_storage=True)
    # Same physical term to within the difference the extra source makes to
    # the converged temperature field, i.e. same order and same sign pattern.
    off_total = float(np.sum(np.abs(off.mass_budget.terms["phase_change_omitted"])))
    on_total = float(np.sum(np.abs(on.mass_budget.terms["phase_change_applied"])))
    assert on_total == pytest.approx(off_total, rel=0.1)
    np.testing.assert_allclose(
        on.mass_budget.terms["phase_change_applied"],
        on.mass_budget.terms["phase_change_omitted"],
        rtol=0.0,
        atol=0.0,
    )
    assert on.mass_budget.residual_normalized < 1.0e-2


# ---------------------------------------------------------------------------
# Boundary-flux bookkeeping.
# ---------------------------------------------------------------------------


def test_hydrostatic_bottom_bc_passes_no_mass() -> None:
    """``neumann_hydrostatic`` is a zero-total-Darcy-flux condition."""
    res = _conduction_run()
    np.testing.assert_allclose(res.mass_flux_bot, 0.0, atol=1.0e-30)


def test_geothermal_flux_appears_in_the_energy_budget() -> None:
    """A prescribed basal heat flux must show up as a bottom-face influx of
    the right magnitude and sign (positive ``q_bot`` heats from below)."""
    q_bot = 0.06  # W m^-2
    res = _conduction_run(q_bot=q_bot, K_zz=1.0e-20)
    # Bottom face conductive flux is -q_bot (positive-downward convention);
    # with no flow there is no advective part.
    np.testing.assert_allclose(res.heat_flux_bot, -q_bot, rtol=1.0e-10)
    # Over the run the basal supply must be a positive contribution to the
    # column's energy: influx = (top - bottom) includes -(-q_bot) = +q_bot.
    dt = float(res.t[1] - res.t[0])
    basal_total = q_bot * dt * (res.t.size - 1)
    assert basal_total > 0.0
    assert np.sum(res.energy_budget_enthalpy.boundary_influx) > 0.0
