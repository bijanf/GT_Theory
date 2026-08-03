#!/usr/bin/env python3
"""Discrete mass- and energy-budget residuals for the paper's solver runs.

Reviewer-facing evidence that the finite-volume solver conserves what it
claims to conserve.  Each row is a real run -- the canonical case studies,
the Bonacina freeze-thaw benchmark, an Umiujaq-geometry column, and the
drained phase-change pair -- audited with the budget diagnostics the
solver accumulates inside its own time loop
(:class:`~gt_theory.solvers.column_fvm_permafoam.BudgetDiagnostics`).

Three residuals are reported per run, and they answer three different
questions:

``R_mass``
    Does ``rho_w phi beta_w dp/dt + d(rho_w q)/dz`` balance the applied
    sources?  Bounded by the sequential-splitting and under-relaxation
    error, i.e. by the Picard tolerance -- not by the time step.

``R_E^scheme``
    Does the accepted temperature satisfy the *apparent-heat-capacity*
    PDE the solver actually discretises?  Same story: Picard-bounded.

``R_E^enthalpy``
    Does it satisfy the *conservative enthalpy* balance?  This one is
    different in kind.  The apparent heat capacity is a chord
    approximation to ``dH/dT``, so this residual is a genuine
    discretisation error of order the time step: percent-level at daily
    steps through freeze-thaw, and it refines away (the ``--refine``
    option demonstrates that).  The gap between it and ``R_E^scheme`` is
    exactly the chord error, and reporting it is the honest alternative
    to claiming the enthalpy formulation "avoids the difficulties of
    apparent-heat-capacity methods".

``omitted``
    The share of the mass balance that the neglected phase-change source
    ``-rho_w phi dS_w/dt`` would account for if it were applied
    (see :mod:`scripts.run_phase_change_sensitivity`).  1.0 means it
    would dominate the balance rather than perturb it.

Outputs
-------
``outputs/tables/budget_residuals.tex`` and ``.csv``.

Usage::

    PYTHONPATH=src python scripts/run_budget_table.py
    PYTHONPATH=src python scripts/run_budget_table.py --refine
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from gt_theory.cases import CASES
from gt_theory.solvers.column_fvm_permafoam import (
    ColumnFVMResult,
    run_column_fvm_permafoam,
)
from gt_theory.theory.dimless import G_EARTH, RHO_WATER

YEAR_S = 365.25 * 86400.0
REPO = Path(__file__).resolve().parents[1]

# Running ``python scripts/run_budget_table.py`` puts ``scripts/`` on sys.path,
# not the repo root, so the sibling-script import below needs the root added.
# The drained-column configuration is deliberately shared rather than copied:
# the budget row and the sensitivity study must describe the same runs.
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.run_phase_change_sensitivity import DrainedColumnConfig  # noqa: E402

DEFAULT_OUTDIR = REPO / "outputs" / "tables"


# ---------------------------------------------------------------------------
# The runs
# ---------------------------------------------------------------------------


def _bonacina_freeze() -> ColumnFVMResult:
    """The Bonacina (1973) enthalpy-closure benchmark configuration, i.e. the
    one drawn in panel (f) of the benchmark figure: four years of seasonal
    freezing and thawing in a low-permeability silt.
    """
    nt = 121
    duration = 4.0 * YEAR_S
    dt = duration / (nt - 1)
    t = np.arange(nt) * dt
    return run_column_fvm_permafoam(
        depth_max_m=10.0,
        dz_m=0.25,
        duration_s=duration,
        dt_s=dt,
        porosity=0.30,
        lambda_r=2.5,
        lambda_w=0.58,
        lambda_i=2.22,
        rho_r=2700.0,
        c_r=800.0,
        rho_w=1000.0,
        c_w=4186.0,
        c_i=2108.0,
        L_f=3.34e5,
        K_zz=1.0e-15,
        gamma_n_alpha_scale=0.0,
        T_f=0.0,
        dTc=1.0,
        sat=6.0 * np.sin(2.0 * np.pi * t / YEAR_S),
        T_init=0.0,
        picard_max_iter=20,
        picard_tol_K=1e-3,
        picard_omega=0.7,
    )


def _umiujaq_geometry() -> ColumnFVMResult:
    """A column at the Umiujaq field benchmark's geometry and time step
    (14 m, dz = 0.10 m, daily, dTc = 1 K -- see
    ``scripts/run_umiujaq_benchmark_fvm.py``), driven by a representative
    subarctic seasonal wave rather than the observed forcing, so that this
    row needs no site data to reproduce.  The real-data run is audited by
    its own script; this row establishes the budget behaviour of that
    discretisation.
    """
    depth, dz, dt = 14.0, 0.10, 86400.0
    duration = 4.0 * YEAR_S
    nt = int(round(duration / dt)) + 1
    t = np.arange(nt) * dt
    nz = int(round(depth / dz))
    return run_column_fvm_permafoam(
        depth_max_m=depth,
        dz_m=dz,
        duration_s=duration,
        dt_s=dt,
        porosity=0.35,
        K_zz=1.0e-14,
        T_f=0.0,
        dTc=1.0,
        sat=-4.0 + 14.0 * np.sin(2.0 * np.pi * t / YEAR_S),
        T_init=-3.0,
        bot_p_bc="neumann_hydrostatic",
        p_init=RHO_WATER * G_EARTH * (np.arange(nz) + 0.5) * dz,
    )


def _drained_pair(phase_change: bool) -> ColumnFVMResult:
    """The drained freezing column of ``run_phase_change_sensitivity`` at a
    physically realistic residual unfrozen-water content, where the
    phase-change source is expressible rather than pathological.
    """
    cfg = replace(DrainedColumnConfig(), S_w_residual=0.20)
    return run_column_fvm_permafoam(**cfg.solver_kwargs(phase_change=phase_change))


def _case(name: str):
    def runner() -> ColumnFVMResult:
        _, res = CASES[name]()
        return res

    return runner


# label, short regime note, builder
RUNS: list[tuple[str, str, object]] = [
    ("Bonacina freeze--thaw", "seasonal phase change", _bonacina_freeze),
    ("Permafrost cycle (latent-heat dominated)", "latent-heat dominated", _case("permafrost")),
    ("Geothermal reservoir (advection dominated)", "advection dominated", _case("geothermal")),
    ("Arid basin (weakly advective)", "weakly advective", _case("arid_basin")),
    ("Thermo-poro, undrained (expansion coupled)", "thermal-expansion coupled", _case("thermo_poro")),
    ("Umiujaq geometry (seasonal phase change)", "seasonal phase change", _umiujaq_geometry),
    ("Drained freezing column, source off", "phase change, flag off", lambda: _drained_pair(False)),
    ("Drained freezing column, source on", "phase change, flag on", lambda: _drained_pair(True)),
]


# ---------------------------------------------------------------------------
# Extraction and rendering
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BudgetRow:
    label: str
    regime: str
    n_steps: int
    dt_days: float
    r_mass: float
    r_energy_scheme: float
    r_energy_enthalpy: float
    omitted_fraction: float
    picard_mean: float


def summarise(label: str, regime: str, res: ColumnFVMResult) -> BudgetRow:
    dt_s = float(res.t[1] - res.t[0])
    return BudgetRow(
        label=label,
        regime=regime,
        n_steps=int(res.t.size - 1),
        dt_days=dt_s / 86400.0,
        r_mass=res.mass_budget.residual_normalized,
        r_energy_scheme=res.energy_budget_scheme.residual_normalized,
        r_energy_enthalpy=res.energy_budget_enthalpy.residual_normalized,
        omitted_fraction=res.mass_budget.term_fraction("phase_change_omitted"),
        picard_mean=float(np.mean(res.picard_iters)),
    )


def _sci(x: float, digits: int = 1) -> str:
    """LaTeX scientific notation, with an explicit zero."""
    if x == 0.0:
        return "0"
    mant, exp = f"{x:.{digits}e}".split("e")
    return rf"${mant}\times10^{{{int(exp)}}}$"


def write_latex(rows: list[BudgetRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"% Generated by scripts/run_budget_table.py -- do not edit by hand.",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Discrete conservation-budget residuals of the "
        r"finite-volume solver.  Each residual is "
        r"$|\sum_n R_n|$ normalised by the largest cumulative term of its "
        r"own balance, accumulated inside the solver's time loop with the "
        r"Picard-lagged face coefficients the linear systems were assembled "
        r"from.  $\hat{R}_{\rm mass}$ audits "
        r"$\rho_w \phi \beta_w \partial_t p + \partial_z(\rho_w q)$ against "
        r"the applied sources; $\hat{R}_E^{\rm scheme}$ audits the "
        r"apparent-heat-capacity equation "
        r"$C_{\rm app}\partial_t T = \partial_z(\lambda_{\rm eff}\partial_z T) "
        r"- \rho_w c_w \partial_z(qT) + \dot{Q}$ that the solver actually "
        r"discretises; $\hat{R}_E^{\rm enthalpy}$ audits the conservative "
        r"enthalpy balance $\partial_t H = \dots$ over the same boundary "
        r"fluxes.  The first two are bounded by the Picard tolerance and do "
        r"not vanish to machine precision, by construction; the third is a "
        r"genuine discretisation error -- the chord error of the "
        r"apparent-heat-capacity method -- and shrinks with the time step.  "
        r"The last column is the share of the mass balance that the omitted "
        r"phase-change source $-\rho_w\phi\,\partial_t S_w$ would account "
        r"for; a value near unity means the reduced implementation is not "
        r"neglecting a perturbation but declining to represent a dominant "
        r"term (Table~\ref{tab:phase_change_sensitivity}).}",
        r"\label{tab:budget_residuals}",
        # The regime note lives in the run label, not its own column: with a
        # separate column the eight-column table overruns the text width.
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Run & $n_{\Delta t}$ & $\Delta t$ (d) & "
        r"$\hat{R}_{\rm mass}$ & $\hat{R}_E^{\rm scheme}$ & "
        r"$\hat{R}_E^{\rm enthalpy}$ & omitted \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r.label} & {r.n_steps} & {r.dt_days:.3g} & "
            f"{_sci(r.r_mass)} & {_sci(r.r_energy_scheme)} & "
            f"{_sci(r.r_energy_enthalpy)} & {r.omitted_fraction:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(rows: list[BudgetRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(BudgetRow.__dataclass_fields__)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({f: getattr(r, f) for f in fields})


def refinement_study() -> list[tuple[float, float, float, float]]:
    """Chord-error refinement demo: the same freeze-thaw column at a sequence
    of time steps.  Returns ``(dt_days, R_mass, R_scheme, R_enthalpy)``.
    """
    out = []
    for dt_days in (8.0, 4.0, 2.0, 1.0, 0.5, 0.25):
        dt = dt_days * 86400.0
        duration = 2.0 * YEAR_S
        nt = int(round(duration / dt)) + 1
        t = np.arange(nt) * dt
        res = run_column_fvm_permafoam(
            depth_max_m=10.0,
            dz_m=0.1,
            duration_s=duration,
            dt_s=dt,
            porosity=0.35,
            K_zz=1.0e-15,
            T_f=0.0,
            dTc=1.0,
            sat=-4.0 + 12.0 * np.sin(2.0 * np.pi * t / YEAR_S),
            T_init=-2.0,
            bot_p_bc="neumann_hydrostatic",
            p_init=RHO_WATER * G_EARTH * (np.arange(100) + 0.5) * 0.1,
        )
        out.append(
            (
                dt_days,
                res.mass_budget.residual_normalized,
                res.energy_budget_scheme.residual_normalized,
                res.energy_budget_enthalpy.residual_normalized,
            )
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTDIR))
    parser.add_argument(
        "--refine",
        action="store_true",
        help="also run the time-step refinement demo for the chord error",
    )
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir).expanduser().resolve()

    rows: list[BudgetRow] = []
    header = (
        f"{'run':30s} {'steps':>6} {'dt(d)':>7} "
        f"{'R_mass':>10} {'R_E_sch':>10} {'R_E_enth':>10} {'omitted':>8} {'picard':>7}"
    )
    print(header)
    print("-" * len(header))
    for label, regime, builder in RUNS:
        res = builder()
        row = summarise(label, regime, res)
        rows.append(row)
        print(
            f"{row.label:30s} {row.n_steps:6d} {row.dt_days:7.3g} "
            f"{row.r_mass:10.2e} {row.r_energy_scheme:10.2e} "
            f"{row.r_energy_enthalpy:10.2e} {row.omitted_fraction:8.2f} "
            f"{row.picard_mean:7.1f}"
        )

    write_latex(rows, out_dir / "budget_residuals.tex")
    write_csv(rows, out_dir / "budget_residuals.csv")
    print(f"\nwrote {out_dir / 'budget_residuals.tex'}")
    print(f"wrote {out_dir / 'budget_residuals.csv'}")

    if args.refine:
        print("\nTime-step refinement (2-yr freeze-thaw column):")
        print(f"{'dt (d)':>8} {'R_mass':>12} {'R_E_scheme':>12} {'R_E_enthalpy':>13}")
        for dt_days, r_m, r_s, r_e in refinement_study():
            print(f"{dt_days:8.2f} {r_m:12.3e} {r_s:12.3e} {r_e:13.3e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
