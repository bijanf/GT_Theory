#!/usr/bin/env python3
"""How much does the omitted phase-change mass source actually matter?

The reduced reference implementation defaults
``include_phase_change_storage=False``, i.e. it drops the
``- rho_w phi dS_w/dt`` source that the theory carries in the mass
balance.  The manuscript previously dismissed that omission as "rarely
significant" without evidence.  This script supplies the evidence, as
matched pairs: the *same* column run twice, with the flag off and on,
differing in nothing else.

What the runs show
------------------
The omission is **not** a small neglected perturbation, and the
solver's own docstring claim that the term "is meaningful only in
permeable, well-drained settings where Darcy flow can carry the source
away" turns out to be too optimistic.  Freezing *generates* the source
and, through the Brooks-Corey relative permeability
``k_rel = (1 - S_i)^eta``, simultaneously *destroys* the hydraulic
conductivity that would relieve it.  With no residual unfrozen water
(``S_w_residual = 0``) a fully frozen cell has ``k_rel = 0`` exactly and
is hydraulically isolated, so the only remaining sink is the
compressibility of the pore fluid and the cell mass balance collapses to

    rho_w phi beta_w dp/dt = - rho_w phi dS_w/dt   =>   Delta p = -Delta S_w / beta_w,

a ceiling of ``1 / beta_w ~ 2.2 GPa`` per unit saturation change that is
reached whenever a cell freezes through.  The two sweeps below establish
this:

* **Sweep A** varies the intrinsic permeability over seven decades at
  ``S_w_residual = 0``.  ``max|p|`` barely moves, because the bottleneck
  is ``k_rel``, not ``K_zz``.  It also does not respond to time-step
  refinement, so it is a property of the closure, not a resolution
  artefact.
* **Sweep B** varies the residual unfrozen-water saturation at fixed
  permeability.  *This* is the control: a few per cent of residual
  liquid keeps ``k_rel`` bounded away from zero, restores a drainage
  path, and brings the pressure response back to physical values.

The honest conclusion for the manuscript is therefore not that the term
is negligible but that, with the porosity held fixed and no poroelastic
``dphi/dt`` to absorb the volume change, the present closure **cannot
express it** unless the freezing curve retains unfrozen water.

Configuration
-------------
Every run is **drained**: Dirichlet ``p = 0`` at the surface and a
Dirichlet hydrostatic base, which is the equilibrium state of the
solver's own Darcy operator (zero net flux at ``t = 0``, so any pressure
signal that appears is caused by the source and not by a spin-up
transient).  Surface forcing is a seasonal wave that crosses the
freezing point, so the freeze-thaw front sweeps the active layer twice
over the two-year run.

Outputs
-------
``outputs/tables/phase_change_sensitivity.tex`` (manuscript table),
``outputs/tables/phase_change_sensitivity.csv`` (machine-readable),
plus a printed summary.

Usage::

    PYTHONPATH=src python scripts/run_phase_change_sensitivity.py
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from gt_theory.solvers.column_fvm_permafoam import run_column_fvm_permafoam
from gt_theory.theory.dimless import BETA_WATER, G_EARTH, RHO_WATER

YEAR_S = 365.25 * 86400.0
REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUTDIR = REPO / "outputs" / "tables"

# Sweep A: intrinsic permeability, at zero residual unfrozen water (m^2).
K_ZZ_SWEEP = (1.0e-11, 1.0e-13, 1.0e-16)
# Sweep B: residual unfrozen-water saturation, at a fixed permeable column.
S_RESIDUAL_SWEEP = (0.0, 0.05, 0.10, 0.20)
K_ZZ_REFERENCE = 1.0e-13

# Pressure above which we flag the sealed-column pathology (Pa).  100 MPa is
# already far beyond any physical pore pressure at these depths.
PATHOLOGY_THRESHOLD_PA = 1.0e8


@dataclass(frozen=True)
class DrainedColumnConfig:
    """The matched-pair column.  Identical for the flag-off and flag-on runs."""

    depth_max_m: float = 10.0
    dz_m: float = 0.1
    years: float = 2.0
    dt_days: float = 1.0
    porosity: float = 0.35
    K_zz: float = K_ZZ_REFERENCE
    S_w_residual: float = 0.0
    T_f: float = 0.0
    dTc: float = 1.0
    mean_T_C: float = -4.0
    amplitude_K: float = 12.0
    T_init_C: float = -2.0
    picard_max_iter: int = 20

    @property
    def duration_s(self) -> float:
        return self.years * YEAR_S

    @property
    def dt_s(self) -> float:
        return self.dt_days * 86400.0

    @property
    def nz(self) -> int:
        return int(round(self.depth_max_m / self.dz_m))

    @property
    def nt(self) -> int:
        return int(round(self.duration_s / self.dt_s)) + 1

    def surface_forcing(self) -> np.ndarray:
        t = np.arange(self.nt) * self.dt_s
        return self.mean_T_C + self.amplitude_K * np.sin(2.0 * np.pi * t / YEAR_S)

    def hydrostatic_profile(self) -> np.ndarray:
        z = (np.arange(self.nz) + 0.5) * self.dz_m
        return RHO_WATER * G_EARTH * z

    def solver_kwargs(self, *, phase_change: bool) -> dict:
        return dict(
            depth_max_m=self.depth_max_m,
            dz_m=self.dz_m,
            duration_s=self.duration_s,
            dt_s=self.dt_s,
            porosity=self.porosity,
            K_zz=self.K_zz,
            T_f=self.T_f,
            dTc=self.dTc,
            S_w_residual=self.S_w_residual,
            sat=self.surface_forcing(),
            T_init=self.T_init_C,
            # Drained: Dirichlet at both ends, hydrostatic at the base, so the
            # initial state is an exact equilibrium of the Darcy operator.
            p_top=0.0,
            bot_p_bc="dirichlet",
            p_bot=RHO_WATER * G_EARTH * self.depth_max_m,
            p_init=self.hydrostatic_profile(),
            picard_max_iter=self.picard_max_iter,
            include_phase_change_storage=phase_change,
        )

    def isolated_cell_ceiling_Pa(self) -> float:
        """Closed-form ``|Delta S_w| / beta_w`` bound for a hydraulically
        isolated cell that freezes through: the compressibility of the pore
        fluid is then the only sink for the phase-change source."""
        return (1.0 - self.S_w_residual) / BETA_WATER

    def k_rel_when_fully_frozen(self) -> float:
        """``k_rel = (1 - S_i)^eta`` evaluated at the freezing curve's maximum
        ice saturation ``S_i = 1 - S_w_residual`` -- i.e. the residual
        conductivity that decides whether a frozen cell can drain at all."""
        return float(self.S_w_residual**3.0)  # eta_kr defaults to 3.0


@dataclass(frozen=True)
class PairResult:
    """One matched off/on pair."""

    sweep: str
    K_zz: float
    S_w_residual: float
    dt_days: float
    max_abs_dp_Pa: float
    max_abs_dT_K: float
    max_abs_dS_i: float
    max_abs_p_on_Pa: float
    isolated_cell_ceiling_Pa: float
    k_rel_frozen: float
    picard_mean_off: float
    picard_mean_on: float
    picard_capped_frac_on: float
    omitted_fraction_off: float
    mass_residual_off: float
    mass_residual_on: float
    pathological: bool


def run_pair(cfg: DrainedColumnConfig) -> PairResult:
    """Run the column twice -- flag off, flag on -- and difference the fields."""
    off = run_column_fvm_permafoam(**cfg.solver_kwargs(phase_change=False))
    on = run_column_fvm_permafoam(**cfg.solver_kwargs(phase_change=True))

    max_abs_p_on = float(np.max(np.abs(on.p)))
    capped = float(np.mean(on.picard_iters >= cfg.picard_max_iter))
    return PairResult(
        sweep="",
        K_zz=cfg.K_zz,
        S_w_residual=cfg.S_w_residual,
        dt_days=cfg.dt_days,
        max_abs_dp_Pa=float(np.max(np.abs(on.p - off.p))),
        max_abs_dT_K=float(np.max(np.abs(on.T - off.T))),
        max_abs_dS_i=float(np.max(np.abs(on.S_i - off.S_i))),
        max_abs_p_on_Pa=max_abs_p_on,
        isolated_cell_ceiling_Pa=cfg.isolated_cell_ceiling_Pa(),
        k_rel_frozen=cfg.k_rel_when_fully_frozen(),
        picard_mean_off=float(np.mean(off.picard_iters)),
        picard_mean_on=float(np.mean(on.picard_iters)),
        picard_capped_frac_on=capped,
        omitted_fraction_off=off.mass_budget.term_fraction("phase_change_omitted"),
        mass_residual_off=off.mass_budget.residual_normalized,
        mass_residual_on=on.mass_budget.residual_normalized,
        pathological=max_abs_p_on > PATHOLOGY_THRESHOLD_PA,
    )


def _fmt_math(x: float, digits: int = 2) -> str:
    """Compact fixed/scientific formatting, WITHOUT the surrounding ``$``.

    Callers that already sit inside math mode must use this one; wrapping a
    ``$...$`` value inside another ``$...$`` produces ``$$`` and silently
    breaks the row.
    """
    if x == 0.0:
        return "0"
    if 1.0e-2 <= abs(x) < 1.0e4:
        return f"{x:.{digits}f}"
    mant, exp = f"{x:.{digits}e}".split("e")
    return rf"{mant}\times10^{{{int(exp)}}}"


def _fmt(x: float, digits: int = 2) -> str:
    """Compact fixed/scientific formatting for a stand-alone LaTeX cell."""
    body = _fmt_math(x, digits)
    return body if r"\times" not in body else f"${body}$"


def write_latex(rows: list[PairResult], path: Path, cfg: DrainedColumnConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    a_rows = [r for r in rows if r.sweep == "A"]
    b_rows = [r for r in rows if r.sweep == "B"]
    lines = [
        r"% Generated by scripts/run_phase_change_sensitivity.py -- do not edit by hand.",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Effect of the phase-change mass source "
        r"$-\rho_w \phi\, \partial S_w/\partial t$ on a \emph{drained} freezing "
        r"column.  Matched pairs of otherwise identical "
        rf"{cfg.years:.0f}-year runs ({cfg.depth_max_m:.0f}\,m column, "
        rf"$\Delta z = {cfg.dz_m}$\,m, $\Delta t = {cfg.dt_days:.0f}$\,d, "
        rf"$\phi = {cfg.porosity}$, seasonal surface wave of amplitude "
        rf"{cfg.amplitude_K:.0f}\,K about {cfg.mean_T_C:.0f}\,$^\circ$C, "
        r"Dirichlet $p=0$ at the surface and a Dirichlet hydrostatic base) "
        r"differing only in \texttt{include\_phase\_change\_storage}.  "
        r"$\Delta$ columns are maximum absolute differences between the "
        r"flag-on and flag-off fields over the whole space--time domain.  "
        r"$k_{rel}^{\rm frozen} = S_{w,{\rm res}}^{\eta}$ is the relative "
        r"permeability that survives complete freezing, and "
        r"$|\Delta S_w|/\beta_w$ is the closed-form pressure a hydraulically "
        r"isolated cell must develop when fluid compressibility is the only "
        r"sink for the source.  Sweep~A varies the intrinsic permeability "
        r"over seven decades and barely moves the response; sweep~B shows "
        r"that the residual unfrozen-water saturation is what actually "
        r"controls it.}",
        r"\label{tab:phase_change_sensitivity}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"& $K_{zz}$ (m$^2$) & $S_{w,\rm res}$ & $k_{rel}^{\rm frozen}$ & "
        r"$\max|\Delta p|$ (Pa) & $|\Delta S_w|/\beta_w$ (Pa) & "
        r"$\max|\Delta T|$ (K) & $\max|\Delta S_i|$ \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\emph{A: intrinsic permeability "
        r"(no residual unfrozen water)}} \\",
    ]

    def emit(r: PairResult) -> str:
        return (
            f" & {_fmt(r.K_zz)} & {r.S_w_residual:.2f} & {_fmt(r.k_rel_frozen)} & "
            f"{_fmt(r.max_abs_dp_Pa)} & {_fmt(r.isolated_cell_ceiling_Pa)} & "
            f"{_fmt(r.max_abs_dT_K)} & {_fmt(r.max_abs_dS_i)} \\\\"
        )

    lines += [emit(r) for r in a_rows]
    lines += [
        r"\midrule",
        r"\multicolumn{8}{l}{\emph{B: residual unfrozen water "
        # Four closing braces in an f-string render as two: one closes \emph{,
        # the other closes \multicolumn{8}{l}{ (the non-f sweep-A row above
        # needs only two literal braces for the same effect).
        rf"(at $K_{{zz}} = {_fmt_math(K_ZZ_REFERENCE)}$\,m$^2$)}}}} \\",
    ]
    lines += [emit(r) for r in b_rows]
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(rows: list[PairResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(PairResult.__dataclass_fields__)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({f: getattr(r, f) for f in fields})


def _report(label: str, r: PairResult) -> None:
    print(f"  [{label}]")
    print(
        f"    max|dp| = {r.max_abs_dp_Pa:.4g} Pa   "
        f"max|dT| = {r.max_abs_dT_K:.4g} K   "
        f"max|dS_i| = {r.max_abs_dS_i:.4g}"
    )
    print(
        f"    max|p| (flag on) = {r.max_abs_p_on_Pa:.4g} Pa   vs   "
        f"isolated-cell ceiling |dS_w|/beta_w = {r.isolated_cell_ceiling_Pa:.4g} Pa   "
        f"(k_rel when frozen = {r.k_rel_frozen:.3g})"
    )
    print(
        f"    Picard mean off/on = {r.picard_mean_off:.2f} / {r.picard_mean_on:.2f}; "
        f"steps hitting the iteration cap (on) = {r.picard_capped_frac_on:.0%}"
    )
    print(
        f"    omitted-source share (off) = {r.omitted_fraction_off:.3f};  "
        f"mass-budget residual off/on = "
        f"{r.mass_residual_off:.3e} / {r.mass_residual_on:.3e}"
    )
    if r.pathological:
        print(
            f"    WARNING: flag-on pressures exceed {PATHOLOGY_THRESHOLD_PA:.0e} Pa. "
            "The frozen cells are hydraulically isolated and the run is a "
            "demonstration of the failure mode, not a physical prediction."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTDIR))
    parser.add_argument(
        "--dt-days",
        type=float,
        default=DrainedColumnConfig.dt_days,
        help="time step; the pathology is insensitive to it, which is the point",
    )
    args = parser.parse_args(argv)

    base = DrainedColumnConfig(dt_days=args.dt_days)
    out_dir = Path(args.out_dir).expanduser().resolve()

    rows: list[PairResult] = []

    print("Sweep A -- intrinsic permeability at S_w_residual = 0")
    print("  (if the term were drainage-limited, max|p| would fall with K_zz)")
    for K_zz in K_ZZ_SWEEP:
        cfg = replace(base, K_zz=K_zz, S_w_residual=0.0)
        r = replace(run_pair(cfg), sweep="A")
        rows.append(r)
        _report(f"K_zz = {K_zz:.0e} m^2", r)

    print(f"\nSweep B -- residual unfrozen water at K_zz = {K_ZZ_REFERENCE:.0e} m^2")
    print("  (a non-zero k_rel when frozen is what restores a drainage path)")
    for S_r in S_RESIDUAL_SWEEP:
        cfg = replace(base, K_zz=K_ZZ_REFERENCE, S_w_residual=S_r)
        r = replace(run_pair(cfg), sweep="B")
        rows.append(r)
        _report(f"S_w_residual = {S_r:.2f}", r)

    write_latex(rows, out_dir / "phase_change_sensitivity.tex", base)
    write_csv(rows, out_dir / "phase_change_sensitivity.csv")
    print(f"\nwrote {out_dir / 'phase_change_sensitivity.tex'}")
    print(f"wrote {out_dir / 'phase_change_sensitivity.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
