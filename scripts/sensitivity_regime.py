#!/usr/bin/env python3
"""Scale-sensitivity sweep for the two regime diagrams (MC5 / SC8 / SC11).

The four case-study markers of Fig.~8 were *designed* to fall inside the
four regime quadrants, so they cannot independently validate the regime
*boundaries* (Pe_T~1, L~1, Gamma*N_alpha~1).  What they honestly show is
that a single finite-volume solver *spans* the plane.

This module makes that statement quantitative and solver-free.  Because
all four boundary numbers are closed-form power laws in the
characteristic scales (see :func:`gt_theory.theory.regime_coords`), no
re-simulation is needed: we take each archetype's nominal solver point as
the centre, define a defensible min/max range for every scale, draw
``N`` log-uniform Monte-Carlo samples, and recompute the four numbers
with the *same* helper the figure uses.

Two sweep modes are produced:

* **independent** -- every scale drawn independently.  A conservative
  *upper bound* on placement ambiguity; rendered as the shaded envelope.
* **coherent** -- a handful of named, internally consistent
  characterisation conventions ('seasonal' / 'decadal' / 'secular', which
  fold the forcing timescale ``tau`` in through the penetration depth
  ``sqrt(kappa*tau)`` and the signal-band ``Delta_T``, plus a
  'physically-consistent Delta_p' that uses the driving head / undrained
  overpressure).  Rendered as discrete labelled markers -- the trajectory
  a single site traces as the analyst re-chooses scales (the SC8
  question).

A one-at-a-time *contribution-to-spread* is also computed analytically:
each number is a monomial, so its log-sensitivity to a scale is just the
exponent (+/-1); ranking scales by ``|exponent| x decades-of-range``
answers 'which choice moves the classification most' (the SC8 answer).

Run directly to write ``outputs/cases/regime_sensitivity_summary.csv`` and
print the key numbers; import :func:`run_sweep` from the figure module.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from gt_theory.theory.dimless import (
    ALPHA_WATER,
    BETA_WATER,
    G_EARTH,
    RHO_WATER,
)
from gt_theory.theory.regime import (
    assign_np_gna_quadrant,
    assign_pet_l_quadrant,
)
from gt_theory.theory.regime_coords import compute_regime_coords

# ---------------------------------------------------------------------------
# Fixed seed and sample size (reproducibility).
# ---------------------------------------------------------------------------
DEFAULT_SEED = 20260706
DEFAULT_N = 4096

# Cases with no through-flow have Pe_T -> 0, which a log axis cannot
# render; reuse fig08's clip so the marker/envelope sits in the far
# conduction corner rather than vanishing.
PE_FLOOR = 1.4e-5

KAPPA_NOMINAL = 1.0e-6  # m^2 s^-1

CASE_ORDER = ["permafrost", "geothermal", "arid_basin", "thermo_poro"]


def _undrained_overpressure(delta_T_K: float) -> float:
    """Undrained pore-fluid thermal overpressure (alpha_w/beta_w)*Delta_T.

    With this Delta_p the coupling ratio Gamma*N_alpha/N_p collapses to
    exactly 1, identically and independently of Delta_T -- the thermal
    expansion *defines* the pressure scale, so the ratio is a tautology
    rather than a measurement.  That is why the thermo-poro case sits on
    the boundary in the physically-consistent-scale markers of fig12b.
    """
    return (ALPHA_WATER / BETA_WATER) * delta_T_K


# ---------------------------------------------------------------------------
# Per-archetype scale specifications.
#
# ``nominal``  : the solver-derived centre (reproduces dimless_summary.csv).
# ``ranges``   : (min, max) defensible log-uniform bounds per scale, each
#                justified in the ``why`` string (the SC8 range table).
# ``coherent`` : named, internally consistent characterisation conventions.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScaleSpec:
    nominal: dict[str, float]
    ranges: dict[str, tuple[float, float]]
    coherent: dict[str, dict[str, float]]
    why: dict[str, str] = field(default_factory=dict)


def _spec_permafrost() -> ScaleSpec:
    nominal = dict(
        L_m=20.0,
        q_c_m_s=0.0,
        kappa_m2_s=1e-6,
        porosity=0.30,
        delta_T_K=6.088,
        delta_p_Pa=1e6,
        rho_c_eff=2.5e6,
    )
    ranges = dict(
        L_m=(1.0, 50.0),  # active layer (~1 m) to deep column (50 m)
        q_c_m_s=(1e-11, 1e-8),  # frozen (near-zero) to talik through-flow
        kappa_m2_s=(5e-7, 2e-6),  # peaty to quartz-rich sediment
        porosity=(0.20, 0.50),  # silty to organic-rich permafrost soil
        delta_T_K=(1.0, 30.0),  # secular trend to full seasonal amplitude
        delta_p_Pa=(1e5, 3e6),  # ~1 bar to undrained thermal overpressure
        rho_c_eff=(2.0e6, 3.0e6),
    )
    coherent = {
        "seasonal": dict(
            L_m=5.62,
            q_c_m_s=1e-10,
            kappa_m2_s=1e-6,
            porosity=0.30,
            delta_T_K=15.0,
            delta_p_Pa=1e6,
            rho_c_eff=2.5e6,
        ),
        "decadal": dict(
            L_m=17.8,
            q_c_m_s=1e-10,
            kappa_m2_s=1e-6,
            porosity=0.30,
            delta_T_K=6.0,
            delta_p_Pa=1e6,
            rho_c_eff=2.5e6,
        ),
        "secular": dict(
            L_m=56.2,
            q_c_m_s=1e-10,
            kappa_m2_s=1e-6,
            porosity=0.30,
            delta_T_K=2.5,
            delta_p_Pa=1e6,
            rho_c_eff=2.5e6,
        ),
        "phys_dp": dict(
            L_m=20.0,
            q_c_m_s=1e-10,
            kappa_m2_s=1e-6,
            porosity=0.30,
            delta_T_K=6.0,
            delta_p_Pa=_undrained_overpressure(6.0),
            rho_c_eff=2.5e6,
        ),
    }
    why = dict(
        L_m="Active-layer thickness (~1 m) to a deep permafrost column (50 m).",
        q_c_m_s="Frozen ground is near-impermeable (1e-11); a summer talik reaches 1e-8 m/s.",
        delta_T_K="From a multi-decadal secular trend (~1 K) to the full seasonal amplitude (~30 K).",
        delta_p_Pa="From ~1 bar to the undrained thermal overpressure (alpha_w/beta_w)*Delta_T.",
        porosity="Silty (0.20) to organic-rich (0.50) Pleistocene sediment.",
    )
    return ScaleSpec(nominal, ranges, coherent, why)


def _spec_geothermal() -> ScaleSpec:
    nominal = dict(
        L_m=2000.0,
        q_c_m_s=8.929e-8,
        kappa_m2_s=1e-6,
        porosity=0.02,
        delta_T_K=178.94,
        delta_p_Pa=1e6,
        rho_c_eff=2.5e6,
    )
    driving_head = 2.0e8  # v*mu/K*L = 1e-7*1e-3/1e-15*2000
    ranges = dict(
        L_m=(200.0, 3000.0),  # reservoir interval to full 3 km column
        q_c_m_s=(1e-8, 1e-6),  # EGS circulation range
        kappa_m2_s=(5e-7, 2e-6),
        porosity=(0.01, 0.05),  # tight granite to fractured reservoir
        delta_T_K=(5.0, 200.0),  # climatic forcing (5 K) to whole-column geotherm (200 K)
        delta_p_Pa=(1e6, 2.0e8),  # ~1 bar figure default to the true driving head
        rho_c_eff=(2.0e6, 3.0e6),
    )
    coherent = {
        "seasonal": dict(
            L_m=5.62,
            q_c_m_s=1e-7,
            kappa_m2_s=1e-6,
            porosity=0.02,
            delta_T_K=5.0,
            delta_p_Pa=1e6,
            rho_c_eff=2.5e6,
        ),
        "decadal": dict(
            L_m=17.8,
            q_c_m_s=1e-7,
            kappa_m2_s=1e-6,
            porosity=0.02,
            delta_T_K=20.0,
            delta_p_Pa=1e6,
            rho_c_eff=2.5e6,
        ),
        "secular": dict(
            L_m=2000.0,
            q_c_m_s=1e-7,
            kappa_m2_s=1e-6,
            porosity=0.02,
            delta_T_K=179.0,
            delta_p_Pa=1e6,
            rho_c_eff=2.5e6,
        ),
        "phys_dp": dict(
            L_m=2000.0,
            q_c_m_s=1e-7,
            kappa_m2_s=1e-6,
            porosity=0.02,
            delta_T_K=179.0,
            delta_p_Pa=driving_head,
            rho_c_eff=2.5e6,
        ),
    }
    why = dict(
        L_m="Producing reservoir interval (200 m) to the full 2-3 km column.",
        q_c_m_s="Enhanced-geothermal-system circulation flux, 1e-8 to 1e-6 m/s.",
        delta_T_K="Climatic surface forcing (5 K) versus the 200 K whole-column geotherm.",
        delta_p_Pa="~1 bar figure default versus the true driving head v*mu/K*L = 2e8 Pa.",
        porosity="Tight basement (0.01) to a fractured reservoir (0.05).",
    )
    return ScaleSpec(nominal, ranges, coherent, why)


def _spec_arid() -> ScaleSpec:
    nominal = dict(
        L_m=500.0,
        q_c_m_s=9.711e-11,
        kappa_m2_s=1e-6,
        porosity=0.02,
        delta_T_K=8.52,
        delta_p_Pa=1e6,
        rho_c_eff=2.5e6,
    )
    hydrostatic = RHO_WATER * G_EARTH * 500.0  # ~4.9e6 Pa over the nominal column
    ranges = dict(
        L_m=(50.0, 3000.0),  # shallow profile to a 1-3 km basin
        q_c_m_s=(1e-11, 1e-9),  # dry crust to episodic wet recharge
        kappa_m2_s=(5e-7, 2e-6),
        porosity=(0.01, 0.05),
        delta_T_K=(2.0, 60.0),  # secular trend to full seasonal + geotherm range
        delta_p_Pa=(1e5, 3e7),  # ~1 bar to hydrostatic over 3 km
        rho_c_eff=(2.0e6, 3.0e6),
    )
    coherent = {
        "seasonal": dict(
            L_m=5.62,
            q_c_m_s=9.711e-11,
            kappa_m2_s=1e-6,
            porosity=0.02,
            delta_T_K=3.0,
            delta_p_Pa=1e6,
            rho_c_eff=2.5e6,
        ),
        "decadal": dict(
            L_m=17.8,
            q_c_m_s=9.711e-11,
            kappa_m2_s=1e-6,
            porosity=0.02,
            delta_T_K=8.5,
            delta_p_Pa=1e6,
            rho_c_eff=2.5e6,
        ),
        "secular": dict(
            L_m=56.2,
            q_c_m_s=9.711e-11,
            kappa_m2_s=1e-6,
            porosity=0.02,
            delta_T_K=2.0,
            delta_p_Pa=1e6,
            rho_c_eff=2.5e6,
        ),
        "phys_dp": dict(
            L_m=500.0,
            q_c_m_s=9.711e-11,
            kappa_m2_s=1e-6,
            porosity=0.02,
            delta_T_K=8.5,
            delta_p_Pa=hydrostatic,
            rho_c_eff=2.5e6,
        ),
    }
    why = dict(
        L_m="Shallow conductive profile (50 m) to a 1-3 km sedimentary basin.",
        q_c_m_s="Dry crust (1e-11) to episodic wet recharge pulses (1e-9 m/s).",
        delta_T_K="Secular warming (~2 K) to the full seasonal + geotherm range (~60 K).",
        delta_p_Pa="~1 bar to hydrostatic over a 3 km column (3e7 Pa).",
        porosity="Crystalline crust to weakly porous sediment (0.01-0.05).",
    )
    return ScaleSpec(nominal, ranges, coherent, why)


def _spec_thermo_poro() -> ScaleSpec:
    nominal = dict(
        L_m=50.0,
        q_c_m_s=3.023e-12,
        kappa_m2_s=1e-6,
        porosity=0.15,
        delta_T_K=46.97,
        delta_p_Pa=1e6,
        rho_c_eff=2.5e6,
    )
    ranges = dict(
        L_m=(5.0, 100.0),  # near-heater to full test column
        q_c_m_s=(1e-13, 1e-10),  # essentially undrained
        kappa_m2_s=(5e-7, 2e-6),
        porosity=(0.10, 0.25),
        delta_T_K=(10.0, 90.0),  # partial to full heater ramp
        delta_p_Pa=(1e5, 2.2e7),  # ~1 bar to undrained overpressure at 47 K
        rho_c_eff=(2.0e6, 3.0e6),
    )
    coherent = {
        "seasonal": dict(
            L_m=5.62,
            q_c_m_s=3e-12,
            kappa_m2_s=1e-6,
            porosity=0.15,
            delta_T_K=90.0,
            delta_p_Pa=1e6,
            rho_c_eff=2.5e6,
        ),
        "decadal": dict(
            L_m=17.8,
            q_c_m_s=3e-12,
            kappa_m2_s=1e-6,
            porosity=0.15,
            delta_T_K=47.0,
            delta_p_Pa=1e6,
            rho_c_eff=2.5e6,
        ),
        "secular": dict(
            L_m=50.0,
            q_c_m_s=3e-12,
            kappa_m2_s=1e-6,
            porosity=0.15,
            delta_T_K=20.0,
            delta_p_Pa=1e6,
            rho_c_eff=2.5e6,
        ),
        "phys_dp": dict(
            L_m=50.0,
            q_c_m_s=3e-12,
            kappa_m2_s=1e-6,
            porosity=0.15,
            delta_T_K=47.0,
            delta_p_Pa=_undrained_overpressure(47.0),
            rho_c_eff=2.5e6,
        ),
    }
    why = dict(
        L_m="Near-heater (5 m) to the full indurated-clay test column (100 m).",
        q_c_m_s="Essentially undrained (1e-13) to weakly drained (1e-10 m/s).",
        delta_T_K="Partial (10 K) to full heater ramp (90 K).",
        delta_p_Pa="~1 bar to the undrained overpressure (alpha_w/beta_w)*47 K = 2.2e7 Pa.",
        porosity="Indurated clay porosity, 0.10-0.25.",
    )
    return ScaleSpec(nominal, ranges, coherent, why)


SCALE_SPECS: dict[str, ScaleSpec] = {
    "permafrost": _spec_permafrost(),
    "geothermal": _spec_geothermal(),
    "arid_basin": _spec_arid(),
    "thermo_poro": _spec_thermo_poro(),
}

# Approximate forcing timescales (yr) that name the coherent conventions;
# tau does not enter the four hero numbers directly -- it selects Delta_T
# and the penetration length L = sqrt(kappa*tau), and sets Fo = kappa*tau/L^2
# (reported in the caption).
COHERENT_TAU_YR = {"seasonal": 1.0, "decadal": 10.0, "secular": 100.0}

# The monomial exponents of each boundary number in each scale
# (figure convention).  Used for the analytic contribution-to-spread.
EXPONENTS: dict[str, dict[str, int]] = {
    "Pe_T": {"q_c_m_s": 1, "L_m": 1, "kappa_m2_s": -1},
    "L_calL": {"porosity": 1, "delta_T_K": -1, "rho_c_eff": -1},
    "Gamma_N_alpha": {"delta_T_K": 1, "delta_p_Pa": -1},
    "N_p": {"porosity": 1, "delta_p_Pa": 1},
}

SCALE_LABELS = {
    "L_m": r"$L$",
    "q_c_m_s": r"$q_c$",
    "kappa_m2_s": r"$\kappa$",
    "porosity": r"$\phi$",
    "delta_T_K": r"$\Delta T$",
    "delta_p_Pa": r"$\Delta p$",
    "rho_c_eff": r"$(\rho c)_\mathrm{eff}$",
}

# Axis/tick labels for the four boundary numbers.  These must match the
# labels fig12 panel b puts on its axes, or the same quantity would appear
# under two names in one figure: the coupling coordinate is the coefficient
# ratio Gamma*N_alpha/N_p (see gt_theory.theory.regime_coords), and the
# storage coordinate is phi*beta_w*dp, NOT the manuscript's N_p.
NUMBER_LABELS = {
    "Pe_T": r"$\mathrm{Pe}_T$",
    "L_calL": r"$\mathcal{L}$",
    "Gamma_N_alpha": r"$\Gamma N_\alpha / N_p$",
    "N_p": r"$\phi\beta_w\Delta p$",
}


# ---------------------------------------------------------------------------
# Result containers.
# ---------------------------------------------------------------------------
@dataclass
class CaseSweep:
    name: str
    nominal: dict[str, float]  # nominal regime coords
    cloud: dict[str, np.ndarray]  # MC clouds per number
    percentiles: dict[str, tuple[float, float, float]]  # (p5, p50, p95)
    decades: dict[str, float]  # log10(p95/p5) per number
    robustness: dict[str, float]  # fraction on nominal side of boundary
    quad_frac: dict[str, dict[str, float]]  # per-plane quadrant fractions
    coherent: dict[str, dict[str, float]]  # named convention -> coords
    contrib: dict[str, dict[str, float]]  # per number -> per scale spread contribution


def _coords_from_scales(s: dict[str, float]):
    c = compute_regime_coords(
        L_m=s["L_m"],
        q_c_m_s=s["q_c_m_s"],
        kappa_m2_s=s["kappa_m2_s"],
        porosity=s["porosity"],
        delta_T_K=s["delta_T_K"],
        delta_p_Pa=s["delta_p_Pa"],
        rho_c_eff=s["rho_c_eff"],
    )
    return dict(
        Pe_T=float(c.Pe_T),
        L_calL=float(c.L_calL),
        Gamma_N_alpha=float(c.Gamma_N_alpha),
        N_p=float(c.N_p),
    )


def _sweep_one(name: str, spec: ScaleSpec, n: int, rng: np.random.Generator) -> CaseSweep:
    # --- independent log-uniform Monte-Carlo -------------------------------
    draws: dict[str, np.ndarray] = {}
    for key, (lo, hi) in spec.ranges.items():
        draws[key] = 10.0 ** rng.uniform(np.log10(lo), np.log10(hi), size=n)
    coords = compute_regime_coords(
        L_m=draws["L_m"],
        q_c_m_s=draws["q_c_m_s"],
        kappa_m2_s=draws["kappa_m2_s"],
        porosity=draws["porosity"],
        delta_T_K=draws["delta_T_K"],
        delta_p_Pa=draws["delta_p_Pa"],
        rho_c_eff=draws["rho_c_eff"],
    )
    cloud = dict(
        Pe_T=np.maximum(np.asarray(coords.Pe_T, float), PE_FLOOR),
        L_calL=np.asarray(coords.L_calL, float),
        Gamma_N_alpha=np.asarray(coords.Gamma_N_alpha, float),
        N_p=np.asarray(coords.N_p, float),
    )

    # --- nominal (solver-derived centre) -----------------------------------
    nominal = _coords_from_scales(spec.nominal)
    nominal["Pe_T"] = max(nominal["Pe_T"], PE_FLOOR)  # log-axis floor for display

    # --- percentiles + decades of spread -----------------------------------
    percentiles, decades = {}, {}
    for k, v in cloud.items():
        p5, p50, p95 = np.percentile(v, [5, 50, 95])
        percentiles[k] = (float(p5), float(p50), float(p95))
        decades[k] = float(np.log10(p95 / max(p5, 1e-300)))

    # --- robustness: fraction of draws on the nominal side of boundary 1 ----
    robustness = {}
    for k in ("Pe_T", "L_calL", "Gamma_N_alpha", "N_p"):
        nominal_above = nominal[k] >= 1.0
        frac_above = float(np.mean(cloud[k] >= 1.0))
        robustness[k] = frac_above if nominal_above else (1.0 - frac_above)

    # --- quadrant occupancy fractions (both planes) ------------------------
    pet_q = np.array(
        [
            int(assign_pet_l_quadrant(float(pe), float(ll)))
            for pe, ll in zip(cloud["Pe_T"], cloud["L_calL"], strict=True)
        ]
    )
    np_q = np.array(
        [
            int(assign_np_gna_quadrant(float(npv), float(g)))
            for npv, g in zip(cloud["N_p"], cloud["Gamma_N_alpha"], strict=True)
        ]
    )
    nom_pet = int(assign_pet_l_quadrant(nominal["Pe_T"], nominal["L_calL"]))
    nom_np = int(assign_np_gna_quadrant(nominal["N_p"], nominal["Gamma_N_alpha"]))
    quad_frac = {
        "pet_l_nominal_quad": {"quad": float(nom_pet), "frac": float(np.mean(pet_q == nom_pet))},
        "np_gna_nominal_quad": {"quad": float(nom_np), "frac": float(np.mean(np_q == nom_np))},
    }

    # --- coherent named conventions ----------------------------------------
    coherent = {}
    for cname, sc in spec.coherent.items():
        cc = _coords_from_scales(sc)
        cc["Pe_T"] = max(cc["Pe_T"], PE_FLOOR)
        coherent[cname] = cc

    # --- analytic contribution-to-spread (|exponent| x decades of range) ----
    contrib: dict[str, dict[str, float]] = {}
    for num, exps in EXPONENTS.items():
        contrib[num] = {}
        for scale, e in exps.items():
            lo, hi = spec.ranges[scale]
            contrib[num][scale] = abs(e) * float(np.log10(hi / lo))

    return CaseSweep(
        name=name,
        nominal=nominal,
        cloud=cloud,
        percentiles=percentiles,
        decades=decades,
        robustness=robustness,
        quad_frac=quad_frac,
        coherent=coherent,
        contrib=contrib,
    )


def run_sweep(n: int = DEFAULT_N, seed: int = DEFAULT_SEED) -> dict[str, CaseSweep]:
    """Run the independent + coherent sweep for all four archetypes."""
    rng = np.random.default_rng(seed)
    return {name: _sweep_one(name, SCALE_SPECS[name], n, rng) for name in CASE_ORDER}


def contribution_to_spread_table(
    sweeps: dict[str, CaseSweep],
) -> dict[str, dict[str, float]]:
    """Mean (across archetypes) contribution-to-spread per (number, scale).

    This is the quantitative SC8 answer: which scale choice moves each
    classification the most.
    """
    out: dict[str, dict[str, float]] = {}
    for num, exps in EXPONENTS.items():
        out[num] = {}
        for scale in exps:
            vals = [sweeps[c].contrib[num][scale] for c in CASE_ORDER]
            out[num][scale] = float(np.mean(vals))
    return out


def _summary_frame(sweeps: dict[str, CaseSweep]) -> pd.DataFrame:
    rows = []
    for name in CASE_ORDER:
        sw = sweeps[name]
        row = {"case": name}
        for k in ("Pe_T", "L_calL", "Gamma_N_alpha", "N_p"):
            p5, p50, p95 = sw.percentiles[k]
            row[f"{k}_nominal"] = sw.nominal[k]
            row[f"{k}_p5"] = p5
            row[f"{k}_p50"] = p50
            row[f"{k}_p95"] = p95
            row[f"{k}_decades"] = sw.decades[k]
            row[f"{k}_robustness"] = sw.robustness[k]
        row["pet_l_nominal_quad"] = sw.quad_frac["pet_l_nominal_quad"]["quad"]
        row["pet_l_in_nominal_quad_frac"] = sw.quad_frac["pet_l_nominal_quad"]["frac"]
        row["np_gna_nominal_quad"] = sw.quad_frac["np_gna_nominal_quad"]["quad"]
        row["np_gna_in_nominal_quad_frac"] = sw.quad_frac["np_gna_nominal_quad"]["frac"]
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default="outputs/cases/regime_sensitivity_summary.csv")
    args = parser.parse_args(argv)

    sweeps = run_sweep(n=args.n, seed=args.seed)
    df = _summary_frame(sweeps)
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 60)
    print(f"seed={args.seed}  N={args.n}  Fo(seasonal,decadal,secular) via tau")
    for name in CASE_ORDER:
        sw = sweeps[name]
        print(f"\n=== {name} ===")
        for k in ("Pe_T", "L_calL", "Gamma_N_alpha", "N_p"):
            p5, p50, p95 = sw.percentiles[k]
            print(
                f"  {k:14s} nominal={sw.nominal[k]:.3g}  "
                f"5-95% [{p5:.3g}, {p95:.3g}]  spans {sw.decades[k]:.2f} decades  "
                f"robustness(nominal side)={100 * sw.robustness[k]:.1f}%"
            )
        pq = sw.quad_frac["pet_l_nominal_quad"]
        nq = sw.quad_frac["np_gna_nominal_quad"]
        print(
            f"  in nominal (Pe_T,L) quad: {100 * pq['frac']:.1f}%  |  "
            f"in nominal (N_p,GNa) quad: {100 * nq['frac']:.1f}%"
        )
        print("  coherent conventions (Pe_T, L, GNa, N_p):")
        for cname, cc in sw.coherent.items():
            print(
                f"    {cname:9s} Pe_T={cc['Pe_T']:.3g} L={cc['L_calL']:.3g} "
                f"GNa={cc['Gamma_N_alpha']:.3g} N_p={cc['N_p']:.3g}"
            )

    print("\n=== contribution-to-spread (|exponent| x decades, mean over cases) ===")
    cts = contribution_to_spread_table(sweeps)
    for num, d in cts.items():
        ranked = sorted(d.items(), key=lambda kv: kv[1], reverse=True)
        pretty = ", ".join(f"{s}:{v:.2f}" for s, v in ranked)
        print(f"  {num:14s} {pretty}")

    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
