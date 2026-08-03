#!/usr/bin/env python3
"""Tarim Basin real-data benchmark: advective detectability + operator check.

Replaces the earlier synthetic 2-D "geothermal spike" demonstration with a
benchmark against REAL published borehole observations:

Liu, S., Lei, X., & Wang, L. (2015). New heat flow determination in northern
Tarim Craton, northwest China. Geophys. J. Int. 200(2), 1196-1206,
doi:10.1093/gji/ggu458 -- ten oil-exploration wells with CONTINUOUS
STEADY-STATE temperature logs (linear below 500 m), measured thermal
conductivity, gradient, and heat flow (mean 43.1 +/- 3.0 mW/m^2).

Two panels, the field-constrained result first:

(a) Advective detectability -- the substantive result.  At the parameters of
    well S4, a sustained vertical Darcy flux sweep shows how advection curves
    T(z) away from the observed linear log (Bredehoeft & Papadopulos 1965).
    The logs are linear to within the logging noise over 500 m - TD in all ten
    wells, which bounds |v_z| from ABOVE: any larger sustained flux would have
    left a curvature the logs do not show.  This is an inverse hydrological
    constraint obtained from thermal data alone, and it is drawn from the
    logged temperatures themselves rather than from a derived quantity.

(b) Steady-conduction operator verification -- a consistency check, NOT a
    field validation.  For each well the 1-D FVM solver is driven from an
    isothermal state with the well's reported basal heat flow and thermal
    conductivity, and the steady simulated gradient is compared with the
    reported gradient.  These inputs are NOT independent: in the table of Liu
    et al. (2015) the reported heat flow satisfies Q_obs = lambda * G_obs to
    the last printed digit for all ten wells (max residual 0.05 mW/m^2,
    0.12 per cent), so Q_obs is a product of lambda and G_obs rather than a
    separate measurement.  Recovering G_obs from (lambda, Q_obs) therefore
    verifies only that the DISCRETISED steady-conduction operator reproduces
    Fourier's law at field-realistic parameters, grid spacing and time step;
    it cannot corroborate the closure against data.  The shaded band is the
    +/- 5 per cent laboratory tolerance on lambda, i.e. the measurement
    resolution against which the operator agreement should be judged.

Outputs (outputs/cases/):
  tarim_benchmark.nc, tarim_benchmark_summary.csv,
  fig_tarim_benchmark.pdf (vector, Nature-family style; copied into
  REVIEWS/R2/manuscript/figures/).

Usage::

    PYTHONPATH=src python scripts/run_tarim_benchmark.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from gt_theory.solvers.column_fvm_permafoam import run_column_fvm_permafoam

YEAR_S = 365.25 * 86400.0
REPO = Path(__file__).resolve().parents[1]
OUTDIR = REPO / "outputs/cases"
FIGDIR = REPO / "REVIEWS/R2/manuscript/figures"

# ---------------------------------------------------------------------------
# Liu, Lei & Wang (2015, GJI 200, 1196-1206; doi:10.1093/gji/ggu458), Table:
# ten wells, continuous steady-state logs, 500 m - TD interval.
# Columns: depth interval top/bottom (m), conductivity (W/m/K),
# observed gradient (K/km), observed heat flow (mW/m^2).
# ---------------------------------------------------------------------------
LIU2015_WELLS = [
    # name,    z0,   z1,    lam,   G_obs, Q_obs
    ("TK412",  500., 1602., 1.857, 22.5, 41.8),
    ("S96",    500., 1714., 1.899, 23.6, 44.8),
    ("TS1",    500., 1807., 1.812, 23.3, 42.2),
    ("S111",   500., 1607., 1.881, 22.7, 42.7),
    ("S4",     500., 2070., 1.797, 27.5, 49.4),
    ("S6",     500., 2103., 1.802, 25.9, 46.7),
    ("S108",   500., 1620., 1.818, 22.6, 41.1),
    ("TP13",   500., 1716., 1.790, 23.1, 41.3),
    ("KZ2",    500., 1820., 1.737, 23.4, 40.6),
    ("THN2",   500., 2121., 1.715, 23.4, 40.1),
]
MEAN_Q, SD_Q = 43.1, 3.0  # mW/m^2, Liu et al. 2015

# Relative tolerance on the per-well conductivity used for the panel-(b) band.
# 5 per cent is the accuracy conventionally quoted for laboratory steady-state
# (divided-bar) conductivity determinations on core, which is how Liu et al.
# (2015) obtain lambda.  The SD_Q/MEAN_Q = 7.0 per cent spread of the reported
# heat flows is NOT used here: it is inter-well geological variability, not a
# per-well measurement error, so it would overstate the tolerance on lambda.
LAMBDA_REL_SD = 0.05

T_SURF_C = 14.0        # temperature at the 500 m datum (removes seasonal zone)
POROSITY = 0.10        # consolidated basin sediments
RHO_R, C_R = 2650.0, 900.0
RHO_W, C_W = 1000.0, 4186.0
LAMBDA_W = 0.60
MU_HOT = 5.0e-4        # water at ~40-60 degC
G_E = 9.81
LOG_NOISE_K = 0.5      # conservative deviation threshold vs a linear log (K)


def lambda_r_from_bulk(lam_bulk: float, phi: float) -> float:
    """Invert the solver's geometric-mean mixing at S_i = 0 so the column's
    effective conductivity equals the well's measured bulk conductivity."""
    return (lam_bulk / LAMBDA_W**phi) ** (1.0 / (1.0 - phi))


def run_well_conductive(z0: float, z1: float, lam: float, Q_mw: float):
    """Drive the column from isothermal state with the reported basal heat
    flow; return the steady simulated gradient over the logged interval.

    Q_mw and lam are not independent (Q_obs = lam * G_obs in the source
    table), so the returned gradient tests the discrete operator, not the
    closure -- see the module docstring."""
    L = z1 - z0
    dz = L / 100.0
    rho_c_bulk = (1 - POROSITY) * RHO_R * C_R + POROSITY * RHO_W * C_W
    kappa = lam / rho_c_bulk
    t_ss = 6.0 * L * L / kappa                    # >> diffusion time
    nt = 4000
    r = run_column_fvm_permafoam(
        depth_max_m=L, dz_m=dz, duration_s=t_ss, dt_s=t_ss / nt,
        porosity=POROSITY,
        lambda_r=lambda_r_from_bulk(lam, POROSITY), rho_r=RHO_R, c_r=C_R,
        lambda_w=LAMBDA_W, rho_w=RHO_W, c_w=C_W, mu=MU_HOT, g=G_E,
        K_zz=1.0e-18,                             # tight basin rock: no flow
        T_f=-50.0, dTc=1.0,                       # freezing irrelevant (warm)
        gamma_n_alpha_scale=1.0,
        sat=T_SURF_C, p_top=0.0, q_bot=Q_mw * 1e-3,
        # hydrostatic Dirichlet base: suppresses the spurious gravity
        # percolation the zero-gradient BC would allow (Pe ~ 0.07,
        # a 3 per cent gradient bias -- itself a measure of the
        # closure's advective sensitivity).
        bot_p_bc="dirichlet", p_bot=RHO_W * G_E * L,
        T_init=T_SURF_C, p_init=RHO_W * G_E * (np.arange(100) + 0.5) * dz,
    )
    T_end = r.T[-1]
    # steady check: last two snapshots
    drift = float(np.max(np.abs(r.T[-1] - r.T[-2])))
    G_sim = float(np.polyfit(r.z, T_end, 1)[0]) * 1e3  # K/km
    return G_sim, drift


def run_s4_advective_sweep(v_targets):
    """Well-S4 column with a sustained vertical Darcy flux imposed through a
    bottom-Dirichlet excess pressure; returns steady T(z) per flux."""
    name, z0, z1, lam, G_obs, Q_obs = [w for w in LIU2015_WELLS if w[0] == "S4"][0]
    L = z1 - z0
    dz = L / 100.0
    z = (np.arange(100) + 0.5) * dz
    rho_c_bulk = (1 - POROSITY) * RHO_R * C_R + POROSITY * RHO_W * C_W
    kappa = lam / rho_c_bulk
    T_bot = T_SURF_C + G_obs * 1e-3 * L
    k_int = 1.0e-14
    t_ss = 6.0 * L * L / kappa
    nt = 4000
    profiles, pe_list = [], []
    for v in v_targets:
        dp_excess = -v * MU_HOT * L / k_int  # upward (discharge) Darcy flux v
        r = run_column_fvm_permafoam(
            depth_max_m=L, dz_m=dz, duration_s=t_ss, dt_s=t_ss / nt,
            porosity=POROSITY,
            lambda_r=lambda_r_from_bulk(lam, POROSITY), rho_r=RHO_R, c_r=C_R,
            lambda_w=LAMBDA_W, rho_w=RHO_W, c_w=C_W, mu=MU_HOT, g=G_E,
            K_zz=k_int,
            T_f=-50.0, dTc=1.0,
            gamma_n_alpha_scale=1.0,
            sat=T_SURF_C, p_top=0.0, q_bot=Q_obs * 1e-3,
            bot_p_bc="dirichlet", p_bot=RHO_W * G_E * L + dp_excess,
            T_init=T_SURF_C + G_obs * 1e-3 * z, p_init=RHO_W * G_E * z,
        )
        profiles.append(r.T[-1])
        pe_rho_c = RHO_W * C_W  # advective carrier is the fluid
        pe_list.append(v * pe_rho_c * L / lam)
        v_num = float(np.median(r.v_darcy[-1]))
        print(f"  v_target={v: .2e} m/s  v_model(median)={v_num: .2e}  "
              f"Pe={pe_list[-1]:.3f}  maxdev={np.max(np.abs(r.T[-1] - (T_SURF_C + G_obs*1e-3*z))):.3f} K")
    return z, np.array(profiles), np.array(pe_list), (T_SURF_C + G_obs * 1e-3 * z), lam, L, kappa


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # Non-independence audit: in W/m/K * K/km the product lambda * G_obs is
    # already in mW/m^2, so it is directly comparable with the reported Q_obs.
    print("Reported heat flow vs lambda * G_obs (non-independence audit) ...")
    for name, z0, z1, lam, G_obs, Q_obs in LIU2015_WELLS:
        print(f"  {name:6s}: lam*G_obs={lam * G_obs:6.3f}  Q_obs={Q_obs:5.1f} "
              f"mW/m^2  resid={lam * G_obs - Q_obs:+.3f} "
              f"({100.0 * (lam * G_obs - Q_obs) / Q_obs:+.3f} %)")

    print("Panel (b): steady-conduction operator verification, 10 wells ...")
    rows = []
    for name, z0, z1, lam, G_obs, Q_obs in LIU2015_WELLS:
        G_sim, drift = run_well_conductive(z0, z1, lam, Q_obs)
        rows.append(dict(well=name, lambda_W_mK=lam, Q_obs_mW_m2=Q_obs,
                         Q_lambda_G_mW_m2=lam * G_obs,
                         G_obs_K_km=G_obs, G_sim_K_km=G_sim, steady_drift_K=drift))
        print(f"  {name:6s}: G_obs={G_obs:5.1f}  G_sim={G_sim:5.2f} K/km  "
              f"(drift {drift:.1e} K)")
    df = pd.DataFrame(rows)
    resid = df.G_sim_K_km - df.G_obs_K_km
    print(f"  gradient residual: mean={resid.mean():+.2f}, max|.|={resid.abs().max():.2f} K/km")
    q_resid = df.Q_lambda_G_mW_m2 - df.Q_obs_mW_m2
    print(f"  Q_obs non-independence: max|lam*G_obs - Q_obs|={q_resid.abs().max():.3f} mW/m^2 "
          f"({100.0 * (q_resid / df.Q_obs_mW_m2).abs().max():.3f} %)")

    print("Panel (a): S4 advective sweep ...")
    v_targets = np.array([0.0, 1e-11, 3e-11, 1e-10, 3e-10, 1e-9])
    z, profs, pes, T_lin, lam_s4, L_s4, kappa_s4 = run_s4_advective_sweep(v_targets)

    # detectability: smallest sweep flux whose max deviation exceeds LOG_NOISE_K
    devs = np.array([np.max(np.abs(p - T_lin)) for p in profs])
    det = v_targets[devs > LOG_NOISE_K]
    v_detect = float(det[0]) if det.size else np.nan
    print(f"  max deviations (K): {np.round(devs, 3)}")
    print(f"  detectability threshold (dev > {LOG_NOISE_K} K): |v_z| < {v_detect:.1e} m/s"
          f" = {v_detect * YEAR_S * 1e3:.2f} mm/yr")

    df.to_csv(OUTDIR / "tarim_benchmark_summary.csv", index=False)
    xr.Dataset(
        data_vars=dict(
            T_adv=(("v_darcy", "z_m"), profs.astype("float32")),
            T_linear_obs=(("z_m",), T_lin.astype("float32")),
            max_deviation_K=(("v_darcy",), devs.astype("float32")),
            Pe_T=(("v_darcy",), pes.astype("float32")),
            G_obs_K_km=(("well",), df.G_obs_K_km.values.astype("float32")),
            G_sim_K_km=(("well",), df.G_sim_K_km.values.astype("float32")),
            Q_obs_mW_m2=(("well",), df.Q_obs_mW_m2.values.astype("float32")),
            Q_lambda_G_mW_m2=(("well",), df.Q_lambda_G_mW_m2.values.astype("float32")),
        ),
        coords=dict(v_darcy=v_targets, z_m=z, well=df.well.values),
        attrs=dict(
            source="Liu, Lei & Wang 2015, GJI 200:1196-1206, doi:10.1093/gji/ggu458",
            mean_heat_flow_mW_m2=MEAN_Q, sd_heat_flow_mW_m2=SD_Q,
            v_detectability_m_s=v_detect, log_noise_K=LOG_NOISE_K,
            lambda_rel_sd=LAMBDA_REL_SD,
            note=("Q_obs = lambda * G_obs to the last printed digit in the "
                  "source table; panel (b) is an operator verification, not "
                  "an independent field validation"),
        ),
    ).to_netcdf(OUTDIR / "tarim_benchmark.nc")

    make_figure(df, z, profs, v_targets, pes, T_lin, devs, v_detect,
                OUTDIR / "fig_tarim_benchmark.pdf")
    FIGDIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUTDIR / "fig_tarim_benchmark.pdf", FIGDIR / "fig_tarim_benchmark.pdf")
    print(f"copied figure to {FIGDIR / 'fig_tarim_benchmark.pdf'}")
    return 0


def make_figure(df, z, profs, v_targets, pes, T_lin, devs, v_detect, out: Path):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 6, "axes.labelsize": 7, "axes.titlesize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "figure.dpi": 300, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.linewidth": 0.6, "lines.linewidth": 0.9,
    })
    C_OBS = "#1a1a1a"

    # the field-constrained result leads: panel (a) is the wider left-hand panel
    fig, ax = plt.subplots(1, 2, figsize=(7.09, 3.1),
                           gridspec_kw=dict(width_ratios=[1.45, 1.0]))

    # (a) advective distortion of the S4 profile -- the detectability bound
    a = ax[0]
    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(v_targets)))
    for p, v, pe, c in zip(profs, v_targets, pes, colors):
        lab = ("conductive (v = 0)" if v == 0.0
               else f"v = {v*YEAR_S*1000:.1f} mm yr$^{{-1}}$ (Pe$_T$={pe:.2f})")
        a.plot(p - T_lin, z + 500.0, color=c, lw=0.9, label=lab)
    a.axvline(0.0, color=C_OBS, lw=0.7)
    a.axvspan(-LOG_NOISE_K, LOG_NOISE_K, color="0.9", zorder=0,
              label=f"±{LOG_NOISE_K:.1f} K (observed logs linear)")
    a.set_xlabel(r"T $-$ T$_{\mathrm{linear\ (observed)}}$ (K)")
    a.set_ylabel("depth (m)")
    a.invert_yaxis()
    # the bound the observed linearity places on sustained vertical Darcy flux
    if np.isfinite(v_detect):
        e10 = int(np.floor(np.log10(v_detect)))
        a.text(0.03, 0.04,
               f"logs linear to $\\pm${LOG_NOISE_K:.1f} K\n"
               f"$\\Rightarrow\\ |v_z| < {v_detect / 10**e10:.0f}"
               f"\\times10^{{{e10}}}$ m s$^{{-1}}$\n"
               f"({v_detect * YEAR_S * 1e3:.2f} mm yr$^{{-1}}$)",
               transform=a.transAxes, fontsize=6, va="bottom", ha="left",
               bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", lw=0.4))
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.02),
             ncol=2, handlelength=1.4, columnspacing=0.8)
    # inset: the low-flux end, where the bound is actually set -- at full scale
    # the +/- LOG_NOISE_K band is a hairline and the argument is unreadable
    ins = a.inset_axes([0.11, 0.56, 0.30, 0.38])
    ins.axvspan(-LOG_NOISE_K, LOG_NOISE_K, color="0.9", zorder=0)
    for p, c in zip(profs, colors):
        ins.plot(p - T_lin, z + 500.0, color=c, lw=0.7)
    ins.axvline(0.0, color=C_OBS, lw=0.5)
    ins.set_xlim(-2.6, 0.4)
    ins.invert_yaxis()
    ins.tick_params(labelsize=5, length=2, pad=1.5)
    ins.set_xlabel("$\\Delta$T (K)", fontsize=5, labelpad=1.0)

    # (b) simulated vs reported gradient, 1:1 -- operator verification only
    b = ax[1]
    lo, hi = 21.0, 29.0
    xx = np.linspace(lo, hi, 64)
    # the column is driven by Q_obs at fixed lambda and settles on G = Q/lambda,
    # so a +/- LAMBDA_REL_SD tolerance on lambda maps to the band
    # [G/(1 + eps), G/(1 - eps)] straddling the 1:1 line
    b.fill_between(xx, xx / (1.0 + LAMBDA_REL_SD), xx / (1.0 - LAMBDA_REL_SD),
                   color="0.88", lw=0, zorder=0,
                   label=f"±{LAMBDA_REL_SD*100:.0f}% on $\\lambda$")
    b.plot([lo, hi], [lo, hi], color="0.6", lw=0.7, ls="--", zorder=1)
    sc = b.scatter(df.G_obs_K_km, df.G_sim_K_km, c=df.Q_obs_mW_m2,
                   cmap="viridis", s=18, zorder=3, edgecolors="k", linewidths=0.4)
    cb = fig.colorbar(sc, ax=b, pad=0.02)
    cb.set_label("reported heat flow (mW m$^{-2}$)")
    b.set_xlabel("reported gradient (K km$^{-1}$)")
    b.set_ylabel("simulated gradient (K km$^{-1}$)")
    b.set_xlim(lo, hi); b.set_ylim(lo, hi)
    b.set_aspect("equal")
    b.legend(frameon=False, loc="upper left", handlelength=1.2)
    # in-axes label (never a title): names the panel and flags the circularity
    b.text(0.97, 0.04, "steady-conduction\noperator verification\n"
                       "(field $\\lambda$, $Q$; $Q\\!=\\!\\lambda G$\n"
                       "by construction)",
           transform=b.transAxes, fontsize=6, va="bottom", ha="right",
           linespacing=1.3)

    for a_, tag in zip(ax, "ab"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=8,
                fontweight="bold", va="bottom", ha="right")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
