#!/usr/bin/env python3
"""Umiujaq field benchmark driven by the paper's PRIMARY solver
(``run_column_fvm_permafoam``, enthalpy / apparent-heat-capacity
freeze-thaw), against REAL VDTBS thermistor observations.

Supersedes the figure of ``run_umiujaq_benchmark.py``, which drove the
latent-heat-free ``run_column_coupled`` and therefore (honestly) over-
predicted the thaw depth (~14-15 m vs the observed 4.9-7.9 m annual max)
and carried a 1.38 K RMSE.  Here the same real forcing, observed target,
and misfit machinery drive the FVM latent-heat solver, which shares the
``gamma_n_alpha_scale`` coupling knob, so the coupling effect can be
isolated *within* the latent-heat physics as well.

Runs
----
* FVM s=0 (decoupled) and s=1 (coupled): latent heat + freeze-thaw.
* run_column_coupled s=0 / s=1: kept as the NO-latent-heat reference
  (documents why latent heat is required, and reproduces the honest
  coupling null of the previous benchmark).

Registration and misfit are identical to run_umiujaq_benchmark.py:
model z=0 == real 1 m thermistor horizon; forcing gst_1m_degC
2014-2024; RMSE over the real 2-13 m depths on all days with finite
observations; thaw depth = deepest 0 degC isotherm, annual max.

Outputs (under outputs/supersite_umiujaq/):
  * benchmark_fvm_vs_observed.nc
  * benchmark_fvm_summary.csv
  * benchmark_umiujaq.pdf  (overwrites the old figure; also copied to
    REVIEWS/R2/manuscript/figures/benchmark_umiujaq.pdf)
plus, under outputs/tables/:
  * umiujaq_rmse_by_depth.tex  (per-depth misfit behind the pooled scalar)

Usage::

    cd /home/bijanf/Documents/GT_Theory
    PYTHONPATH=src python scripts/run_umiujaq_benchmark_fvm.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_umiujaq_forward import column_scalar_properties, load_config  # noqa: E402

from gt_theory.solvers import run_column_coupled, run_column_fvm_permafoam  # noqa: E402
from gt_theory.theory.effective_properties import (  # noqa: E402
    C_ICE,
    C_WATER,
    LAMBDA_ICE,
    LAMBDA_WATER,
    RHO_ICE,
)

DAY_S = 86400.0
SURF_OFFSET_M = 1.0  # model z=0 registered to the real 1 m thermistor horizon

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "data/supersite_umiujaq/site_config.yaml"
FORCING = REPO / "data/supersite_umiujaq/processed/gst_observed.nc"
PROFILE = REPO / "data/supersite_umiujaq/processed/vdtbs_T_profile.nc"
OUTDIR = REPO / "outputs/supersite_umiujaq"
FIG_COPY = REPO / "REVIEWS/R2/manuscript/figures/benchmark_umiujaq.pdf"
TABLE = REPO / "outputs/tables/umiujaq_rmse_by_depth.tex"

DEPTH_MAX_M = 14.0  # model column -> real 1..15 m
DZ_M = 0.10
PROBE_REAL_M = 5.0
CMP_MIN_M, CMP_MAX_M = 2.0, 13.0
FORCING_VAR = "gst_1m_degC"

# Freezing-curve half-width (piecewise-linear curve of theory.freezing_curve).
# 1.0 K is the solver default used throughout the paper's benchmarks; silty
# soils freeze over roughly this interval.  Not tuned to the observations.
FREEZE_DTC_K = 1.0


# ---------------------------------------------------------------------------
# Inputs (identical to run_umiujaq_benchmark.py)
# ---------------------------------------------------------------------------


def load_inputs() -> dict:
    g = xr.open_dataset(FORCING)
    prof = xr.open_dataset(PROFILE)

    time = g.time.values
    gst_raw = g[FORCING_VAR].values.astype(float)
    finite = np.where(np.isfinite(gst_raw))[0]
    i0, i1 = int(finite[0]), int(finite[-1])
    win = slice(i0, i1 + 1)
    dates = pd.to_datetime(time[win])
    gst = pd.Series(gst_raw[win]).interpolate(limit_direction="both").to_numpy()

    dm = prof.depth_m.values
    with np.errstate(invalid="ignore"):
        ic_block = prof["T_degC"].isel(time=slice(i0, i0 + 30)).values
        pv = np.where(
            np.isfinite(ic_block).any(axis=0),
            np.nanmean(np.where(np.isfinite(ic_block), ic_block, np.nan), axis=0),
            np.nan,
        )
    ic_mask = np.isfinite(pv) & (dm >= 1.0)

    depth_common = prof.depth_common.values
    obs = prof["T_ens_mean_degC"].isel(time=win).values

    return {
        "dates": dates,
        "gst": gst,
        "ic_depths_real": dm[ic_mask],
        "ic_vals": pv[ic_mask],
        "obs_depths_real": depth_common,
        "obs": obs,
        "obs_thaw_year": prof.thaw_front_annual_max_m.to_series(),
        "obs_thaw_bracket": prof.thaw_front_annual_max_bracket_m.to_series(),
    }


# ---------------------------------------------------------------------------
# Material mapping: site bulk properties -> FVM component properties
# ---------------------------------------------------------------------------


def fvm_material_kwargs(props: dict) -> dict:
    """Invert the site's UNFROZEN bulk talik properties (lambda_thermal,
    rho_c_eff at S_i = 0) to the matrix component properties the FVM
    solver's effective-property closures expect, so that at S_i = 0 the
    FVM column carries exactly the same lambda_eff and rho_c_eff as the
    run_column_coupled reference.  Frozen-state properties then follow
    from the paper's geometric-mean / two-phase mixing rules.
    """
    phi = props["porosity"]
    lam_bulk = props["lambda_thermal"]
    rho_c_bulk = props["rho_c_eff"]
    rho_w, c_w = props["rho_w"], props["c_w"]

    # lambda_eff(S_i=0) = lambda_r^(1-phi) * lambda_w^phi
    lambda_r = (lam_bulk / LAMBDA_WATER**phi) ** (1.0 / (1.0 - phi))
    # rho_c_eff(S_i=0) = (1-phi) rho_r c_r + phi rho_w c_w
    rho_r = 2650.0
    c_r = (rho_c_bulk - phi * rho_w * c_w) / ((1.0 - phi) * rho_r)
    if c_r <= 0:
        raise ValueError("bulk rho_c_eff inconsistent with porosity/fluid")

    return dict(
        porosity=phi,
        lambda_r=lambda_r,
        rho_r=rho_r,
        c_r=c_r,
        lambda_w=LAMBDA_WATER,
        lambda_i=LAMBDA_ICE,
        rho_w=rho_w,
        rho_i=RHO_ICE,
        c_w=c_w,
        c_i=C_ICE,
        mu=props["mu"],
        alpha_w=props["alpha_w"],
        beta_w=props["beta_w"],
        g=props["g"],
        K_zz=props["K_zz"],
    )


# ---------------------------------------------------------------------------
# Solver drivers
# ---------------------------------------------------------------------------


def run_fvm(inp: dict, props: dict, s: float) -> dict:
    nz = int(round(DEPTH_MAX_M / DZ_M))
    dz = DEPTH_MAX_M / nz
    z = (np.arange(nz) + 0.5) * dz  # cell centres
    real = z + SURF_OFFSET_M
    gst = inp["gst"]
    T_init = np.interp(real, inp["ic_depths_real"], inp["ic_vals"])
    p_init = props["rho_w"] * props["g"] * z  # hydrostatic (physical)
    duration_s = (gst.size - 1) * DAY_S

    r = run_column_fvm_permafoam(
        depth_max_m=DEPTH_MAX_M,
        dz_m=DZ_M,
        duration_s=duration_s,
        dt_s=DAY_S,
        **fvm_material_kwargs(props),
        T_f=0.0,
        dTc=FREEZE_DTC_K,
        gamma_n_alpha_scale=s,
        sat=gst,
        p_top=0.0,
        q_bot=0.0,
        bot_p_bc="neumann_hydrostatic",  # frozen silt below: no-flow base
        T_init=T_init,
        p_init=p_init,
    )
    return {"z": r.z, "real": r.z + SURF_OFFSET_M, "T": r.T, "p": r.p,
            "v": r.v_darcy, "S_i": r.S_i, "dz": dz}


def run_cn_reference(inp: dict, props: dict, s: float) -> dict:
    """run_column_coupled (NO latent heat) -- reference from the old benchmark."""
    z = np.arange(0.0, DEPTH_MAX_M + 0.5 * DZ_M, DZ_M)
    real = z + SURF_OFFSET_M
    gst = inp["gst"]
    T_init = np.interp(real, inp["ic_depths_real"], inp["ic_vals"])
    T_init[0] = gst[0]
    p_init = props["rho_w"] * props["g"] * z
    duration_s = (gst.size - 1) * DAY_S
    r = run_column_coupled(
        depth_max_m=DEPTH_MAX_M, dz_m=DZ_M, duration_s=duration_s, dt_s=DAY_S,
        **props, gamma_n_alpha_scale=s, sat=gst, p_top=0.0,
        T_init=T_init, p_init=p_init,
    )
    return {"z": z, "real": real, "T": r.T, "p": r.p, "dz": DZ_M}


# ---------------------------------------------------------------------------
# Diagnostics (identical machinery to run_umiujaq_benchmark.py)
# ---------------------------------------------------------------------------


def interp_to_obs_depths(T_tz: np.ndarray, real: np.ndarray, obs_depths: np.ndarray) -> np.ndarray:
    out = np.empty((T_tz.shape[0], obs_depths.size))
    for j, d in enumerate(obs_depths):
        iz = np.searchsorted(real, d)
        iz = np.clip(iz, 1, real.size - 1)
        z0, z1 = real[iz - 1], real[iz]
        w = np.clip((d - z0) / (z1 - z0), 0.0, 1.0)
        out[:, j] = (1 - w) * T_tz[:, iz - 1] + w * T_tz[:, iz]
    return out


def rmse_vs_obs(T_sim_obsdepth: np.ndarray, obs: np.ndarray, obs_depths: np.ndarray):
    use = (obs_depths >= CMP_MIN_M) & (obs_depths <= CMP_MAX_M)
    sq_all, per_depth = [], []
    for j in np.where(use)[0]:
        obs_j = obs[:, j]
        m = np.isfinite(obs_j)
        diff = T_sim_obsdepth[m, j] - obs_j[m]
        sq_all.append(diff**2)
        per_depth.append((obs_depths[j], float(np.sqrt(np.mean(diff**2))), int(m.sum())))
    allsq = np.concatenate(sq_all)
    return float(np.sqrt(np.mean(allsq))), per_depth, allsq.size


def thaw_series(T_tz: np.ndarray, z: np.ndarray, real: np.ndarray, dz: float) -> np.ndarray:
    """Deepest 0 C isotherm (real depth) per timestep."""
    out = np.full(T_tz.shape[0], np.nan)
    for n in range(T_tz.shape[0]):
        pr = T_tz[n]
        idx = np.where((pr[:-1] >= 0.0) & (pr[1:] < 0.0))[0]
        if idx.size:
            k = idx[-1]
            frac = pr[k] / (pr[k] - pr[k + 1])
            out[n] = z[k] + frac * dz + SURF_OFFSET_M
        elif np.all(pr >= 0.0):
            out[n] = real[-1]
    return out


def annual_max(series: np.ndarray, dates: pd.DatetimeIndex, years: np.ndarray) -> np.ndarray:
    ts = pd.Series(series, index=dates)
    ann = ts.groupby(ts.index.year).max()
    return np.array([ann.get(int(y), np.nan) for y in years])


def write_rmse_table(per_depth: list, rmse_pooled: float, n_pooled: int, out: Path) -> None:
    """Emit the per-depth misfit as a booktabs LaTeX table.

    ``per_depth`` is the (real depth, RMSE, n days) list returned by
    ``rmse_vs_obs``; the trailing row repeats the RMSE pooled over all
    (depth, day) pairs, so the table and the scalar quoted in the text are
    written from the same number and cannot drift apart.
    """
    rows = "\n".join(f"    {d:.1f} & {r_:.2f} & {npts:d} \\\\" for d, r_, npts in per_depth)
    tex = (
        "% Auto-generated by scripts/run_umiujaq_benchmark_fvm.py -- do not edit by hand.\n"
        "\\begin{table}[htbp]\n"
        "  \\centering\n"
        "  \\caption{Depth-resolved misfit of the primary FVM latent-heat solver "
        "(fully coupled, $s=1$) against the observed TA1/TA2/TA3 thermistor ensemble "
        f"at Umiujaq over {CMP_MIN_M:.0f}--{CMP_MAX_M:.0f}~m depth. $n$ is the number "
        "of daily samples with a finite observation pooled into that depth's RMSE. "
        "The final row is the RMSE pooled over all (depth, day) pairs, "
        f"{rmse_pooled:.2f}~K, which is the single value quoted in the text.}}\n"
        "  \\label{tab:umiujaq_rmse_depth}\n"
        "  \\begin{tabular}{ccc}\n"
        "    \\toprule\n"
        "    Depth (m) & RMSE (K) & $n$ (daily samples) \\\\\n"
        "    \\midrule\n"
        f"{rows}\n"
        "    \\midrule\n"
        f"    pooled ({CMP_MIN_M:.0f}--{CMP_MAX_M:.0f}~m) & {rmse_pooled:.2f} & {n_pooled:d} \\\\\n"
        "    \\bottomrule\n"
        "  \\end{tabular}\n"
        "\\end{table}\n"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tex, encoding="utf-8")
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(CONFIG)
    props = column_scalar_properties(cfg)
    inp = load_inputs()
    dates = inp["dates"]
    obs_depths = inp["obs_depths_real"]
    obs = inp["obs"]

    print("running FVM (latent heat) s=0 ...", flush=True)
    fvm0 = run_fvm(inp, props, 0.0)
    print("running FVM (latent heat) s=1 ...", flush=True)
    fvm1 = run_fvm(inp, props, 1.0)
    print("running run_column_coupled (no latent heat) s=0, s=1 ...", flush=True)
    cn0 = run_cn_reference(inp, props, 0.0)
    cn1 = run_cn_reference(inp, props, 1.0)

    # --- misfits ---
    runs = {"fvm_s0": fvm0, "fvm_s1": fvm1, "cn_s0": cn0, "cn_s1": cn1}
    T_obs_d, rmse, per_depth = {}, {}, {}
    for name, r in runs.items():
        T_obs_d[name] = interp_to_obs_depths(r["T"], r["real"], obs_depths)
        rmse[name], per_depth[name], n_used = rmse_vs_obs(T_obs_d[name], obs, obs_depths)

    # --- coupling effect, isolated (within each solver) ---
    dT_fvm = fvm1["T"] - fvm0["T"]
    dT_cn = cn1["T"] - cn0["T"]
    iz_probe_fvm = int(np.argmin(np.abs(fvm0["real"] - PROBE_REAL_M)))
    iz_probe_cn = int(np.argmin(np.abs(cn0["real"] - PROBE_REAL_M)))
    eff = {
        "fvm_dT_rms_probe_K": float(np.sqrt(np.mean(dT_fvm[:, iz_probe_fvm] ** 2))),
        "fvm_dT_max_K": float(np.max(np.abs(dT_fvm))),
        "cn_dT_rms_probe_K": float(np.sqrt(np.mean(dT_cn[:, iz_probe_cn] ** 2))),
        "cn_dT_max_K": float(np.max(np.abs(dT_cn))),
    }
    v_abs_med = float(np.median(np.abs(fvm1["v"])))
    v_abs_max = float(np.max(np.abs(fvm1["v"])))

    # --- thaw depth ---
    years = np.arange(int(dates.year.min()), int(dates.year.max()) + 1)
    thaw = {name: annual_max(thaw_series(r["T"], r["z"], r["real"], r["dz"]), dates, years)
            for name, r in runs.items()}
    thaw_obs = np.array([inp["obs_thaw_year"].get(int(y), np.nan) for y in years])
    thaw_obs_brk = np.array([inp["obs_thaw_bracket"].get(int(y), np.nan) for y in years])

    # --- console report ---
    print("=" * 74)
    print("Umiujaq VDTBS benchmark -- PRIMARY FVM latent-heat solver vs observed")
    print(f"  window {dates[0].date()} .. {dates[-1].date()}  (n={dates.size} daily steps)")
    print(f"  misfit over real {CMP_MIN_M:.0f}-{CMP_MAX_M:.0f} m (n_pts={n_used}); dTc={FREEZE_DTC_K} K")
    print("-" * 74)
    for name in ("fvm_s0", "fvm_s1", "cn_s0", "cn_s1"):
        print(f"  RMSE {name:6s} = {rmse[name]:.4f} K")
    print(f"  dRMSE FVM (s1-s0) = {rmse['fvm_s1'] - rmse['fvm_s0']:+.3e} K")
    print(f"  dRMSE CN  (s1-s0) = {rmse['cn_s1'] - rmse['cn_s0']:+.3e} K")
    print("  per-depth RMSE, FVM s=1:")
    for d, r_, npts in per_depth["fvm_s1"]:
        print(f"    real {d:5.1f} m : {r_:.3f} K  (n={npts})")
    print("-" * 74)
    print("  Coupling effect isolated (s=1 vs s=0), hydrostatic p_init:")
    print(f"    FVM: dT_rms @ {PROBE_REAL_M:.0f} m = {eff['fvm_dT_rms_probe_K']:.3e} K ; max|dT| = {eff['fvm_dT_max_K']:.3e} K")
    print(f"    CN : dT_rms @ {PROBE_REAL_M:.0f} m = {eff['cn_dT_rms_probe_K']:.3e} K ; max|dT| = {eff['cn_dT_max_K']:.3e} K")
    print(f"    |v_darcy| (FVM s=1): median = {v_abs_med:.3e} m/s, max = {v_abs_max:.3e} m/s")
    print("-" * 74)
    print("  Annual max thaw depth (real m):")
    print("    year   FVM(lat.heat)   CN(no lat.heat)   OBS   bracket")
    for yi, y in enumerate(years):
        print(f"    {y}:   {thaw['fvm_s1'][yi]:6.2f}          {thaw['cn_s1'][yi]:6.2f}      "
              f"{thaw_obs[yi]:5.2f}  {thaw_obs_brk[yi]:5.2f}")
    print("=" * 74)

    # --- NetCDF ---
    ds = xr.Dataset(
        data_vars=dict(
            T_fvm_s1=(("time", "obs_depth_m"), T_obs_d["fvm_s1"].astype("float32")),
            T_fvm_s0=(("time", "obs_depth_m"), T_obs_d["fvm_s0"].astype("float32")),
            T_cn_s1=(("time", "obs_depth_m"), T_obs_d["cn_s1"].astype("float32")),
            T_obs=(("time", "obs_depth_m"), obs.astype("float32")),
            dT_fvm_coupled_minus_decoupled=(("time", "model_z_m"), dT_fvm.astype("float32")),
            S_i_fvm_s1=(("time", "model_z_m"), fvm1["S_i"].astype("float32")),
            thaw_fvm_s1_m=(("year",), thaw["fvm_s1"].astype("float32")),
            thaw_cn_s1_m=(("year",), thaw["cn_s1"].astype("float32")),
            thaw_obs_m=(("year",), thaw_obs.astype("float32")),
            thaw_obs_bracket_m=(("year",), thaw_obs_brk.astype("float32")),
            gst_forcing_degC=(("time",), inp["gst"].astype("float32")),
        ),
        coords=dict(
            time=dates.values, obs_depth_m=obs_depths,
            model_z_m=fvm1["real"], year=years,
        ),
        attrs=dict(
            title="Umiujaq VDTBS benchmark: FVM latent-heat solver vs observed T(z,t)",
            solver="run_column_fvm_permafoam (primary) + run_column_coupled (no-latent-heat reference)",
            forcing=FORCING_VAR,
            forcing_source="Borealis VDTBS 10.5683/SP3/QSRW0I (Fortier et al. 2025)",
            surf_offset_m=SURF_OFFSET_M,
            freeze_dTc_K=FREEZE_DTC_K,
            rmse_fvm_s0_K=rmse["fvm_s0"], rmse_fvm_s1_K=rmse["fvm_s1"],
            rmse_cn_s0_K=rmse["cn_s0"], rmse_cn_s1_K=rmse["cn_s1"],
            fvm_dT_rms_probe_K=eff["fvm_dT_rms_probe_K"],
            fvm_dT_max_K=eff["fvm_dT_max_K"],
            cn_dT_max_K=eff["cn_dT_max_K"],
            v_darcy_abs_median_m_s=v_abs_med,
        ),
    )
    nc_path = OUTDIR / "benchmark_fvm_vs_observed.nc"
    ds.to_netcdf(nc_path)
    print(f"wrote {nc_path}")

    # --- CSV ---
    rows = [dict(run=name, rmse_vs_observed_K=rmse[name],
                 thaw_2024_sim_m=float(thaw[name][list(years).index(2024)]) if 2024 in years else np.nan)
            for name in runs]
    csv_path = OUTDIR / "benchmark_fvm_summary.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"wrote {csv_path}")

    # --- LaTeX table: per-depth misfit behind the pooled scalar ---
    write_rmse_table(per_depth["fvm_s1"], rmse["fvm_s1"], n_used, TABLE)

    # --- figure ---
    fig_path = OUTDIR / "benchmark_umiujaq.pdf"
    make_figure(
        dates=dates, obs_depths=obs_depths, obs=obs, T_obs_d=T_obs_d, rmse=rmse,
        years=years, thaw=thaw, thaw_obs=thaw_obs, thaw_obs_brk=thaw_obs_brk,
        dT_fvm=dT_fvm, dT_cn=dT_cn, real_fvm=fvm1["real"], real_cn=cn1["real"],
        eff=eff, out=fig_path,
    )
    FIG_COPY.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fig_path, FIG_COPY)
    print(f"copied figure to {FIG_COPY}")
    return 0


def make_figure(**k) -> None:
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
    C_OBS = "#1a1a1a"; C_FVM = "#b2182b"; C_CN = "#2166ac"

    dates = k["dates"]; obs_depths = k["obs_depths"]; obs = k["obs"]
    T = k["T_obs_d"]; rmse = k["rmse"]

    fig, ax = plt.subplots(1, 3, figsize=(7.09, 2.55))

    # (a) observed vs simulated T at real 5 m
    jo = int(np.argmin(np.abs(obs_depths - PROBE_REAL_M)))
    ax0 = ax[0]
    ax0.plot(dates, obs[:, jo], color=C_OBS, lw=0.8, label="observed")
    ax0.plot(dates, T["fvm_s1"][:, jo], color=C_FVM, lw=0.8, ls=(0, (3, 2)),
             label=f"FVM latent heat (RMSE {rmse['fvm_s1']:.2f} K)")
    ax0.plot(dates, T["cn_s1"][:, jo], color=C_CN, lw=0.7, alpha=0.8,
             label=f"no latent heat (RMSE {rmse['cn_s1']:.2f} K)")
    ax0.set_xlabel("year")
    ax0.set_ylabel("temperature at 5 m depth (°C)")
    ax0.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.04),
               handlelength=1.4)
    ax0.margins(x=0.01)
    import matplotlib.dates as mdates
    ax0.xaxis.set_major_locator(mdates.YearLocator(2))
    ax0.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # (b) annual max thaw depth
    ax1 = ax[1]
    years = k["years"]
    m = np.isfinite(k["thaw_obs"])
    yerr = np.abs(k["thaw_obs_brk"][m] - k["thaw_obs"][m])
    ax1.errorbar(years[m], k["thaw_obs"][m], yerr=yerr, fmt="o", color=C_OBS,
                 ms=2.5, lw=0.7, capsize=1.5, label="observed")
    ax1.plot(years, k["thaw"]["fvm_s1"], "s-", color=C_FVM, ms=2.5, lw=0.9,
             label="FVM latent heat")
    ax1.plot(years, k["thaw"]["cn_s1"], "^-", color=C_CN, ms=2.5, lw=0.9,
             label="no latent heat")
    ax1.set_xlabel("year")
    ax1.set_ylabel("annual max thaw depth (m)")
    ax1.invert_yaxis()
    ax1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.04),
               handlelength=1.4)

    # (c) coupling effect isolated: max_t |T(s=1) - T(s=0)| profiles
    ax2 = ax[2]
    prof_fvm = np.max(np.abs(k["dT_fvm"]), axis=0)
    prof_cn = np.max(np.abs(k["dT_cn"]), axis=0)
    ax2.plot(np.maximum(prof_fvm, 1e-12), k["real_fvm"], color=C_FVM, lw=1.0,
             label="FVM latent heat")
    ax2.plot(np.maximum(prof_cn, 1e-12), k["real_cn"], color=C_CN, lw=1.0,
             ls=(0, (3, 2)), label="no latent heat")
    ax2.set_xscale("log")
    ax2.set_xlabel(r"max$_t$ |T$_{s=1}$ − T$_{s=0}$| (K)")
    ax2.set_ylabel("depth (m)")
    ax2.invert_yaxis()
    ax2.axvline(0.1, color="0.6", lw=0.5, ls=":")
    ax2.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.04),
               handlelength=1.4)

    for a, tag in zip(ax, "abc"):
        a.text(-0.02, 1.06, tag, transform=a.transAxes, fontsize=8,
               fontweight="bold", va="bottom", ha="right")

    fig.tight_layout(w_pad=1.4)
    fig.savefig(k["out"], bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {k['out']}")


if __name__ == "__main__":
    raise SystemExit(main())
