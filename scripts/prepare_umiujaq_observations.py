#!/usr/bin/env python3
"""Prepare REAL observational products for the Umiujaq (Tasiapik valley)
VDTBS lithalsa supersite, for comparison against ``run_column_coupled``
(Main Concern 6 field benchmark).

Input
-----
``data/supersite_umiujaq/processed/vdtbs_thermistors.nc`` — the tidy
Borealis VDTBS bundle (doi:10.5683/SP3/QSRW0I), built from the
*post-cleaning* .tab files via :func:`gt_theory.io.nordicana.load_vdtbs_thermistors`.
Dims ``(time=8469, depth_m=32, borehole=5)``; daily ``T_degC`` in °C,
2001-06-28 .. 2024-09-07; YSI thermistors, accuracy ±0.1 °C.

Site facts (from the bundled README_EN.pdf):
  - 5 boreholes TA1..TA5 all within ~20 m in plan view (NAD83 CSRS
    E 305870..305890, N 6270117..6270120) — spatial replicates of one
    1-D column through the degrading VDTBS lithalsa mound.
  - TA1 (orig. CH2) is the central, longest, deepest array: a 2001-2014
    cable (0..16.17 m, offset registration) + a 2014-2024 cable
    (1..15 m at 1 m spacing). It is the primary comparison column.
  - TA2 (2014-2024, 1-14 m) and TA3 (2014-2024, 1-13 m) are the two
    other still-live arrays; TA4/TA5 are 2001-2014 only (subsided,
    unusable past 2014 per the data note).
  - No 0 m thermistor exists after the 2014 refurbishment; the TA1 0 m
    sensor is also flagged as air-exposed / erratic after ~2011.
  - "post-cleaning" means the providers already NaN'd drift / jumps /
    sensor-crossings / surface-exposure, so QC is upstream of this nc.

Outputs (written to ``data/supersite_umiujaq/processed/``)
----------------------------------------------------------
1. ``vdtbs_T_profile.nc`` — the OBSERVED T(z,t) profile product:
     * ``T_degC(time, depth_m)``          — TA1 primary column, native
                                            depths, full 2001-2024 record,
                                            gaps preserved as NaN.
     * ``T_ens_mean_degC(time, depth_common)`` /
       ``T_ens_std_degC`` / ``T_ens_n``   — 2014-2024 mean±spread across
                                            TA1/TA2/TA3 at integer depths
                                            1-13 m (an observational
                                            uncertainty envelope from
                                            spatial replicates).
     * ``thaw_front_m(time)``             — daily depth of the deepest
                                            0 °C isotherm at TA1 (thaw
                                            front / permafrost table).
     * ``thaw_front_annual_max_m(year)``  — end-of-season maximum thaw
                                            depth per year (the headline
                                            observable for the coupling
                                            comparison).
2. ``gst_observed.nc`` — the REAL ground-surface-temperature forcing:
     * ``gst_degC(time)``      — primary series: mean of the 0 m sensors
                                 while they exist (2001-2014), then the
                                 shallowest available thermistor (TA1
                                 1.0 m) for 2014-2024.
     * ``source_depth_m(time)``— provenance depth (0.0 or 1.0) so the
                                 2014 registration change is explicit.
     * ``gst_0m_degC(time)``   — pure 0 m series (2001-2014) for a clean
                                 true-GST run.
     * ``gst_1m_degC(time)``   — pure TA1 1.0 m series (2014-2024) for a
                                 clean no-splice run over the rich decade.
     * ``gst_0m_spread_K`` / ``n_surface_sensors`` — surface-sensor
                                 disagreement across TA1/TA4/TA5.

Run with::

    cd /home/bijanf/Documents/GT_Theory
    PYTHONPATH=src python scripts/prepare_umiujaq_observations.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Inter-borehole / inter-sensor std over all-NaN slices (single or zero
# valid replicates) legitimately yields NaN; silence the benign warning.
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")

REPO = Path(__file__).resolve().parents[1]
PROC = REPO / "data" / "supersite_umiujaq" / "processed"
SRC = PROC / "vdtbs_thermistors.nc"

PRIMARY_BOREHOLE = "TA1"
ENSEMBLE_BOREHOLES = ["TA1", "TA2", "TA3"]  # still-live 2014-2024 arrays
SURFACE_BOREHOLES = ["TA1", "TA4", "TA5"]  # boreholes with a 0 m sensor
COMMON_DEPTHS = list(range(1, 14))  # 1..13 m, common to TA1/TA2/TA3
GST_PROXY_DEPTH_M = 1.0  # shallowest post-2014 thermistor (TA1)
YSI_ACCURACY_K = 0.10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _daily_reindex(ds: xr.Dataset) -> xr.Dataset:
    """Put the record on a gap-free daily axis (fills the ~4 missing
    calendar days, incl. the 2014 refurbishment gap, with NaN)."""
    t = pd.to_datetime(ds.time.values)
    full = pd.date_range(t.min(), t.max(), freq="D")
    return ds.reindex(time=full)


def _sel_depth(da: xr.DataArray, depth: float) -> xr.DataArray:
    """Nearest-depth selection with a tight tolerance (depths are exact
    in this nc, but stay robust to float wobble)."""
    return da.sel(depth_m=depth, method="nearest", tolerance=0.01)


def _thaw_front_1d(depths: np.ndarray, profile: np.ndarray) -> tuple[float, float]:
    """Depth of the *deepest* 0 °C isotherm in a single vertical profile,
    plus the vertical spacing of the bracketing sensor pair.

    Scans finite (depth, T) pairs top-down and linearly interpolates
    every downward +→− zero crossing; returns the deepest one (base of
    the thawed zone above the permafrost / talik roof) and the depth gap
    ``z[i+1]-z[i]`` of the sensors straddling it. The bracket width is a
    reliability flag: ~1 m for the 2014-2024 fine cable, but up to ~4 m
    for the 2001-2014 cable after its mid-depth sensors died in 2005
    (leaving a 4.17->8.17 m gap), where the front depth is poorly
    constrained. NaN if the column never crosses 0 °C downward (fully
    frozen in winter, or too few finite sensors).
    """
    fin = np.isfinite(profile)
    z = depths[fin]
    T = profile[fin]
    if z.size < 2:
        return np.nan, np.nan
    order = np.argsort(z)
    z = z[order]
    T = T[order]
    deepest = np.nan
    bracket = np.nan
    for i in range(z.size - 1):
        if T[i] >= 0.0 and T[i + 1] < 0.0:
            zc = z[i] + (0.0 - T[i]) * (z[i + 1] - z[i]) / (T[i + 1] - T[i])
            deepest = zc  # keep overwriting -> ends on the deepest crossing
            bracket = z[i + 1] - z[i]
    return float(deepest), float(bracket)


# ---------------------------------------------------------------------------
# Product builders
# ---------------------------------------------------------------------------


def build_profile(ds: xr.Dataset) -> xr.Dataset:
    """Assemble ``vdtbs_T_profile.nc`` contents."""
    # --- Primary TA1 column on its native depths (drop all-NaN depths) ---
    ta1 = ds.T_degC.sel(borehole=PRIMARY_BOREHOLE)
    used = np.isfinite(ta1.values).any(axis=0)
    ta1 = ta1.isel(depth_m=np.where(used)[0])
    ta1 = ta1.drop_vars("borehole")
    ta1.name = "T_degC"

    depths = ta1.depth_m.values
    times = ta1.time.values

    # --- Observed thaw front (deepest 0 C isotherm) per day at TA1 ---
    prof = ta1.values  # (time, depth)
    tf_b = np.array([_thaw_front_1d(depths, prof[k, :]) for k in range(prof.shape[0])])
    tf = tf_b[:, 0]
    brk = tf_b[:, 1]
    thaw_front = xr.DataArray(tf, coords={"time": times}, dims=("time",), name="thaw_front_m")
    thaw_bracket = xr.DataArray(brk, coords={"time": times}, dims=("time",), name="thaw_front_bracket_m")

    # --- Annual end-of-season maximum thaw depth (headline observable) ---
    tf_ann = thaw_front.groupby("time.year").max()
    tf_ann.name = "thaw_front_annual_max_m"
    tf_ann_n = thaw_front.notnull().groupby("time.year").sum()
    # bracket width on the day of the annual maximum (reliability of each max)
    yrs = pd.to_datetime(times).year
    max_bracket = []
    for yr in tf_ann.year.values:
        sel = yrs == yr
        tfy = np.where(sel, tf, np.nan)
        if np.isfinite(tfy).any():
            imax = int(np.nanargmax(tfy))
            max_bracket.append(brk[imax])
        else:
            max_bracket.append(np.nan)
    tf_ann_bracket = xr.DataArray(
        np.array(max_bracket), coords={"year": tf_ann.year.values}, dims=("year",),
        name="thaw_front_annual_max_bracket_m",
    )

    # --- Multi-borehole envelope (2014-2024), integer depths 1-13 m ---
    sub = ds.T_degC.sel(
        borehole=ENSEMBLE_BOREHOLES,
        depth_m=[float(d) for d in COMMON_DEPTHS],
        method=None,
    )
    ens_mean = sub.mean("borehole", skipna=True).rename("T_ens_mean_degC")
    ens_std = sub.std("borehole", skipna=True).rename("T_ens_std_degC")
    ens_n = sub.notnull().sum("borehole").rename("T_ens_n")
    ens_mean = ens_mean.rename({"depth_m": "depth_common"})
    ens_std = ens_std.rename({"depth_m": "depth_common"})
    ens_n = ens_n.rename({"depth_m": "depth_common"})

    out = xr.Dataset(
        {
            "T_degC": ta1,
            "thaw_front_m": thaw_front,
            "thaw_front_bracket_m": thaw_bracket,
            "thaw_front_annual_max_m": tf_ann,
            "thaw_front_annual_max_bracket_m": tf_ann_bracket,
            "thaw_front_annual_n": tf_ann_n,
            "T_ens_mean_degC": ens_mean,
            "T_ens_std_degC": ens_std,
            "T_ens_n": ens_n,
        }
    )

    out["T_degC"].attrs = {
        "long_name": "observed ground temperature (primary column TA1)",
        "units": "degC",
        "measurement_accuracy_K": YSI_ACCURACY_K,
        "borehole": PRIMARY_BOREHOLE,
        "note": (
            "TA1 native depths: 2001-2014 cable at 0,0.17,2.17,4.17,6.17,"
            "8.17,11.17,14.17,16.17 m; 2014-2024 cable at 1..15 m (1 m "
            "spacing). Each depth is populated by exactly one cable era, "
            "so no within-depth splice is performed."
        ),
    }
    out["thaw_front_m"].attrs = {
        "long_name": "depth of deepest 0 degC isotherm at TA1 (thaw front / permafrost table)",
        "units": "m",
        "positive": "down",
        "method": "linear interpolation of the deepest downward +to- zero crossing of the daily T(z) profile",
    }
    out["thaw_front_bracket_m"].attrs = {
        "long_name": "vertical spacing of the sensor pair bracketing the thaw front",
        "units": "m",
        "note": (
            "reliability flag for thaw_front_m: ~1 m under the 2014-2024 fine cable; "
            "up to ~4 m for 2001-2014 after mid-depth sensors died in 2005 (4.17->8.17 m "
            "gap), where the front depth is poorly constrained."
        ),
    }
    out["thaw_front_annual_max_m"].attrs = {
        "long_name": "annual maximum thaw depth at TA1 (end-of-season thaw front)",
        "units": "m",
        "positive": "down",
        "note": "per-calendar-year maximum of thaw_front_m; the primary observable for the coupling comparison",
    }
    out["thaw_front_annual_n"].attrs = {
        "long_name": "number of days with a defined thaw front in the year",
        "units": "1",
    }
    out["T_ens_mean_degC"].attrs = {
        "long_name": "2014-2024 mean ground temperature across boreholes TA1/TA2/TA3",
        "units": "degC",
        "note": "observational envelope from spatial replicates on the same mound",
    }
    out["T_ens_std_degC"].attrs = {
        "long_name": "inter-borehole standard deviation of T (TA1/TA2/TA3)",
        "units": "K",
    }
    out["T_ens_n"].attrs = {"long_name": "number of boreholes with data", "units": "1"}
    out["depth_common"].attrs = {"long_name": "depth below ground surface", "units": "m", "positive": "down"}
    out["depth_m"].attrs = {"long_name": "depth below ground surface", "units": "m", "positive": "down"}

    out.attrs = {
        "title": "Umiujaq VDTBS observed ground-temperature profile product",
        "site": "Tasiapik valley lithalsa mound (VDTBS), Umiujaq, Nunavik, Canada",
        "source_dataset": "Borealis 10.5683/SP3/QSRW0I (post-cleaning)",
        "source_file": str(SRC),
        "primary_borehole": PRIMARY_BOREHOLE,
        "ensemble_boreholes": ",".join(ENSEMBLE_BOREHOLES),
        "citation": (
            "Fortier, P., Fortier, R., Allard, M., Lemieux, J.-M., Sarrazin, D. (2025). "
            "Subsurface ground temperature data from an instrumented permafrost mound, "
            "Tasiapik Valley, Umiujaq, Nunavik, Quebec, Canada (2001-2024). Borealis V1."
        ),
        "purpose": (
            "Real field benchmark (Main Concern 6): observable T(z,t) and thaw-front "
            "trajectory to compare against run_column_coupled across gamma_n_alpha_scale."
        ),
        "created_by": "scripts/prepare_umiujaq_observations.py",
    }
    return out


def build_gst(ds: xr.Dataset) -> xr.Dataset:
    """Assemble ``gst_observed.nc`` contents."""
    times = ds.time.values

    # 0 m surface sensors (2001-2014): TA1/TA4/TA5.
    s0 = ds.T_degC.sel(borehole=SURFACE_BOREHOLES)
    s0 = _sel_depth(s0, 0.0)  # (time, borehole)
    gst_0m = s0.mean("borehole", skipna=True)
    gst_0m_std = s0.std("borehole", skipna=True)
    n_surf = s0.notnull().sum("borehole")

    # Shallowest post-refurbishment thermistor: TA1 1.0 m (2014-2024).
    gst_1m = _sel_depth(ds.T_degC.sel(borehole=PRIMARY_BOREHOLE), GST_PROXY_DEPTH_M)

    # Primary spliced forcing: prefer real 0 m GST, fall back to 1 m proxy.
    has_surf = n_surf > 0
    gst = gst_0m.where(has_surf, gst_1m)
    source_depth = xr.where(has_surf, 0.0, xr.where(np.isfinite(gst_1m), GST_PROXY_DEPTH_M, np.nan))

    out = xr.Dataset(
        {
            "gst_degC": ("time", gst.values),
            "source_depth_m": ("time", source_depth.values.astype(float)),
            "gst_0m_degC": ("time", gst_0m.values),
            "gst_0m_spread_K": ("time", gst_0m_std.values),
            "n_surface_sensors": ("time", n_surf.values.astype("int16")),
            "gst_1m_degC": ("time", gst_1m.values),
        },
        coords={"time": times},
    )

    out["gst_degC"].attrs = {
        "long_name": "observed ground-surface-temperature forcing (shallowest thermistor)",
        "units": "degC",
        "measurement_accuracy_K": YSI_ACCURACY_K,
        "construction": (
            "mean of 0 m sensors (TA1/TA4/TA5) for 2001-2014; TA1 1.0 m thermistor "
            "for 2014-2024 (no 0 m sensor exists after the 2014 refurbishment). "
            "See source_depth_m for the provenance depth at each time."
        ),
        "caveat": (
            "The TA1 0 m sensor is flagged air-exposed/erratic after ~2011; TA4/TA5 "
            "surface sensors subsided. For a proper 0 m forcing over 2014-2024, use "
            "Nordicana D9 station VDTSYBU (not downloaded in this repo)."
        ),
    }
    out["source_depth_m"].attrs = {
        "long_name": "depth of the thermistor supplying gst_degC at each time",
        "units": "m",
    }
    out["gst_0m_degC"].attrs = {
        "long_name": "pure 0 m ground-surface temperature (mean of TA1/TA4/TA5); 2001-2014 only",
        "units": "degC",
    }
    out["gst_0m_spread_K"].attrs = {
        "long_name": "inter-sensor std of the 0 m surface temperature across TA1/TA4/TA5",
        "units": "K",
    }
    out["n_surface_sensors"].attrs = {
        "long_name": "number of 0 m sensors averaged into gst_0m_degC",
        "units": "1",
    }
    out["gst_1m_degC"].attrs = {
        "long_name": "TA1 1.0 m thermistor (no-splice top-boundary proxy); 2014-2024",
        "units": "degC",
    }
    out.attrs = {
        "title": "Umiujaq VDTBS observed ground-surface-temperature forcing",
        "site": "Tasiapik valley lithalsa mound (VDTBS), Umiujaq, Nunavik, Canada",
        "source_dataset": "Borealis 10.5683/SP3/QSRW0I (post-cleaning)",
        "source_file": str(SRC),
        "purpose": "Real GST top-boundary forcing for run_column_coupled (Main Concern 6).",
        "created_by": "scripts/prepare_umiujaq_observations.py",
    }
    return out


def _encoding(ds: xr.Dataset) -> dict:
    enc = {}
    for v in ds.data_vars:
        if np.issubdtype(ds[v].dtype, np.floating):
            enc[v] = {"dtype": "float32", "zlib": True, "complevel": 4, "_FillValue": np.float32(np.nan)}
        elif np.issubdtype(ds[v].dtype, np.integer):
            enc[v] = {"zlib": True, "complevel": 4}
    return enc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    if not SRC.exists():
        print(f"ERROR: source nc not found: {SRC}", file=sys.stderr)
        return 1

    ds = xr.open_dataset(SRC)
    ds = _daily_reindex(ds)

    profile = build_profile(ds)
    gst = build_gst(ds)

    p_profile = PROC / "vdtbs_T_profile.nc"
    p_gst = PROC / "gst_observed.nc"
    profile.to_netcdf(p_profile, encoding=_encoding(profile))
    gst.to_netcdf(p_gst, encoding=_encoding(gst))

    # --- stderr summary ---
    t = pd.to_datetime(profile.time.values)
    print("=== vdtbs_T_profile.nc ===", file=sys.stderr)
    print(f"  wrote {p_profile}", file=sys.stderr)
    print(f"  T_degC dims {dict(profile['T_degC'].sizes)}; depths(m)="
          f"{np.array2string(profile.depth_m.values, precision=2, max_line_width=200)}", file=sys.stderr)
    print(f"  time {t.min().date()}..{t.max().date()} (daily, n={t.size})", file=sys.stderr)
    print("  observed annual max thaw depth at TA1 (m)  [bracket = interp. gap; >2 m low-confidence]:", file=sys.stderr)
    tam = profile["thaw_front_annual_max_m"]
    for yr, val, n, bk in zip(
        tam.year.values, tam.values,
        profile["thaw_front_annual_n"].values,
        profile["thaw_front_annual_max_bracket_m"].values,
    ):
        if np.isfinite(val):
            flag = "  <-- coarse cable" if np.isfinite(bk) and bk > 2.0 else ""
            print(f"    {int(yr)}: {val:5.2f} m  (n_days={int(n)}, bracket={bk:.2f} m){flag}", file=sys.stderr)
    print("=== gst_observed.nc ===", file=sys.stderr)
    print(f"  wrote {p_gst}", file=sys.stderr)
    g = gst["gst_degC"].values
    sd = gst["source_depth_m"].values
    print(f"  gst_degC finite={int(np.isfinite(g).sum())}/{g.size}; "
          f"annual mean={np.nanmean(g):+.2f} C", file=sys.stderr)
    for d in (0.0, 1.0):
        m = sd == d
        if m.any():
            tt = t[m]
            print(f"    source_depth={d} m: {tt.min().date()}..{tt.max().date()} (n={int(m.sum())}, "
                  f"mean={np.nanmean(g[m]):+.2f} C)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
