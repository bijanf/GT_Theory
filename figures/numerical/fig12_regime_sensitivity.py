#!/usr/bin/env python3
"""Figure 12 -- scale-sensitivity of the regime-diagram placement.

Addresses reviewer Main Concern 5 and Specific Comments 8 & 11: the four
case-study markers were *designed* to fall inside the four regime
quadrants, so they cannot independently validate the regime *boundaries*.
This figure quantifies how sensitive the placement is to the analyst's
choice of characteristic scales, using a cheap solver-free Monte-Carlo
sweep of closed-form power-law numbers (see ``scripts/sensitivity_regime``).

Panel a: (Pe_T, L) heat-transport plane -- shaded 5-95% envelope
(independent scale sweep), the nominal solver point, and the coherent
seasonal/decadal/secular characterisation trajectory.
Panel b: mass-transport plane -- storage capacity phi*beta_w*dp against
the coupling ratio Gamma*N_alpha/N_p, whose single boundary is the
horizontal line at 1, with the physically-consistent-Delta_p markers
that collapse the ratio onto it.
Panel c: 5-95% whiskers for all four numbers versus the boundary value 1,
with the robustness (fraction on the nominal side of the boundary).
Panel d: analytic contribution-to-spread ranking (the SC8 answer).

NO ax.set_title / fig.suptitle anywhere -- all descriptive text is in the
caption.

Output:
``outputs/figures/numerical/fig12_regime_sensitivity.pdf`` (+ .png at 150 dpi).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull

from gt_theory.plotting.style import NATURE_2COL_INCH, apply_nature_style

# Make ``scripts`` importable when run as ``python figures/numerical/...``.
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.sensitivity_regime import (  # noqa: E402
    CASE_ORDER,
    NUMBER_LABELS,
    SCALE_LABELS,
    contribution_to_spread_table,
    run_sweep,
)

# Case colours match fig08_regime_placement.
CASE_COLOURS = {
    "permafrost": "#1f77b4",
    "geothermal": "#d62728",
    "arid_basin": "#7f7f7f",
    "thermo_poro": "#2ca02c",
}
CASE_LABELS = {
    "permafrost": "permafrost",
    "geothermal": "geothermal",
    "arid_basin": "arid basin",
    "thermo_poro": "thermo-poro coupled",
}

# Distinct muted colours for the four boundary numbers (panel d); chosen
# to not clash with the four case colours.
NUMBER_COLOURS = {
    "Pe_T": "#17becf",
    "L_calL": "#9467bd",
    "Gamma_N_alpha": "#e377c2",
    "N_p": "#8c564b",
}

COHERENT_MARKERS = {"seasonal": "o", "decadal": "s", "secular": "^"}
COHERENT_ORDER = ["seasonal", "decadal", "secular"]


# ---------------------------------------------------------------------------
# Shared drawing helpers.
# ---------------------------------------------------------------------------
def _envelope(ax, x: np.ndarray, y: np.ndarray, colour: str) -> None:
    """Filled convex hull of the inner (2.5-97.5%) log-space cloud."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x, y = x[ok], y[ok]
    lx, ly = np.log10(x), np.log10(y)
    m = (
        (lx >= np.percentile(lx, 2.5)) & (lx <= np.percentile(lx, 97.5))
        & (ly >= np.percentile(ly, 2.5)) & (ly <= np.percentile(ly, 97.5))
    )
    pts = np.column_stack([lx[m], ly[m]])
    if pts.shape[0] < 3:
        return
    try:
        hull = ConvexHull(pts)
    except Exception:
        return
    poly = 10.0 ** pts[hull.vertices]
    ax.add_patch(
        Polygon(
            poly, closed=True, facecolor=colour, edgecolor=colour,
            alpha=0.18, linewidth=0.6, zorder=1,
        )
    )
    # Solid edge on top at full opacity for a crisp outline.
    ax.add_patch(
        Polygon(
            poly, closed=True, facecolor="none", edgecolor=colour,
            alpha=0.9, linewidth=0.6, zorder=1.5,
        )
    )


def _coherent_trajectory(ax, sw, xk: str, yk: str) -> None:
    """Seasonal->decadal->secular leader + glyphs (case colour)."""
    colour = CASE_COLOURS[sw.name]
    xs = [sw.coherent[c][xk] for c in COHERENT_ORDER]
    ys = [sw.coherent[c][yk] for c in COHERENT_ORDER]
    ax.plot(xs, ys, "-", color=colour, linewidth=0.5, alpha=0.8, zorder=2.5)
    for c in COHERENT_ORDER:
        cc = sw.coherent[c]
        ax.scatter(
            cc[xk], cc[yk], marker=COHERENT_MARKERS[c], s=22,
            facecolor=colour, edgecolor="black", linewidth=0.3, zorder=3,
        )


def _nominal_point(ax, sw, xk: str, yk: str) -> None:
    ax.scatter(
        sw.nominal[xk], sw.nominal[yk], s=55, color=CASE_COLOURS[sw.name],
        edgecolor="black", linewidth=0.6, zorder=4,
    )


# ---------------------------------------------------------------------------
# Panel a: (Pe_T, L) plane.
# ---------------------------------------------------------------------------
def _panel_pe_l(ax, sweeps) -> None:
    for name in CASE_ORDER:
        sw = sweeps[name]
        _envelope(ax, sw.cloud["Pe_T"], sw.cloud["L_calL"], CASE_COLOURS[name])
    for name in CASE_ORDER:
        sw = sweeps[name]
        _coherent_trajectory(ax, sw, "Pe_T", "L_calL")
        _nominal_point(ax, sw, "Pe_T", "L_calL")

    ax.axvline(1.0, color="0.4", linestyle="--", linewidth=0.5, zorder=0.5)
    ax.axhline(1.0, color="0.4", linestyle=":", linewidth=0.5, zorder=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-5, 1e3)
    ax.set_ylim(1e-3, 1e2)
    ax.set_xlabel(r"$\mathrm{Pe}_T = q_c L / \kappa$")
    ax.set_ylabel(r"$\mathcal{L} = \rho_i L_f \phi / [(\rho c)_{\rm eff}\,\Delta T]$")
    for x, y, t in [
        (0.03, 40, "conduction\n+ latent"),
        (60, 40, "advection\n+ latent"),
        (60, 3e-3, "advection\n+ sensible"),
        (0.03, 3e-3, "conduction\n+ sensible"),
    ]:
        ax.text(x, y, t, fontsize=6, color="0.45", ha="left" if x < 1 else "center",
                va="center", zorder=0.6)
    ax.text(0.03, 0.97, "a", transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="top")
    ax.grid(True, which="both", linestyle=":", linewidth=0.3, alpha=0.5)


# ---------------------------------------------------------------------------
# Panel b: mass-transport plane (phi*beta_w*dp, Gamma*N_alpha/N_p).
# ---------------------------------------------------------------------------
def _panel_np_gamma(ax, sweeps) -> None:
    for name in CASE_ORDER:
        sw = sweeps[name]
        _envelope(ax, sw.cloud["N_p"], sw.cloud["Gamma_N_alpha"], CASE_COLOURS[name])
    for name in CASE_ORDER:
        sw = sweeps[name]
        _coherent_trajectory(ax, sw, "N_p", "Gamma_N_alpha")
        _nominal_point(ax, sw, "N_p", "Gamma_N_alpha")
        # Physically-consistent-Delta_p marker: open diamond, joined to the
        # nominal point by a thin dotted leader so the collapse is legible.
        pc = sw.coherent["phys_dp"]
        ax.plot(
            [sw.nominal["N_p"], pc["N_p"]],
            [sw.nominal["Gamma_N_alpha"], pc["Gamma_N_alpha"]],
            ":", color=CASE_COLOURS[name], linewidth=0.5, alpha=0.8, zorder=2.4,
        )
        ax.scatter(
            pc["N_p"], pc["Gamma_N_alpha"], marker="D", s=30,
            facecolor="none", edgecolor=CASE_COLOURS[name], linewidth=0.9,
            zorder=3.5,
        )

    # The single coupling boundary: Gamma*N_alpha/N_p = 1.
    ax.axhline(1.0, color="0.4", linestyle="--", linewidth=0.5, zorder=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-7, 1e-2)
    ax.set_ylim(1e-2, 1e3)
    ax.set_xlabel(r"$\phi\,\beta_w\,\Delta p$")
    ax.set_ylabel(r"$\Gamma N_\alpha / N_p = \alpha_w\,\Delta T / (\beta_w\,\Delta p)$")
    ax.text(1.5e-7, 3e2, "strong thermal-\nhydraulic coupling", fontsize=6,
            color="0.45", ha="left", va="center", zorder=0.6)
    ax.text(1.5e-7, 3e-2, "thermal feedback\nnegligible", fontsize=6,
            color="0.45", ha="left", va="center", zorder=0.6)
    ax.text(0.03, 0.97, "b", transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="top")
    ax.grid(True, which="both", linestyle=":", linewidth=0.3, alpha=0.5)


# ---------------------------------------------------------------------------
# Panel c: 5-95% whiskers vs the boundary value 1.
# ---------------------------------------------------------------------------
def _panel_whiskers(ax, sweeps) -> None:
    numbers = ["Pe_T", "L_calL", "Gamma_N_alpha", "N_p"]
    row_h = 1.0
    gap = 1.2
    yticks, ylabels = [], []
    y = 0.0
    for num in numbers:
        group_top = y
        for name in CASE_ORDER:
            sw = sweeps[name]
            p5, _p50, p95 = sw.percentiles[num]
            colour = CASE_COLOURS[name]
            ax.plot([p5, p95], [y, y], "-", color=colour, linewidth=1.6,
                    solid_capstyle="round", zorder=2)
            ax.scatter(sw.nominal[num], y, s=16, color=colour,
                       edgecolor="black", linewidth=0.4, zorder=3)
            ax.text(3.5e4, y, f"{100*sw.robustness[num]:.0f}%", fontsize=5.5,
                    color=colour, ha="right", va="center")
            y -= row_h
        yc = (group_top - (len(CASE_ORDER) - 1) * row_h / 2.0)
        yticks.append(yc)
        ylabels.append(NUMBER_LABELS[num])
        y -= gap
    ax.axvline(1.0, color="0.4", linestyle="-", linewidth=0.8, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(1e-6, 4e4)
    ax.set_ylim(y + gap - 0.6, 0.8)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_xlabel(r"5-95% range over scale choices (boundary $=1$; % on nominal side)")
    ax.tick_params(axis="y", length=0)
    ax.text(0.03, 0.97, "c", transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="top")
    ax.grid(True, axis="x", which="both", linestyle=":", linewidth=0.3, alpha=0.5)


# ---------------------------------------------------------------------------
# Panel d: contribution-to-spread ranking.
# ---------------------------------------------------------------------------
def _panel_contrib(ax, sweeps) -> None:
    cts = contribution_to_spread_table(sweeps)
    numbers = ["Pe_T", "L_calL", "Gamma_N_alpha", "N_p"]
    y = 0.0
    yticks, ylabels = [], []
    gap = 1.0
    for num in numbers:
        items = sorted(cts[num].items(), key=lambda kv: kv[1])  # ascending -> longest on top after loop
        group_ys = []
        for scale, val in items:
            ax.barh(y, val, height=0.7, color=NUMBER_COLOURS[num],
                    edgecolor="black", linewidth=0.3, zorder=2)
            ax.text(val + 0.03, y, SCALE_LABELS[scale], fontsize=6,
                    va="center", ha="left")
            group_ys.append(y)
            y += 1.0
        yc = float(np.mean(group_ys))
        yticks.append(yc)
        ylabels.append(NUMBER_LABELS[num])
        y += gap
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_xlim(0, 3.1)
    ax.set_ylim(-0.7, y - gap + 0.2)
    ax.set_xlabel(r"contribution to spread  $|{\rm exponent}|\times$ decades of range")
    ax.tick_params(axis="y", length=0)
    ax.text(0.03, 0.97, "d", transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="top")
    ax.grid(True, axis="x", which="major", linestyle=":", linewidth=0.3, alpha=0.5)


# ---------------------------------------------------------------------------
# Legends.
# ---------------------------------------------------------------------------
def _add_legends(fig) -> None:
    case_handles = [
        mpatches.Patch(facecolor=CASE_COLOURS[c], edgecolor="black",
                       linewidth=0.4, alpha=0.6, label=CASE_LABELS[c])
        for c in CASE_ORDER
    ]
    marker_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="0.5",
               markeredgecolor="black", markersize=6, label="nominal solver point"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="0.5",
               markeredgecolor="black", markersize=4, label="seasonal"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="0.5",
               markeredgecolor="black", markersize=4, label="decadal"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="0.5",
               markeredgecolor="black", markersize=4, label="secular"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="none",
               markeredgecolor="0.3", markersize=5,
               label=r"physically-consistent $\Delta p$"),
    ]
    leg1 = fig.legend(handles=case_handles, ncol=4, loc="lower center",
                      bbox_to_anchor=(0.5, 0.055), frameon=False,
                      handlelength=1.2, columnspacing=1.4, fontsize=6.5)
    fig.add_artist(leg1)
    fig.legend(handles=marker_handles, ncol=5, loc="lower center",
               bbox_to_anchor=(0.5, 0.005), frameon=False,
               handlelength=1.2, columnspacing=1.2, fontsize=6.5)


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20260706)
    parser.add_argument(
        "--out", default="outputs/figures/numerical/fig12_regime_sensitivity.pdf")
    args = parser.parse_args(argv)

    sweeps = run_sweep(n=args.n, seed=args.seed)

    apply_nature_style()
    fig, axes = plt.subplots(2, 2, figsize=(NATURE_2COL_INCH, 5.6))
    _panel_pe_l(axes[0, 0], sweeps)
    _panel_np_gamma(axes[0, 1], sweeps)
    _panel_whiskers(axes[1, 0], sweeps)
    _panel_contrib(axes[1, 1], sweeps)
    _add_legends(fig)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.98, bottom=0.15,
                        wspace=0.28, hspace=0.32)

    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    png_path = out_path.with_suffix(".png")
    fig.savefig(png_path, dpi=150)
    print(f"wrote {out_path}")
    print(f"wrote {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
