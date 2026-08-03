"""Volumetric enthalpy of the two-phase (water + ice) porous medium.

The apparent-heat-capacity treatment of freeze--thaw used by both
column solvers absorbs the latent heat into a state-dependent
``c_app(T)`` inside the freezing interval.  That is a *chord*
approximation to the enthalpy: it is exact only in the limit of
vanishing time step, so the conservative statement of the energy
balance has to be written in terms of the enthalpy itself,

    H(z) = (1 - phi) rho_r c_r T
           + phi[(1 - S_i) rho_w c_w + S_i rho_i c_i] T
           - phi rho_w L_f S_i,

where the last term is the latent contribution (freezing decreases H
at constant T).  Comparing the discrete budget of ``C_app dT/dt``
against the discrete budget of ``dH/dt`` over the same boundary fluxes
is exactly what exposes that chord error, which is why this lives in
the theory layer rather than inside a benchmark: the solver's own
budget diagnostics import it.

It is re-exported by :mod:`gt_theory.benchmarks.bonacina`, whose
Bonacina (1973) closure check was its original consumer.
"""

from __future__ import annotations

import numpy as np


def enthalpy_density(
    T: np.ndarray,
    S_i: np.ndarray,
    *,
    porosity: float,
    rho_r: float,
    c_r: float,
    rho_w: float,
    c_w: float,
    rho_i: float,
    c_i: float,
    L_f: float,
    T_ref: float = 0.0,
) -> np.ndarray:
    """Volumetric enthalpy H(z, t) (J m^-3).

    The latent-heat contribution is ``- phi rho_w L_f S_i``, i.e.
    freezing decreases H at constant T (latent heat is released
    on freezing, then carried as a negative-S_i contribution in
    this sign convention).
    """
    T_a = np.asarray(T, dtype=float)
    S_a = np.asarray(S_i, dtype=float)
    phi = float(porosity)
    sensible = (
        (1.0 - phi) * rho_r * c_r + phi * ((1.0 - S_a) * rho_w * c_w + S_a * rho_i * c_i)
    ) * (T_a - T_ref)
    latent = -phi * rho_w * L_f * S_a
    return sensible + latent


def column_integrated_enthalpy(
    T: np.ndarray,
    S_i: np.ndarray,
    z: np.ndarray,
    *,
    dz: float | None = None,
    **kwargs,
) -> float:
    """Integrate H(z) over the column (J m^-2).

    ``dz = None`` (the default) applies the trapezoidal rule over the
    node positions ``z`` -- the right quadrature for the node-centred
    finite-difference grid of ``column_thermo_freeze_coupled``.

    Passing an explicit ``dz`` instead applies the midpoint rule
    ``sum(H) * dz``, which is the quadrature consistent with a
    cell-centred finite-volume grid: there each ``H_i`` is the average
    over a control volume of thickness ``dz``, and the trapezoidal rule
    would silently drop the two half-cells at the domain faces.  The FVM
    solver's budget diagnostics use this form.
    """
    H = enthalpy_density(T, S_i, **kwargs)
    if dz is not None:
        return float(np.sum(H) * dz)
    return float(np.trapezoid(H, z))
