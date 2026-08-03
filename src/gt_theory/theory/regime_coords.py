"""Shared regime-diagram coordinates for the two hero planes.

The two hero regime diagrams of the numerical companion
(``figures/numerical/fig08_regime_placement.py`` and the
scale-sensitivity synthesis ``fig12_regime_sensitivity.py``) place a
column by four numbers computed with a specific, self-consistent set of
characteristic scales:

    Pe_T          = q_c * L / kappa                      (thermal Peclet)
    L_calL        = rho_i * L_f * phi / [(rho c)_eff dT] (latent-heat number)
    Gamma_N_alpha = alpha_w * dT / (beta_w * dp)         (coupling ratio, below)
    N_p           = phi * beta_w * dp                    (storage capacity, below)

What the last two fields actually are.  Scaling the mass equation
(manuscript eq. ``dim_groups_mass``) gives the thermal-expansion source
the prefactor ``Gamma * N_alpha`` and the pressure storage the prefactor
``N_p = S_s mu L^2 / (K_0 tau)``, so the physically meaningful coupling
criterion is their *ratio*

    Gamma * N_alpha / N_p = alpha_w * dT * phi * S_w / (dp * S_s),

which in the rigid-skeleton limit ``S_s = phi * S_w * beta_w`` reduces
exactly to ``alpha_w * dT / (beta_w * dp)`` -- the manuscript's
``Gamma``.  The field ``Gamma_N_alpha`` holds that coefficient *ratio*,
evaluated in that limit, so the one and only coupling boundary on this
plane is the horizontal line ``Gamma_N_alpha = 1``.

The field ``N_p`` holds ``phi * beta_w * dp``, which equals ``S_s * dp``
in the same rigid-skeleton limit: the dimensionless storage capacity of
the column.  It is **not** the manuscript's
``N_p = S_s mu L^2 / (K_0 tau)`` and carries no boundary of its own --
it only spreads the archetypes along the abscissa.  It is likewise not
the ``N_p = S_s * dp / phi`` of the legacy empirical-track
:mod:`gt_theory.theory.dimless`.  Mixing any of these silently moves
every marker, so both the case-study driver and the sensitivity sweep
import this one helper to guarantee they draw on identical math.

All inputs broadcast, so the helper is called once per case in the
driver and vectorised over a Monte-Carlo cloud in the sweep.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gt_theory.diagnostics.regime import latent_heat_regime_l
from gt_theory.theory.dimless import (
    ALPHA_WATER,
    BETA_WATER,
    L_FUSION,
    RHO_C_EFF_DEFAULT,
    RHO_ICE,
)


@dataclass(frozen=True)
class RegimeCoords:
    """The four regime-diagram coordinates (figure convention)."""

    Pe_T: float | np.ndarray
    L_calL: float | np.ndarray
    Gamma_N_alpha: float | np.ndarray
    N_p: float | np.ndarray


def compute_regime_coords(
    *,
    L_m,
    q_c_m_s,
    kappa_m2_s,
    porosity,
    delta_T_K,
    delta_p_Pa,
    rho_c_eff=RHO_C_EFF_DEFAULT,
    alpha_w=ALPHA_WATER,
    beta_w=BETA_WATER,
    rho_i=RHO_ICE,
    L_f=L_FUSION,
) -> RegimeCoords:
    """Regime-diagram coordinates for the two hero planes.

    Uses the exact figure convention (see module docstring).  Every
    argument may be a scalar or a NumPy array; standard broadcasting
    applies, so the same call serves the per-case driver and the
    vectorised Monte-Carlo sweep.
    """
    L_m = np.asarray(L_m, dtype=float)
    q_c = np.asarray(q_c_m_s, dtype=float)
    kappa = np.asarray(kappa_m2_s, dtype=float)
    phi = np.asarray(porosity, dtype=float)
    dT = np.asarray(delta_T_K, dtype=float)
    dp = np.asarray(delta_p_Pa, dtype=float)

    Pe_T = q_c * L_m / kappa
    # Reuse the diagnostics helper so L matches fig04-fig08 exactly.
    L_calL = latent_heat_regime_l(
        porosity=phi,
        delta_T_K=dT,
        rho_c_eff=rho_c_eff,
        rho_i=rho_i,
        L_f=L_f,
    )
    # Coefficient ratio Gamma*N_alpha/N_p of the dimensionless mass
    # equation, in the rigid-skeleton limit S_s = phi*S_w*beta_w.
    Gamma_N_alpha = (alpha_w * dT) / (beta_w * dp)
    # Storage capacity phi*beta_w*dp = S_s*dp in that same limit -- NOT
    # the manuscript's N_p = S_s*mu*L^2/(K_0*tau).
    N_p = phi * beta_w * dp
    return RegimeCoords(
        Pe_T=Pe_T,
        L_calL=np.asarray(L_calL, dtype=float),
        Gamma_N_alpha=Gamma_N_alpha,
        N_p=N_p,
    )
