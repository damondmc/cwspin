"""Glitch model after Yim & Jones (2020), "Transient gravitational waves from pulsar post-glitch recoveries",
MNRAS 498, 3138, doi:10.1093/mnras/staa2534, arXiv:2007.05893

Each glitch at epoch tg adds, for d = dt - tg > 0 (their eq. 1 integrated, with f = 2 nu),

    phi += 2 pi [ df_permanent d + df_transient tau (1 - exp(-d/tau)) + df1dot_permanent d^2/2 ]

and the transient-mountain strain:

    h0_transient(d) = sqrt( (5/2) (G/c^3) (I/d_src^2) healing_factor (dnu/nu) / tau ) exp(-d / (2 tau))
"""

import math
from dataclasses import dataclass
from typing import Any

import lal as _lal

from cwspin.params import Glitch

lal: Any = _lal


@dataclass(frozen=True)
class PhysicalGlitch:
    t: float  # glitch epoch relative to tref, seconds
    df_permanent: float  # permanent frequency jump, Hz
    df_transient: float  # transient frequency jump, Hz
    df1dot_permanent: float  # permanent spindown jump, Hz/s
    tau: float  # seconds
    h0_transient: float  # peak transient-mountain strain, Yim & Jones (2020) eq. 13 at d = 0


def physical_glitch(
    glitch: Glitch,
    f0: float,
    f1dot: float,
    distance_kpc: float,
    moment_of_inertia: float,
    tstart: float,
    Tobs: float,
    tref: float,
) -> PhysicalGlitch:
    """Convert relative glitch parameters to Hz, Hz/s, seconds after tref and strain."""
    dnu = glitch.dnu_nu * f0
    dist = distance_kpc * 1e3 * lal.PC_SI
    h0_transient = math.sqrt(
        2.5 * lal.G_SI / lal.C_SI**3 * moment_of_inertia / dist**2 * glitch.healing_factor * glitch.dnu_nu / glitch.tau
    )
    return PhysicalGlitch(
        t=tstart + glitch.tglitch * Tobs - tref,
        df_permanent=(1.0 - glitch.healing_factor) * dnu,
        df_transient=glitch.healing_factor * dnu,
        df1dot_permanent=glitch.dnu1_nu1 * f1dot,
        tau=glitch.tau,
        h0_transient=h0_transient,
    )
