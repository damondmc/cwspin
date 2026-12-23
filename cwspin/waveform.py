"""Phase and amplitude model for a continuous wave whose spin glitches and wanders.

With dt = t - tref, the phase is

    phi(dt) = 2 pi [ f0 dt + f1dot dt^2/2 + f2dot dt^3/6 + f3dot dt^4/24 + f4dot dt^5/120 ]

plus the phase of each glitch (cwspin.glitch) and of the spin wandering (cwspin.wandering). The amplitude is the
constant h0 plus the transient strain of each glitch.
"""

import math
from collections.abc import Callable, Sequence

import numpy as np

from cwspin.glitch import PhysicalGlitch, physical_glitch
from cwspin.params import Signal
from cwspin.wandering import FrequencyWalk, draw_walk

Waveform = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]

# drawn beyond the start of the last SFT, so that the walk covers that SFT, seconds
WALK_MARGIN = 86400.0


def make_waveform(sig: Signal, glitches: Sequence[PhysicalGlitch], walk: FrequencyWalk | None = None) -> Waveform:
    """Return wf(dt) -> (phase, a_plus, a_cross), vectorised over an array of dt."""

    def wf(dt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """dt must be sorted ascending; glitch terms are applied to the slice after each epoch."""
        dt = np.atleast_1d(np.asarray(dt, dtype=float))
        dphi = (
            sig.f0 * dt
            + sig.f1dot * dt**2 / 2.0
            + sig.f2dot * dt**3 / 6.0
            + sig.f3dot * dt**4 / 24.0
            + sig.f4dot * dt**5 / 120.0
        )
        amplitude = np.full_like(dt, sig.h0)
        for glitch in glitches:
            k = int(np.searchsorted(dt, glitch.t, side="right"))
            d = dt[k:] - glitch.t
            decay = np.exp(-d / glitch.tau)
            dphi[k:] += (
                glitch.df_permanent * d
                + glitch.df_transient * glitch.tau * (1.0 - decay)
                + glitch.df1dot_permanent * d**2 / 2.0
            )
            amplitude[k:] += glitch.h0_transient * np.sqrt(decay)
        phase = 2.0 * math.pi * dphi
        if walk is not None:
            phase += 2.0 * math.pi * walk.cycles(dt)
        ap = amplitude * (1.0 + sig.cosi**2) / 2.0
        ax = amplitude * sig.cosi
        return phase, ap, ax

    return wf


def signal_waveform(
    sig: Signal,
    distance_kpc: float,
    moment_of_inertia: float,
    tstart: float,
    Tobs: float,
    tref: float,
) -> tuple[Waveform, list[PhysicalGlitch], FrequencyWalk | None]:
    """Build the waveform for a sampled signal. Also returns the physical glitches and the walk (None without
    wandering), needed for the SFT band."""
    glitches = [
        physical_glitch(glitch, sig.f0, sig.f1dot, distance_kpc, moment_of_inertia, tstart, Tobs, tref)
        for glitch in sig.glitches
    ]
    walk = None if sig.wandering is None else draw_walk(sig.wandering, tstart, Tobs + WALK_MARGIN, tref)
    return make_waveform(sig, glitches, walk), glitches, walk
