import math

import numpy as np
import pytest

from cwspin import (
    FrequencyWalk,
    SFTGenerator,
    Signal,
    Wandering,
    draw_walk,
    frequency_band,
    signal_waveform,
)

from .conftest import DISTANCE_KPC, MOMENT_OF_INERTIA, TREF, TSFT

DAY = 86400.0
TOBS = 100 * DAY


def test_cycles_by_hand() -> None:
    walk = FrequencyWalk(times=np.array([0.0, 10.0, 20.0]), df=np.array([1.0, 3.0, -1.0]))
    # constant outside the nodes, trapezoids inside
    assert np.allclose(walk.cycles(np.array([-5.0, 0.0, 5.0, 10.0, 20.0, 23.0])), [-5.0, 0.0, 7.5, 20.0, 30.0, 27.0])


def test_walk_starts_at_zero_and_covers_data() -> None:
    tstart = TREF - 30 * DAY
    walk = draw_walk(Wandering(gamma=1e-7, sigma=1e-9, t_step=0.7 * DAY, seed=1), tstart, TOBS, TREF)
    assert walk.df[0] == 0.0
    assert walk.times[0] == tstart - TREF
    assert walk.times[-1] >= tstart + TOBS - TREF


@pytest.mark.parametrize("t_step", [2 * DAY, 50 * DAY])  # shorter and longer than 1 / gamma
@pytest.mark.parametrize("gamma", [1e-16, 1e-6])  # Wiener process, stationary process
def test_variance_follows_ornstein_uhlenbeck(gamma: float, t_step: float) -> None:
    sigma, n_walks = 1e-9, 4000
    walks = [
        draw_walk(Wandering(gamma=gamma, sigma=sigma, t_step=t_step, seed=seed), 0.0, TOBS, 0.0)
        for seed in range(n_walks)
    ]
    variance = np.var([walk.df for walk in walks], axis=0)[1:]
    expected = -(sigma**2) * np.expm1(-2 * gamma * walks[0].times[1:]) / (2 * gamma)
    assert np.allclose(variance, expected, rtol=5 * math.sqrt(2 / n_walks), atol=0)


def test_walk_forgets_its_past_at_rate_gamma() -> None:
    gamma, t_step = 1e-6, 2 * DAY
    walk = draw_walk(Wandering(gamma=gamma, sigma=1e-9, t_step=t_step, seed=0), 0.0, 40000 * DAY, 0.0)
    correlation = np.corrcoef(walk.df[1:], walk.df[:-1])[0, 1]
    assert correlation == pytest.approx(math.exp(-gamma * t_step), abs=0.02)


def test_walk_starts_with_the_data(signal: Signal) -> None:
    signal.wandering = Wandering(gamma=1e-7, sigma=1e-9, t_step=DAY, seed=0)
    walk = signal_waveform(signal, DISTANCE_KPC, MOMENT_OF_INERTIA, TREF + 1e6, TOBS, TREF)[2]
    assert walk is not None
    assert walk.times[0] == 1e6


def test_walk_adds_to_a_glitching_signal(signal: Signal) -> None:
    wandering = Wandering(gamma=1e-7, sigma=5e-9, t_step=DAY, seed=4)
    both = signal.model_copy(update={"wandering": wandering})
    source = (DISTANCE_KPC, MOMENT_OF_INERTIA, TREF, TOBS, TREF)
    waveform, _, walk = signal_waveform(both, *source)
    glitch_waveform, _, no_walk = signal_waveform(signal, *source)
    assert walk is not None and no_walk is None
    dt = np.linspace(0.0, TOBS, 200001)
    phase, a_plus, a_cross = waveform(dt)
    glitch_phase, glitch_plus, glitch_cross = glitch_waveform(dt)
    df = np.diff(phase - glitch_phase) / np.diff(dt) / (2 * math.pi)
    # the phase reaches 5e9 rad, so its round-off is 1e-6 rad
    assert np.allclose(df, walk.frequency((dt[1:] + dt[:-1]) / 2), rtol=0, atol=3e-8)
    assert np.array_equal(a_plus, glitch_plus) and np.array_equal(a_cross, glitch_cross)


def test_sfts_follow_the_walk(signal: Signal) -> None:
    signal.glitches = []
    signal.wandering = Wandering(gamma=1e-7, sigma=2e-4, t_step=5 * DAY, seed=2)  # hundreds of SFT bins
    timestamps = TREF + DAY * np.arange(0, 100, 4)
    tend = timestamps[-1] + TSFT
    waveform, _, walk = signal_waveform(signal, DISTANCE_KPC, MOMENT_OF_INERTIA, TREF, tend - TREF, TREF)
    assert walk is not None
    fmin, fmax = frequency_band(signal, [], walk, TREF, tend, TREF)
    generator = SFTGenerator(signal, waveform, "H1", TREF, TREF, tend, 5.0, TSFT, fmin, fmax, "tukey", 0.001)
    sfts = generator.sft_vector(timestamps, 0.0, np.random.default_rng(0))
    peaks = [fmin + np.argmax(np.abs(sfts.data[idx].data.data)) / TSFT for idx in range(sfts.length)]
    dt = timestamps + TSFT / 2 - TREF
    expected = signal.f0 + signal.f1dot * dt + walk.frequency(dt)
    # Doppler, the walk's drift over the light travel time and within one SFT
    drift = np.abs(np.diff(walk.df)).max() / (5 * DAY) * (500 + TSFT / 2)
    assert np.allclose(peaks, expected, rtol=0, atol=1.1e-4 * signal.f0 + drift + 2 / TSFT)
