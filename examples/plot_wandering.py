"""Generate one wandering signal in H1 and plot its walk, the phase it adds and the SFT power."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cwspin import SFTGenerator, Signal, Wandering, draw_walk, frequency_band, make_waveform

DAY = 86400.0
DIR = Path(__file__).resolve().parent
plt.style.use(DIR / "cwspin.mplstyle")

wandering = Wandering(gamma=1e-16, sigma=1e-9, t_step=3600.0, seed=1)
signal = Signal(
    idx=0,
    h0=1e-25,
    f0=100.0,
    f1dot=-1e-9,
    phi0=0.0,
    psi=0.785,
    cosi=1.0,
    alpha=6.124,
    delta=1.026,
    wandering=wandering,
)

tref = 1372426000.0
Tsft = 1800.0
timestamps = tref + 4 * Tsft * np.arange(1200)
tend = timestamps[-1] + Tsft

walk = draw_walk(wandering, timestamps[0], tend - timestamps[0], tref)
waveform = make_waveform(signal, [], walk)
fmin, fmax = frequency_band(signal, [], walk, timestamps[0], tend, tref)
generator = SFTGenerator(signal, waveform, "H1", tref, timestamps[0], tend, 5.0, Tsft, fmin, fmax, "tukey", 0.001)
sfts = generator.sft_vector(timestamps, sqrtSX=1e-24, rng=np.random.default_rng(0))

dt = timestamps - tref
n_days = dt / DAY
power = np.array([np.abs(sfts.data[idx].data.data) for idx in range(sfts.length)])
sft_freq = fmin + np.arange(power.shape[1]) / Tsft
is_shown = np.abs(sft_freq - signal.f0) < 0.06

fig, (ax_walk, ax_phase, ax_spectrogram) = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
ax_walk.plot(n_days, walk.frequency(dt))
ax_walk.set_ylabel(r"$\delta f(t)\ [\mathrm{Hz}]$")
ax_walk.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
ax_walk.set_title(r"Frequency walk")
ax_phase.plot(n_days, walk.cycles(dt))
ax_phase.set_ylabel(r"$\int \delta f\, dt\ [\mathrm{cycles}]$")
ax_phase.set_title(r"Phase added by the walk")
image = ax_spectrogram.pcolormesh(n_days, sft_freq[is_shown], power[:, is_shown].T, shading="nearest", cmap="viridis")
ax_spectrogram.set_ylabel(r"$f\ [\mathrm{Hz}]$")
ax_spectrogram.ticklabel_format(axis="y", useOffset=False)
ax_spectrogram.set_title(r"H1 SFT amplitude $|\tilde{h}(f)|$")
fig.colorbar(image, cax=ax_spectrogram.inset_axes((1.02, 0.0, 0.02, 1.0)), label=r"$|\tilde{h}|$")
for ax in (ax_walk, ax_phase, ax_spectrogram):
    ax.tick_params(labelbottom=True)
    ax.set_xlim(n_days[0], n_days[-1])
    ax.set_xlabel(r"$t - t_{\mathrm{start}}\ [\mathrm{days}]$")
for ax in (ax_walk, ax_phase):
    ax.grid(True, alpha=0.3)

fig.tight_layout()
output = DIR / "wandering.png"
fig.savefig(output)
print(f"wrote {output}")
