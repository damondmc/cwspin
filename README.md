# cwspin

Simulate continuous gravitational-wave signals from neutron stars whose spin glitches or wanders, or both, and write
them as SFTs, in Gaussian noise or injected into real data.

## Install

```
uv sync
```

## Waveform model

The signal phase at the solar system barycentre, with $\Delta t = t - t_\mathrm{ref}$, is

$$
\begin{aligned}
\phi(\Delta t) ={}& 2\pi \left[ f_0 \Delta t + \tfrac{1}{2} f_1 \Delta t^2 + \tfrac{1}{6} f_2 \Delta t^3 + \tfrac{1}{24} f_3 \Delta t^4 + \tfrac{1}{120} f_4 \Delta t^5 \right] \\
&+ 2\pi \sum_{\mathrm{glitches}} \Theta(t - t_\mathrm{g}) \left[ (1-Q)\,\Delta\nu\,(t - t_\mathrm{g}) + Q\,\Delta\nu\,\tau \left(1 - e^{-(t - t_\mathrm{g})/\tau}\right) + \tfrac{1}{2}\,\Delta\dot\nu\,(t - t_\mathrm{g})^2 \right]
\end{aligned}
$$

The glitch model: each glitch at
$t_\mathrm{g}$ contributes only for $t > t_\mathrm{g}$ and adds to the frequency and spin-down

$$
\delta f(t) = (1-Q)\,\Delta\nu + Q\,\Delta\nu\, e^{-(t - t_\mathrm{g})/\tau} + \Delta\dot\nu\,(t - t_\mathrm{g}), \qquad
\delta\dot f(t) = \Delta\dot\nu - \frac{Q\,\Delta\nu}{\tau}\, e^{-(t - t_\mathrm{g})/\tau}
$$

on top of the spin-down evolution $f_0 + f_1 \Delta t + \tfrac{1}{2} f_2 \Delta t^2 + \dots$ and its derivative, where

| Symbol | Meaning |
|---|---|
| $f_0, f_1, \dots, f_4$ | GW frequency and spin-downs at $t_\mathrm{ref}$, without the glitches and wandering |
| $t_\mathrm{g}$ | glitch epoch, given as a fraction of the observation span |
| $\Delta\nu = (\Delta\nu/\nu)\, f_0$ | total frequency jump at the glitch |
| $Q$ | healing fraction: $Q\,\Delta\nu$ recovers, $(1-Q)\,\Delta\nu$ is permanent |
| $\tau$ | recovery time scale of the transient part, in seconds |
| $\Delta\dot\nu = (\Delta\dot\nu/\dot\nu)\, f_1$ | permanent spin-down jump |

The strain amplitude is the sum of a constant persistent part $h_0$ and, after each glitch, a
transient-mountain part that is phase-aligned with it (Yim & Jones 2020, eq. 13):

$$
h_0(t) = h_0 + \sum_{\mathrm{glitches}} \Theta(t - t_\mathrm{g})\,
\sqrt{\frac{5}{2}\,\frac{G}{c^3}\,\frac{I}{d^2}\,\frac{Q\,(\Delta\nu/\nu)}{\tau}}\; e^{-(t - t_\mathrm{g})/(2\tau)}
$$

where $I$ is the moment of inertia and $d$ the distance. The transient
amplitude is fixed by the glitch parameters, not by $h_0$, and decays on $2\tau$ because the strain goes as the
square root of the excess spin-down.

Reference: Yim & Jones (2020), *Transient gravitational waves from pulsar post-glitch recoveries*, MNRAS 498, 3138,
[doi:10.1093/mnras/staa2534](https://doi.org/10.1093/mnras/staa2534), [arXiv:2007.05893](https://arxiv.org/abs/2007.05893).

### Spin wandering

The phase also gets $2\pi$ times the integral of $\delta f_\mathrm{w}(t)$, an Ornstein-Uhlenbeck process, i.e. a random
walk in frequency that is pulled back to zero (Melatos 2026, eq. 3; Melatos et al. 2021, eqs. 6 to 9):

$$
\frac{d\,\delta f_\mathrm{w}}{dt} = -\gamma\, \delta f_\mathrm{w} + \sigma\, \xi(t), \qquad
\langle \xi(t) \rangle = 0, \qquad \langle \xi(t)\, \xi(t') \rangle = \delta(t - t')
$$

| Symbol | Meaning |
|---|---|
| $\gamma$ | mean reversion rate, in 1/s |
| $\sigma$ | noise strength, in $\mathrm{Hz\,s^{-1/2}}$ |

The walk starts at zero at the first SFT, so its variance after a time $t$ is

$$
\langle \delta f_\mathrm{w}^2 \rangle = \frac{\sigma^2}{2\gamma} \left(1 - e^{-2\gamma t}\right)
$$

i.e. $\sigma^2 t$ for $t \ll 1/\gamma$. It is drawn from this exact distribution every `t_step` and is linear in between,
so `t_step` must be much shorter than $1/\gamma$ for the phase to have the right statistics.
All detectors see the same walk, whose seed is stored with the signal's parameters.

For a star in torque balance whose accretion torque fluctuates by a fraction $\beta$ with autocorrelation time $T$,
eqs. 6, 8 and 12 of Melatos (2026) give

$$
\gamma = \frac{2 c^3 d^2 h_0^2}{G I}, \qquad
\sigma = \frac{2 c^3 d^2 h_0^2}{5 G I}\, \beta f_0 \sqrt{T}
$$

This $\gamma$ is the paper's divided by $I$, and this $\sigma$ is the paper's divided by $\pi I$.

References:
- Melatos (2026), *Spin wandering of an accreting neutron star near torque balance: implications for gravitational wave
  searches*, [arXiv:2609.32164](https://arxiv.org/abs/2609.32164)
- Melatos et al. (2021), *Hidden Markov model tracking of continuous gravitational waves from a neutron star with
  wandering spin. III. Rotational phase tracking*, Phys. Rev. D 104, 042003,
  [arXiv:2107.12822](https://arxiv.org/abs/2107.12822)

## Example

One signal:

```python
from pathlib import Path

import lalpulsar as lp
import numpy as np

from cwspin import Glitch, SFTGenerator, Signal, Wandering, frequency_band, signal_waveform

# One wandering source with one glitch halfway through the data
sig = Signal(
    idx=0,
    h0=1e-25,
    f0=100.0,
    f1dot=-1.06e-8,
    phi0=0.0,
    psi=0.785,
    cosi=1.0,
    alpha=6.124,
    delta=1.026,
    glitches=[Glitch(tglitch=0.5, dnu_nu=1e-6, dnu1_nu1=1e-3, healing_factor=0.7, tau=10 * 86400)],
    wandering=Wandering(gamma=1e-16, sigma=1e-9, t_step=3600, seed=0),  # leave out for none
)

# 1000 SFTs of 1800 s in H1, Gaussian noise
tref = 1372426000.0
Tsft = 1800.0
timestamps = tref + Tsft * np.arange(1000)  # SFT start times
Tobs = timestamps[-1] - timestamps[0]

wf, glitches, walk = signal_waveform(
    sig, distance_kpc=3.4, moment_of_inertia=1e38, tstart=timestamps[0], Tobs=Tobs, tref=tref
)
fmin, fmax = frequency_band(sig, glitches, walk, timestamps[0], timestamps[-1] + Tsft, tref)
gen = SFTGenerator(sig, wf, "H1", tref, timestamps[0], timestamps[-1] + Tsft, 5.0, Tsft, fmin, fmax, "tukey", 0.001)
sfts = gen.sft_vector(timestamps, sqrtSX=1e-24, rng=np.random.default_rng(0))

Path("out").mkdir(exist_ok=True)
spec = lp.SFTFilenameSpec()
spec.path = "out"
spec.window_type = "tukey"
spec.window_param = 0.001
spec.privMisc = "example"
lp.WriteSFTVector2StandardFile(sfts, spec, "example", True)
```

Many signals with randomly drawn parameters, from a config. `h0` and `sigma` are log-uniform in their range, all others
uniform, and a range with equal ends fixes the value:

```
uv run cwspin gen-params config/example.yaml   # sample parameters -> <output.dir>/<output.params_file>
uv run cwspin simulate   config/example.yaml   # write SFTs       -> <output.dir>/<output.sft_label>/
uv run cwspin run        config/example.yaml   # both
```

`n_per_signal: 0` in the config gives signals without glitches, and `sigma: [0.0, 0.0]` signals without wandering.
`simulate` stops if a signal's folder already has SFTs.
