"""Spin wandering as an Ornstein-Uhlenbeck process df in frequency, zero at the start of the data:

    d(df)/dt = -gamma df + sigma xi(t),    <xi(t)> = 0,    <xi(t) xi(t')> = delta(t - t')

after Melatos (2026), arXiv:2609.32164, eq. 3, in the frequency units of Melatos et al. (2021),
Phys. Rev. D 104, 042003, arXiv:2107.12822, eqs. 6 to 9.
"""

import math
from dataclasses import dataclass

import numpy as np

from cwspin.params import Wandering


@dataclass(frozen=True)
class FrequencyWalk:
    """A frequency offset that is linear between nodes and constant outside them.

    Attributes:
        times: Times of the nodes relative to tref, equally spaced [s].
        df: Frequency offset at the nodes [Hz].
    """

    times: np.ndarray
    df: np.ndarray

    def frequency(self, dt: np.ndarray) -> np.ndarray:
        """Frequency offset.

        Args:
            dt: Times relative to tref [s].

        Returns:
            The offset at each time [Hz].
        """
        return np.interp(dt, self.times, self.df)

    def cycles(self, dt: np.ndarray) -> np.ndarray:
        """Phase of the offset, the integral of frequency() from the first node.

        Args:
            dt: Times relative to tref [s].

        Returns:
            The phase at each time [cycles].
        """
        t_step = self.times[1] - self.times[0]
        node_cycles = np.concatenate([[0.0], np.cumsum((self.df[1:] + self.df[:-1]) / 2.0 * t_step)])
        inside = np.clip(dt, self.times[0], self.times[-1])
        idxs = np.clip(((inside - self.times[0]) / t_step).astype(int), 0, len(self.times) - 2)
        since_node = inside - self.times[idxs]
        slope = (self.df[idxs + 1] - self.df[idxs]) / t_step
        cycles = node_cycles[idxs] + self.df[idxs] * since_node + slope * since_node**2 / 2.0
        return cycles + self.frequency(dt) * (dt - inside)


def draw_walk(wandering: Wandering, tstart: float, Tobs: float, tref: float) -> FrequencyWalk:
    """Draw the Ornstein-Uhlenbeck process of a signal, the same one at every call.

    Args:
        wandering: The wandering.
        tstart: Start of the walk, where it is zero [GPS s].
        Tobs: Span the walk covers [s].
        tref: Reference time [GPS s].

    Returns:
        The walk, whose nodes follow the exact distribution of the process for any t_step.
    """
    gamma, sigma, t_step = wandering.gamma, wandering.sigma, wandering.t_step
    n_steps = max(math.ceil(Tobs / t_step), 1)
    rng = np.random.default_rng(wandering.seed)
    kick_std = sigma * math.sqrt(-math.expm1(-2.0 * gamma * t_step) / (2.0 * gamma))
    kicks = kick_std * rng.normal(size=n_steps)
    decay = math.exp(-gamma * t_step)
    df = np.zeros(n_steps + 1)
    for idx, kick in enumerate(kicks):
        df[idx + 1] = decay * df[idx] + kick
    return FrequencyWalk(times=tstart - tref + t_step * np.arange(n_steps + 1), df=df)
