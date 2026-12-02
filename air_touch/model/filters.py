"""Adaptive 3D signal smoothing filters (One-Euro Filter).

Why One-Euro Filter?
Stereo depth maps have millimeter-scale jitter when a hand is held still,
but a heavy low-pass filter introduces noticeable lag during fast gestures.
The One-Euro filter dynamically raises its cutoff frequency when speed
increases — giving rock-steady hovering AND snappy air-drawing.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple


class OneEuroFilter:
    """1D One-Euro low-pass filter (Casiez et al., CHI 2012)."""

    def __init__(
        self,
        min_cutoff: float = 1.4,
        beta: float = 0.03,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, value: float, timestamp: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = value
            self._dx_prev = 0.0
            self._t_prev = timestamp
            return value

        dt = timestamp - self._t_prev
        if dt <= 1e-5:
            return self._x_prev

        # Estimate derivative and smooth it
        dx = (value - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        # Adaptive cutoff frequency based on speed
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * value + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = timestamp
        return x_hat


class Filter3D:
    """Independent One-Euro filters for normalized (x, y) and depth z (meters)."""

    def __init__(
        self,
        xy_min_cutoff: float = 1.8,
        xy_beta: float = 0.8,
        z_min_cutoff: float = 1.2,
        z_beta: float = 0.35,
    ) -> None:
        self._fx = OneEuroFilter(min_cutoff=xy_min_cutoff, beta=xy_beta)
        self._fy = OneEuroFilter(min_cutoff=xy_min_cutoff, beta=xy_beta)
        self._fz = OneEuroFilter(min_cutoff=z_min_cutoff, beta=z_beta)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._fz.reset()

    def filter(
        self, x: float, y: float, z: float, timestamp: float
    ) -> Tuple[float, float, float]:
        return (
            self._fx.filter(x, timestamp),
            self._fy.filter(y, timestamp),
            self._fz.filter(z, timestamp),
        )
