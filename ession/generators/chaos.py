from __future__ import annotations

import numpy as np

from ession.audio import Audio


class LogisticMap:
    """Logistic map: x_{n+1} = r * x_n * (1 - x_n).

    Produces sequences ranging from periodic to chaotic
    depending on the parameter *r* (interesting range
    roughly 2.5 to 4.0).

    Parameters
    ----------
    r:
        Growth rate, above 1 and at most 4. Above 4 the values
        run away to minus infinity, and at 1 or below they die
        away to 0, so both are refused.
    x0:
        Initial value, above 0 and below 1. The one start that
        falls to 0 and stays there at once (0.5 when *r* is 4)
        is refused.
    """

    def __init__(
        self, r: float = 3.9, x0: float = 0.5
    ) -> None:
        if not 1.0 < r <= 4.0:
            raise ValueError(
                f"r must be above 1 and at most 4, got {r}. Above 4 the "
                "values run away to minus infinity; at 1 or below they "
                "die away to 0."
            )
        if not 0.0 < x0 < 1.0:
            raise ValueError(f"x0 must be above 0 and below 1, got {x0}")
        if r * x0 * (1.0 - x0) >= 1.0:
            raise ValueError(
                f"With r={r}, the start x0={x0} goes to 1 and then stays "
                "at 0 for ever. Use another start, such as x0=0.4."
            )
        self.r = r
        self.x0 = x0

    def iterate(self, n: int) -> np.ndarray:
        """Return *n* values of the logistic map."""
        # With r = 4, rounding can turn a value just below 1 into exactly
        # 1, after which every value would be 0. Staying one rounding step
        # below 1 lets the sequence climb away from 0 again, as the exact
        # map does.
        below_one = np.nextafter(1.0, 0.0)
        xs = np.empty(n, dtype=np.float64)
        x = self.x0
        for i in range(n):
            xs[i] = x
            x = min(self.r * x * (1.0 - x), below_one)
        return xs

    def to_audio(
        self,
        n_samples: int,
        sample_rate: int = Audio.DEFAULT_SAMPLE_RATE,
    ) -> Audio:
        """Map the logistic sequence directly to audio.

        Values are rescaled from (0,1) to (-1,+1).
        """
        xs = self.iterate(n_samples)
        samples = xs * 2.0 - 1.0
        return Audio.from_array(samples, sample_rate)

    def to_control(self, n: int) -> np.ndarray:
        """Return raw (0,1) values for use as a control signal."""
        return self.iterate(n)

    def __repr__(self) -> str:
        return f"LogisticMap(r={self.r}, x0={self.x0})"


class LorenzAttractor:
    """Lorenz system integrated via RK4.

    The three state variables (x, y, z) can be mapped
    to audio channels, synthesis parameters, or
    spatial coordinates.

    Parameters
    ----------
    sigma, rho, beta:
        Standard Lorenz parameters.
        Defaults are the classic chaotic values.
    dt:
        Integration time step. When the system is played as
        sound, one step is one sample, so ``dt`` sets the
        pitch: for about ``f`` hertz use
        ``0.75 * f / sample_rate``. A step of
        ``1 / sample_rate`` is far too slow to hear (about
        1.3 Hz), but useful for control signals.
    state:
        Initial (x, y, z). Defaults to (1, 1, 1).
    """

    def __init__(
        self,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8.0 / 3.0,
        dt: float = 0.01,
        state: tuple[float, float, float] = (
            1.0, 1.0, 1.0
        ),
    ) -> None:
        self.sigma = sigma
        self.rho = rho
        self.beta = beta
        self.dt = dt
        self.state = np.array(state, dtype=np.float64)

    def _deriv(self, s: np.ndarray) -> np.ndarray:
        x, y, z = s
        return np.array([
            self.sigma * (y - x),
            x * (self.rho - z) - y,
            x * y - self.beta * z,
        ])

    def _rk4_step(self, s: np.ndarray) -> np.ndarray:
        dt = self.dt
        k1 = self._deriv(s)
        k2 = self._deriv(s + 0.5 * dt * k1)
        k3 = self._deriv(s + 0.5 * dt * k2)
        k4 = self._deriv(s + dt * k3)
        return s + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    def integrate(self, n_steps: int) -> np.ndarray:
        """Return shape ``(n_steps, 3)`` trajectory."""
        traj = np.empty(
            (n_steps, 3), dtype=np.float64
        )
        s = self.state.copy()
        for i in range(n_steps):
            traj[i] = s
            s = self._rk4_step(s)
        self.state = s
        return traj

    def to_audio(
        self,
        duration: float,
        sample_rate: int = Audio.DEFAULT_SAMPLE_RATE,
        axis: int = 0,
    ) -> Audio:
        """Map one axis of the trajectory to mono audio.

        Parameters
        ----------
        duration:
            Length in seconds.
        axis:
            Which Lorenz variable to use (0=x, 1=y, 2=z).
        """
        n = int(duration * sample_rate)
        traj = self.integrate(n)
        samples = traj[:, axis]
        # An empty signal (duration 0) has no peak to divide by.
        mx = np.max(np.abs(samples)) if samples.size else 0.0
        if mx > 0:
            samples = samples / mx
        return Audio.from_array(samples, sample_rate)

    def to_stereo(
        self,
        duration: float,
        sample_rate: int = Audio.DEFAULT_SAMPLE_RATE,
        axes: tuple[int, int] = (0, 1),
    ) -> Audio:
        """Map two axes to stereo audio."""
        n = int(duration * sample_rate)
        traj = self.integrate(n)
        left = traj[:, axes[0]]
        right = traj[:, axes[1]]
        mx = (
            max(np.max(np.abs(left)), np.max(np.abs(right)))
            if left.size
            else 0.0
        )
        if mx > 0:
            left = left / mx
            right = right / mx
        stereo = np.column_stack([left, right])
        return Audio.from_array(stereo, sample_rate)

    def to_control(
        self, n_steps: int
    ) -> np.ndarray:
        """Return normalized (0,1) trajectory for control.

        Returns shape ``(n_steps, 3)``.
        """
        traj = self.integrate(n_steps)
        if n_steps == 0:
            return traj  # nothing to scale
        for i in range(3):
            col = traj[:, i]
            mn, mx = col.min(), col.max()
            span = mx - mn
            if span > 0:
                traj[:, i] = (col - mn) / span
        return traj

    def __repr__(self) -> str:
        return (
            f"LorenzAttractor(sigma={self.sigma}, "
            f"rho={self.rho}, beta={self.beta:.4f})"
        )
