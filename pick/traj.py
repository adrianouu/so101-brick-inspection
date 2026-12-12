"""Blended joint-space trajectories: one continuous motion through a list of waypoints, stopping only at the end.

Path: shape-preserving cubic (PCHIP) per joint through every waypoint, parameterised by s = nominal time (each segment
spans its nominal duration, so at ds/dt = 1 a segment runs at its cruise speed). PCHIP never overshoots between
waypoints (a joint that reverses direction at a waypoint has zero velocity there) and gives the classic via-point
velocities (harmonic mean of the neighbouring segment speeds), so the arm passes through waypoints without stopping.

Timing: ds/dt <= 1 (cruise speed of each segment), joint speed <= vmax, joint acceleration <= amax (forward / backward
pass along the path, zero speed at both ends), then a short box filter on the speed (jerk limiting).
"""
import numpy as np
from scipy.interpolate import PchipInterpolator


def _acc_bounds(p1, p2, u, amax):
    """Range of path acceleration s'' keeping every joint acceleration p1 s'' + p2 u within +-amax."""
    m = np.abs(p1) > 1e-9
    if not m.any():
        return 1e3, -1e3
    a = (amax[m] - p2[m] * u) / p1[m]
    b = (-amax[m] - p2[m] * u) / p1[m]
    hi, lo = np.minimum(np.maximum(a, b), 1e3).min(), np.maximum(np.minimum(a, b), -1e3).max()
    return max(hi, 0.0), min(lo, 0.0)


def blend(W, T, vmax, amax, dt=.02, smooth_s=.1, grid=.01):
    """W (n, d) waypoints (W[0] = current command), T (n-1,) nominal segment durations, vmax / amax (d,) limits.

    Returns (traj (m, d) samples at dt after the start, knot (n,) sample index at which each waypoint is reached)."""
    W = np.asarray(W, float)
    T = np.maximum(np.asarray(T, float), .05)
    vmax, amax = np.asarray(vmax, float), np.asarray(amax, float)
    sk = np.r_[0, np.cumsum(T)]
    P = PchipInterpolator(sk, W, axis=0)
    d1, d2 = P.derivative(1), P.derivative(2)
    s = np.unique(np.concatenate([np.linspace(a, b, max(int(np.ceil((b - a) / grid)), 4) + 1)
                                  for a, b in zip(sk[:-1], sk[1:])]))
    p1, p2 = d1(s), d2(s)
    with np.errstate(divide="ignore"):
        cap_v = np.where(np.abs(p1) > 1e-9, (vmax / np.abs(p1)) ** 2, np.inf).min(axis=1)
        cap_a = np.where(np.abs(p2) > 1e-9, amax / np.abs(p2), np.inf).min(axis=1)
    u = np.minimum(1.0, np.minimum(cap_v, cap_a))          # u = (ds/dt)^2
    u[0] = u[-1] = 0.0
    for k in range(len(s) - 1):                             # forward: accelerate as allowed
        hi, _ = _acc_bounds(p1[k], p2[k], u[k], amax)
        u[k + 1] = min(u[k + 1], u[k] + 2 * hi * (s[k + 1] - s[k]))
    for k in range(len(s) - 1, 0, -1):                      # backward: brake in time
        _, lo = _acc_bounds(p1[k], p2[k], u[k], amax)
        u[k - 1] = min(u[k - 1], u[k] - 2 * lo * (s[k] - s[k - 1]))
    v = np.sqrt(np.maximum(u, 0))
    t = np.r_[0, np.cumsum(2 * np.diff(s) / np.maximum(v[:-1] + v[1:], 1e-6))]
    n = max(int(np.ceil(t[-1] / dt)), 1)
    ss = np.interp(np.linspace(0, t[-1], n + 1), t, s)
    m = max(int(round(smooth_s / dt)), 1)
    if m > 1:                                               # box filter on the speed: limits jerk, keeps the length
        ds = np.convolve(np.diff(ss), np.ones(m) / m)
        ss = np.r_[0, np.cumsum(ds)]
        ss[-1] = sk[-1]
    ss = np.minimum(ss[1:], sk[-1])
    knot = np.minimum(np.searchsorted(ss, sk - 1e-9), len(ss) - 1)
    knot[0] = 0
    return P(ss), knot
