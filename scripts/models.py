"""Capacity fade models and forecasters for Tasks 4 and 5 (k = cycles since cycle 2)."""

from __future__ import annotations

import numpy as np

from common import fit_curve


def m_exponential(x, a, b):
    return a * np.exp(-b * x)


def _p0(x, y):
    q0 = float(y[0])
    s = max(float(y[0] - y[-1]) / max(float(x[-1] - x[0]), 1.0), 1e-4)
    span = max(float(x[-1]), 1.0)
    return q0, s, span


FADE_MODELS = {
    # name: (function, family, p0, bounds)
    "exponential": (m_exponential, "empirical",
                    lambda x, y: [[_p0(x, y)[0], _p0(x, y)[1] / _p0(x, y)[0]]], ([0, -0.5], [5, 0.5])),
}


def fit_fade_model(name: str, x, y):
    f, _, p0f, bounds = FADE_MODELS[name]
    x, y = np.asarray(x, float), np.asarray(y, float)
    popt, pcov, sse = fit_curve(f, x, y, p0f(x, y), bounds)
    return popt, sse


# Q = Q0 (1 - B exp(alpha C) Ah^z), Wang et al. 2011 without the temperature term
def fit_joint_throughput(datasets: list[tuple[np.ndarray, np.ndarray, float]]):
    """datasets: list of (Ah, Q, C-rate)"""
    from scipy.optimize import least_squares
    n = len(datasets)

    def unpack(p):
        return p[:n], p[n], p[n + 1], p[n + 2]

    def resid(p):
        q0s, lnB, alpha, z = unpack(p)
        out = []
        for (ah, q, c), q0 in zip(datasets, q0s):
            out.append(q0 * (1 - np.exp(lnB + alpha * c) * np.power(ah, z)) - q)
        return np.concatenate(out)

    best = None
    for lnB0 in (-8, -6, -4):
        for z0 in (0.5, 0.8, 1.1):
            p0 = np.r_[[d[1][0] for d in datasets], lnB0, 0.5, z0]
            s = least_squares(resid, p0, bounds=(np.r_[[0] * n, -30, -5, 0.1], np.r_[[5] * n, 5, 5, 2.5]))
            if best is None or s.cost < best.cost:
                best = s
    q0s, lnB, alpha, z = unpack(best.x)
    preds = [q0 * (1 - np.exp(lnB + alpha * c) * np.power(ah, z)) for (ah, _, c), q0 in zip(datasets, q0s)]
    return {"Q0": list(q0s), "B": float(np.exp(lnB)), "alpha_per_C": float(alpha), "z": float(z)}, preds


class CutoffWindow:
    """Capacity between fixed voltage limits when the overpotential grows by d_eta."""

    def __init__(self, q_ch, v_ch, q_dis, v_dis, v_max=4.2, v_min=3.0):
        self.v_max, self.v_min = v_max, v_min
        q_end = min(q_ch[-1], q_dis[-1])
        self.x = np.linspace(0.0, q_end, 800)
        self.v_ch = np.maximum.accumulate(np.interp(self.x, q_ch, v_ch))
        self.v_dis = np.maximum.accumulate(np.interp(q_dis[-1] - self.x, q_dis, v_dis))
        self.pseudo_ocv = 0.5 * (self.v_ch + self.v_dis)

    def capacity(self, d_eta):
        d = np.atleast_1d(np.asarray(d_eta, float))
        x_hi = np.interp(self.v_max - d, self.v_ch, self.x)
        x_lo = np.interp(self.v_min + d, self.v_dis, self.x)
        return np.maximum(x_hi - x_lo, 0.0)

    def window_from_relaxed(self, v_relax_ch, v_relax_dis):
        ocv = np.maximum.accumulate(self.pseudo_ocv)
        return np.interp(v_relax_ch, ocv, self.x) - np.interp(v_relax_dis, ocv, self.x)


def _power(x, a, z):
    return a * np.power(np.maximum(x, 0), z)


def _offset_power(x, l0, c, w):
    return l0 + c * np.power(np.maximum(x, 0), w)


def _throughput_q(ah, q0, b, z):
    return q0 * (1 - b * np.power(np.maximum(ah, 0), z))


def ah_per_cycle_ratio(ah, q) -> float:
    ah, q = np.asarray(ah, float), np.asarray(q, float)
    return float(np.median(np.diff(ah) / q[1:])) if len(ah) > 2 else 2.0


def fit_physics_hybrid(window: CutoffWindow, ah, q, d_eta):
    """d_eta = a Ah^z, loss = l0 + c Ah^w, Q = window capacity(d_eta) - loss"""
    ah, q, d_eta = map(lambda a: np.asarray(a, float), (ah, q, d_eta))
    pe, _, _ = fit_curve(_power, ah, d_eta, [[1e-3, 0.8], [1e-2, 0.5], [1e-4, 1.3]], ([0, 0.05], [1, 2]))
    loss = window.capacity(d_eta) - q
    pl, _, _ = fit_curve(_offset_power, ah, loss, [[0, 1e-3, 1.0], [0, 1e-2, 0.7], [0, 1e-4, 1.4]],
                         ([-0.2, 0, 0.2], [0.2, 2, 2.5]))
    return pe, pl


def physics_hybrid_capacity(window: CutoffWindow, pe, pl, ah):
    ah = np.asarray(ah, float)
    return window.capacity(_power(ah, *pe)) - _offset_power(ah, *pl)


def roll_forward(q_of_ah, ah0: float, q0: float, n_steps: int, ratio: float) -> np.ndarray:
    """Every cycle adds ratio * Q to the throughput, so the fade per cycle slows down."""
    out = np.empty(n_steps)
    ah, q = ah0, q0
    for i in range(n_steps):
        ah = ah + ratio * max(q, 0.0)
        q = max(float(np.atleast_1d(q_of_ah(ah))[0]), 0.0)
        out[i] = q
    return out


def forecast_curve(name, k_tr, q_tr, k_fut, n_draws=200, seed=0):
    f = FADE_MODELS[name][0]
    popt, _ = fit_fade_model(name, k_tr, q_tr)
    if popt is None:
        return np.full(len(k_fut), np.nan), np.full((1, len(k_fut)), np.nan)
    fit = f(np.asarray(k_tr, float), *popt)
    res = np.asarray(q_tr) - fit
    rng = np.random.default_rng(seed)
    bounds = FADE_MODELS[name][3]
    draws = []
    from scipy.optimize import curve_fit
    for _ in range(n_draws):
        yb = fit + rng.choice(res, size=len(res), replace=True)
        try:
            pb, _ = curve_fit(f, k_tr, yb, p0=popt, bounds=bounds, maxfev=5000)
            draws.append(f(np.asarray(k_fut, float), *pb) + rng.choice(res, size=len(k_fut)))
        except Exception:
            continue
    mean = f(np.asarray(k_fut, float), *popt)
    return mean, np.asarray(draws) if draws else mean[None]


def forecast_throughput(ah_tr, q_tr, n_future, n_draws=200, seed=0):
    from scipy.optimize import curve_fit
    ah_tr, q_tr = np.asarray(ah_tr, float), np.asarray(q_tr, float)
    p0s = [[q_tr[0], 3e-3, 0.9], [q_tr[0], 1e-2, 0.7], [q_tr[0], 5e-4, 1.2]]
    bounds = ([0, 0, 0.1], [5, 1, 2.5])
    popt, _, _ = fit_curve(_throughput_q, ah_tr, q_tr, p0s, bounds)
    ratio = ah_per_cycle_ratio(ah_tr, q_tr)
    mean = roll_forward(lambda a: _throughput_q(a, *popt), ah_tr[-1], q_tr[-1], n_future, ratio)
    fit = _throughput_q(ah_tr, *popt)
    res = q_tr - fit
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        try:
            pb, _ = curve_fit(_throughput_q, ah_tr, fit + rng.choice(res, len(res)), p0=popt, bounds=bounds,
                              maxfev=5000)
            draws.append(roll_forward(lambda a: _throughput_q(a, *pb), ah_tr[-1], q_tr[-1], n_future, ratio)
                         + rng.choice(res, n_future))
        except Exception:
            continue
    return mean, (np.asarray(draws) if draws else mean[None]), popt


def forecast_physics(window: CutoffWindow, ah_tr, q_tr, d_eta_tr, n_future, n_draws=200, seed=0):
    from scipy.optimize import curve_fit
    ah_tr, q_tr, d_eta_tr = (np.asarray(a, float) for a in (ah_tr, q_tr, d_eta_tr))
    pe, pl = fit_physics_hybrid(window, ah_tr, q_tr, d_eta_tr)
    ratio = ah_per_cycle_ratio(ah_tr, q_tr)
    mean = roll_forward(lambda a: physics_hybrid_capacity(window, pe, pl, a), ah_tr[-1], q_tr[-1],
                        n_future, ratio)
    rng = np.random.default_rng(seed)
    fit_eta = _power(ah_tr, *pe)
    r_eta = d_eta_tr - fit_eta
    loss = window.capacity(d_eta_tr) - q_tr
    fit_loss = _offset_power(ah_tr, *pl)
    r_loss = loss - fit_loss
    r_q = q_tr - physics_hybrid_capacity(window, pe, pl, ah_tr)
    draws = []
    for _ in range(n_draws):
        try:
            pe_b, _ = curve_fit(_power, ah_tr, fit_eta + rng.choice(r_eta, len(r_eta)), p0=pe,
                                bounds=([0, 0.05], [1, 2]), maxfev=5000)
            pl_b, _ = curve_fit(_offset_power, ah_tr, fit_loss + rng.choice(r_loss, len(r_loss)), p0=pl,
                                bounds=([-0.2, 0, 0.2], [0.2, 2, 2.5]), maxfev=5000)
            traj = roll_forward(lambda a: physics_hybrid_capacity(window, pe_b, pl_b, a), ah_tr[-1],
                                q_tr[-1], n_future, ratio)
            draws.append(traj + rng.choice(r_q, n_future))
        except Exception:
            continue
    return mean, (np.asarray(draws) if draws else mean[None]), (pe, pl)
