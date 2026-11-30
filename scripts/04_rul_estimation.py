"""Task 4 - RUL estimation

80 % of nominal (1.92 Ah) is already below the first full cycle of both cells, so EOL is
80 % of the cycle-2 capacity (70/60/50 % are used too). Predictions are made at cycles 7-40
with fade extrapolation, feature-based ML and LSTM / Transformer.

    python scripts/04_rul_estimation.py
    python scripts/04_rul_estimation.py --no-seq          # without PyTorch
    python scripts/04_rul_estimation.py --time-budget 120 # LSTM/Transformer results are cached, re-run to continue
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (EOL_FRACTION, INK, INK2, MUTED, NOMINAL_CAPACITY_AH, OUT_DIR, REF_CYCLE, SERIES,
                    ensure_dirs, first_crossing, get_logger, load_cells, load_cycles,
                    load_timeseries, save_fig, step_curve, subplots, write_json)
from models import CutoffWindow, forecast_curve, forecast_physics, forecast_throughput

log = get_logger("task4")
OUT = OUT_DIR / "04_rul"
CACHE = OUT / "cache"

THRESHOLDS = [0.8, 0.7, 0.6, 0.5]
PRED_CYCLES = [7, 10, 15, 20, 25, 30, 40]
MAX_CYCLE = 400  # EOL beyond this is censored
SEQ_WINDOW = 5
ALPHA = 0.2  # within +/-20 % of the true RUL

METHODS = {
    "Exponential extrapolation": "(a) fade extrapolation",
    "Throughput semi-empirical": "(a) fade extrapolation",
    "Model-averaged extrapolation": "(a) fade extrapolation",
    "Ridge regression": "(b) feature-based ML",
    "Random forest": "(b) feature-based ML",
    "Gradient boosting": "(b) feature-based ML",
    "GBR correction of exp. extrapolation": "(b) feature-based ML",
    "LSTM": "(c) sequence model",
    "Transformer": "(c) sequence model",
}


def eol_from_traj(cycles: np.ndarray, r: np.ndarray, tau: float) -> float:
    x = first_crossing(cycles, r, tau)
    return MAX_CYCLE if not np.isfinite(x) else x


def eol_samples(hist_cycles, hist_r, fut_cycles, draws_r, tau):
    out = []
    for d in draws_r:
        out.append(eol_from_traj(np.r_[hist_cycles, fut_cycles], np.r_[hist_r, d], tau))
    return np.asarray(out)


def extrapolation_forecasts(cy, window, c_p, n_draws, seed=0):
    h = cy[cy.cycle <= c_p]
    k, q, ah = h.k.to_numpy(float), h.q_discharge_Ah.to_numpy(), h.ah_since_ref.to_numpy()
    d_eta = ((h.v_hysteresis_V - cy.v_hysteresis_V.iloc[0]) / 2).to_numpy()
    fut_cycles = np.arange(c_p + 1, MAX_CYCLE + 1)
    k_fut = fut_cycles - REF_CYCLE
    q_ref = cy.q_discharge_Ah.iloc[0]
    out = {}
    m, d = forecast_curve("exponential", k, q, k_fut, n_draws, seed)
    out["Exponential extrapolation"] = d / q_ref
    m, d, _ = forecast_throughput(ah, q, len(fut_cycles), n_draws, seed)
    out["Throughput semi-empirical"] = d / q_ref
    pooled = [out["Exponential extrapolation"], out["Throughput semi-empirical"]]
    if len(h) >= 8:
        try:
            m, d, _ = forecast_physics(window, ah, q, d_eta, len(fut_cycles), n_draws, seed)
            if np.isfinite(d).all():
                pooled.append(d / q_ref)
        except Exception:
            pass
    out["Model-averaged extrapolation"] = np.vstack(pooled)
    return fut_cycles, out


FEATURES = ["r", "slope5", "slope10", "accel", "slope_ah5", "log_slope5", "ce5", "ee5", "d_eta", "d_eta_slope5",
            "r_dc_growth", "r_dc_slope5", "relax_window", "relax_window_change", "c_rate", "tau", "gap",
            "log_naive_lin", "log_naive_exp"]


def _slope(x, y):
    return float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 else np.nan


def anchor_features(cy: pd.DataFrame, a: int, tau: float, c_rate: float) -> dict:
    h = cy[cy.cycle <= a]
    r = h.retention.to_numpy()
    c = h.cycle.to_numpy(float)
    last5, last10 = slice(-5, None), slice(-10, None)
    s5, s10 = _slope(c[last5], r[last5]), _slope(c[last10], r[last10])
    ls5 = _slope(c[last5], np.log(r[last5]))
    ref = cy.iloc[0]
    d_eta = (h.v_hysteresis_V.to_numpy() - ref.v_hysteresis_V) / 2
    rdc = h.r_dc_discharge_mohm.to_numpy() / ref.r_dc_discharge_mohm - 1
    win = h.v_relax_after_charge_V.to_numpy() - h.v_relax_after_discharge_V.to_numpy()
    gap = r[-1] - tau
    lin = gap / max(-s5, 1e-5)
    expo = np.log(r[-1] / tau) / max(-ls5, 1e-5)
    return {"r": r[-1], "slope5": s5, "slope10": s10, "accel": s5 - s10,
            "slope_ah5": _slope(h.ah_since_ref.to_numpy()[last5], r[last5]), "log_slope5": ls5,
            "ce5": float(np.mean(h.coulombic_efficiency.to_numpy()[last5])),
            "ee5": float(np.mean(h.energy_efficiency.to_numpy()[last5])),
            "d_eta": d_eta[-1], "d_eta_slope5": _slope(c[last5], d_eta[last5]),
            "r_dc_growth": rdc[-1], "r_dc_slope5": _slope(c[last5], rdc[last5]),
            "relax_window": win[-1], "relax_window_change": win[-1] - win[0],
            "c_rate": c_rate, "tau": tau, "gap": gap,
            "log_naive_lin": np.log(min(max(lin, 0.5), 2000)), "log_naive_exp": np.log(min(max(expo, 0.5), 2000))}


def build_samples(cy, c_rate, max_cycle, taus=np.round(np.arange(0.95, 0.24, -0.05), 2)):
    """All (anchor, threshold) pairs with a known RUL up to max_cycle."""
    known = cy[cy.cycle <= max_cycle]
    rows = []
    for tau in taus:
        eol = first_crossing(known.cycle.to_numpy(float), known.retention.to_numpy(), tau)
        if not np.isfinite(eol):
            continue
        for a in known.cycle[(known.cycle >= REF_CYCLE + 4) & (known.cycle < eol)]:
            f = anchor_features(cy, int(a), tau, c_rate)
            f.update({"anchor": int(a), "rul": eol - a})
            rows.append(f)
    return pd.DataFrame(rows)


def ml_models():
    return {
        "Ridge regression": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=-1),
        "Gradient boosting": GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.03,
                                                       subsample=0.8, random_state=0),
        "GBR correction of exp. extrapolation": GradientBoostingRegressor(n_estimators=300, max_depth=2,
                                                                         learning_rate=0.03, subsample=0.8,
                                                                         random_state=0),
    }


def ml_predict(train: pd.DataFrame, query: pd.DataFrame, n_draws: int = 200, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    X, Xq = train[FEATURES].to_numpy(), query[FEATURES].to_numpy()
    y = np.log(train.rul.to_numpy())
    y_corr = y - train.log_naive_exp.to_numpy()
    out = {}
    for name, model in ml_models().items():
        target = y_corr if "correction" in name else y
        model.fit(X, target)
        pred = model.predict(Xq)
        if name == "Random forest":
            per_tree = np.stack([t.predict(Xq) for t in model.estimators_], axis=1)
            idx = rng.integers(0, per_tree.shape[1], n_draws)
            samples = per_tree[:, idx]
        else:
            resid_sd = float(np.std(target - model.predict(X)) * 1.5 + 0.05)  # inflate the in-sample spread
            samples = pred[:, None] + resid_sd * rng.standard_normal((len(pred), n_draws))
        if "correction" in name:
            samples = samples + query.log_naive_exp.to_numpy()[:, None]
        out[name] = np.exp(samples)
    return out


def seq_forecast_cached(kind, cell, cy, others, c_p, recompute, n_models):
    path = CACHE / f"{kind}_{cell.short}_cp{c_p}.npz"
    if path.exists() and not recompute:
        return np.load(path)["draws"]
    from seqmodels import ensemble_forecast
    r_hist = cy[cy.cycle <= c_p].retention.to_numpy()
    fleet = [(o_cy.retention.to_numpy(), o.c_rate) for o, o_cy in others]
    t0 = time.time()
    draws = ensemble_forecast(kind, [(r_hist, cell.c_rate)] + fleet, r_hist, cell.c_rate, MAX_CYCLE - c_p,
                              window=SEQ_WINDOW, n_models=n_models,
                              epochs=200 if kind == "lstm" else 150, seed0=c_p)
    np.savez_compressed(path, draws=draws)
    log.info("    %s %s c_p=%d: %.1f s", kind, cell.short, c_p, time.time() - t0)
    return draws


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Task 4 - RUL estimation")
    p.add_argument("--no-seq", action="store_true")
    p.add_argument("--recompute", action="store_true", help="ignore cached sequence forecasts")
    p.add_argument("--n-draws", type=int, default=200)
    p.add_argument("--time-budget", type=float, default=0,
                   help="stop computing new sequence forecasts after this many seconds (0 = no limit); "
                        "re-run to continue from the cache")
    args = p.parse_args(argv)
    ensure_dirs(OUT, CACHE)
    t_start = time.time()
    cells = load_cells()
    cys = {c.cell_id: load_cycles(c) for c in cells}
    windows = {}
    for c in cells:
        ts = load_timeseries(c)
        windows[c.cell_id] = CutoffWindow(*step_curve(ts, REF_CYCLE, "charge"), *step_curve(ts, REF_CYCLE, "discharge"))

    truth = []
    for c in cells:
        cy = cys[c.cell_id]
        for tau in THRESHOLDS:
            truth.append({"cell": c.short, "tau": tau, "threshold_Ah": tau * cy.q_discharge_Ah.iloc[0],
                          "eol_true": first_crossing(cy.cycle.to_numpy(float), cy.retention.to_numpy(), tau)})
        truth.append({"cell": c.short, "tau": "80% nominal", "threshold_Ah": 0.8 * NOMINAL_CAPACITY_AH,
                      "eol_true": first_crossing(cy.cycle.to_numpy(float), cy.q_discharge_Ah.to_numpy(),
                                                 0.8 * NOMINAL_CAPACITY_AH)})
    truth = pd.DataFrame(truth)
    truth.to_csv(OUT / "eol_ground_truth.csv", index=False)
    log.info("ground truth EOL:\n%s", truth.to_string(index=False))

    rows, dist_rows = [], []
    budget_hit = False
    for c in cells:
        cy = cys[c.cell_id]
        others = [(o, cys[o.cell_id]) for o in cells if o != c]
        fleet_samples = pd.concat([build_samples(o_cy, o.c_rate, 10 ** 6) for o, o_cy in others], ignore_index=True)
        for c_p in PRED_CYCLES:
            open_taus = [t for t in THRESHOLDS
                         if truth[(truth.cell == c.short) & (truth.tau == t)].eol_true.iloc[0] > c_p]
            if not open_taus:
                continue
            hist = cy[cy.cycle <= c_p]
            hc, hr = hist.cycle.to_numpy(float), hist.retention.to_numpy()

            fut, ext = extrapolation_forecasts(cy, windows[c.cell_id], c_p, args.n_draws)
            traj = dict(ext)
            if not args.no_seq:
                for kind, name, nm in (("lstm", "LSTM", 8), ("transformer", "Transformer", 5)):
                    path = CACHE / f"{kind}_{c.short}_cp{c_p}.npz"
                    if args.time_budget and time.time() - t_start > args.time_budget and not path.exists():
                        budget_hit = True
                        continue
                    traj[name] = seq_forecast_cached(kind, c, cy, others, c_p, args.recompute, nm)
            own = build_samples(cy, c.c_rate, c_p)
            train = pd.concat([fleet_samples, own], ignore_index=True)
            query = pd.DataFrame([anchor_features(cy, c_p, t, c.c_rate) for t in open_taus])
            ml = ml_predict(train, query, args.n_draws)

            for ti, tau in enumerate(open_taus):
                eol_true = truth[(truth.cell == c.short) & (truth.tau == tau)].eol_true.iloc[0]
                samples = {name: eol_samples(hc, hr, fut, d, tau) for name, d in traj.items()}
                for name, s in ml.items():
                    samples[name] = c_p + s[ti]
                for name, s in samples.items():
                    s = np.minimum(s, MAX_CYCLE)
                    med = float(np.median(s))
                    rul_true, rul_pred = eol_true - c_p, med - c_p
                    rows.append({"cell": c.short, "tau": tau, "pred_cycle": c_p, "method": name,
                                 "family": METHODS[name], "eol_true": eol_true, "eol_pred": med,
                                 "eol_p05": float(np.percentile(s, 5)), "eol_p95": float(np.percentile(s, 95)),
                                 "rul_true": rul_true, "rul_pred": rul_pred, "abs_err_cycles": abs(med - eol_true),
                                 "rel_err_rul_pct": 100 * abs(rul_pred - rul_true) / rul_true,
                                 "within_alpha": abs(rul_pred - rul_true) <= ALPHA * rul_true,
                                 "in_90pct_interval": np.percentile(s, 5) <= eol_true <= np.percentile(s, 95),
                                 "early": c_p <= 0.5 * eol_true + 1e-9})
                    dist_rows.append(pd.DataFrame({"cell": c.short, "tau": tau, "pred_cycle": c_p, "method": name,
                                                   "eol_sample": s}))
        log.info("%s done (%.0f s)", c.short, time.time() - t_start)

    pred = pd.DataFrame(rows)
    pred.to_csv(OUT / "rul_predictions.csv", index=False)
    dist = pd.concat(dist_rows, ignore_index=True)
    dist.to_csv(OUT / "rul_distribution_samples.csv.gz", index=False, float_format="%.2f")

    summ = (pred.groupby(["family", "method"])
            .agg(n=("abs_err_cycles", "size"), mae_eol_cycles=("abs_err_cycles", "mean"),
                 median_rel_err_rul_pct=("rel_err_rul_pct", "median"), alpha_lambda_acc=("within_alpha", "mean"),
                 coverage_90pct=("in_90pct_interval", "mean")).reset_index())
    early = (pred[pred.early].groupby("method").agg(mae_eol_early=("abs_err_cycles", "mean"),
                                                    alpha_acc_early=("within_alpha", "mean")).reset_index())
    eol80 = (pred[pred.tau == EOL_FRACTION].groupby("method").agg(mae_eol80=("abs_err_cycles", "mean")).reset_index())
    summ = summ.merge(early, on="method", how="left").merge(eol80, on="method", how="left")
    summ = summ.sort_values(["family", "mae_eol_cycles"])
    summ.to_csv(OUT / "rul_method_summary.csv", index=False)
    write_json({"truth": truth.to_dict(orient="records"), "summary": summ.to_dict(orient="records"),
                "sequence_models_incomplete": budget_hit, "runtime_s": round(time.time() - t_start, 1)},
               OUT / "summary.json")
    log.info("\n%s", summ.round(2).to_string(index=False))
    if budget_hit:
        log.warning("time budget reached - some sequence forecasts missing; re-run to continue from the cache")

    plot_error_curves(pred, cells)
    plot_distributions(dist, truth, cells)
    log.info("done in %.0f s", time.time() - t_start)
    return 0


def method_colors(methods):
    return {m: SERIES[i % len(SERIES)] if i < len(SERIES) else MUTED for i, m in enumerate(methods)}


def plot_error_curves(pred, cells):
    methods = [m for m in METHODS if m in set(pred.method)]
    cols = method_colors(methods)
    styles = {"(a) fade extrapolation": "-", "(b) feature-based ML": "--", "(c) sequence model": ":"}
    fig, axes = subplots(2, 2, figsize=(13, 7.6))
    for i, cell in enumerate(cells):
        for j, tau in enumerate([0.8, 0.5]):
            ax = axes[j, i]
            d = pred[(pred.cell == cell.short) & (pred.tau == tau)]
            for m in methods:
                dm = d[d.method == m]
                ax.plot(dm.pred_cycle, dm.eol_pred - dm.eol_true, marker="o", ms=4, lw=1.5, color=cols[m],
                        ls=styles[METHODS[m]], label=m)
            ax.axhline(0, color=INK2, lw=1)
            if len(d):
                et = d.eol_true.iloc[0]
                xs = np.linspace(d.pred_cycle.min(), d.pred_cycle.max(), 50)
                ax.fill_between(xs, -ALPHA * (et - xs), ALPHA * (et - xs), color=MUTED, alpha=0.10, lw=0,
                                label=f"+/-{int(100 * ALPHA)} % of true RUL")
                ax.set(title=f"{cell.label}: EOL at {int(100 * tau)} % (true EOL cycle {et:.0f})",
                       xlabel="Prediction made at cycle", ylabel="Predicted - true EOL (cycles)")
                lim = max(30, min(150, np.nanpercentile(np.abs(d.eol_pred - d.eol_true), 90) * 1.2))
                ax.set_ylim(-lim, lim)
    axes[0, 0].legend(fontsize=7, ncol=2, loc="lower right")
    save_fig(fig, OUT / "fig_4a_early_prediction_error.png")


def plot_distributions(dist, truth, cells):
    cases = []
    for c in cells:
        et = truth[(truth.cell == c.short) & (truth.tau == 0.8)].eol_true.iloc[0]
        cps = sorted(set(dist[(dist.cell == c.short) & (dist.tau == 0.8)].pred_cycle))
        cases.append((c, 0.8, cps[0] if cps else None, et))
        et5 = truth[(truth.cell == c.short) & (truth.tau == 0.5)].eol_true.iloc[0]
        cps5 = sorted(set(dist[(dist.cell == c.short) & (dist.tau == 0.5)].pred_cycle))
        cases.append((c, 0.5, cps5[len(cps5) // 2] if cps5 else None, et5))
    methods = [m for m in METHODS if m in set(dist.method)]
    cols = method_colors(methods)
    fig, axes = subplots(2, 2, figsize=(13, 7.8))
    for ax, (c, tau, cp, et) in zip(axes.T.flat, cases):
        if cp is None:
            ax.axis("off")
            continue
        d = dist[(dist.cell == c.short) & (dist.tau == tau) & (dist.pred_cycle == cp)]
        data = [d[d.method == m].eol_sample.to_numpy() - cp for m in methods]
        pos = np.arange(len(methods))
        try:  # matplotlib >= 3.10
            vp = ax.violinplot(data, positions=pos, orientation="horizontal", widths=0.8, showextrema=False,
                               showmedians=True)
        except TypeError:
            vp = ax.violinplot(data, positions=pos, vert=False, widths=0.8, showextrema=False, showmedians=True)
        for b, m in zip(vp["bodies"], methods):
            b.set_facecolor(cols[m])
            b.set_edgecolor(cols[m])
            b.set_alpha(0.55)
        vp["cmedians"].set_color(INK)
        ax.axvline(et - cp, color=INK, lw=1.6, ls="--")
        ax.annotate(f"true RUL {et - cp:.0f}", (et - cp, len(methods) - 0.4), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, color=INK)
        ax.set_yticks(pos, methods, fontsize=8)
        hi = np.nanpercentile(np.concatenate(data), 97)
        ax.set_xlim(0, max(hi, (et - cp) * 1.6))
        ax.set(title=f"{c.label}: RUL to {int(100 * tau)} % predicted at cycle {cp}", xlabel="Remaining cycles")
        ax.grid(axis="y", visible=False)
    save_fig(fig, OUT / "fig_4b_rul_distributions.png")


if __name__ == "__main__":
    raise SystemExit(main())
