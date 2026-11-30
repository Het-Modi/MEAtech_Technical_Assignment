"""Task 5 - scaling from cell to module and pack

Cell ageing law (capacity + resistance) fitted on both cells, then an 80s4p pack with current
sharing, self-heating, a coolant gradient, self-discharge spread and balancing. Monte Carlo over
random packs, plus an analytic estimate and a runtime benchmark.

    python scripts/05_pack_scaling.py [--n-mc 200]
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm

from common import (EOL_FRACTION, INK, INK2, MUTED, NOMINAL_CAPACITY_AH, OUT_DIR, SERIES, ensure_dirs,
                    first_crossing, get_logger, load_cells, load_cycles, save_fig, subplots, write_json)
from models import fit_joint_throughput

log = get_logger("task5")
OUT = OUT_DIR / "05_scaling"
RG = 8.314


def calibrate_cell_model():
    cells = load_cells()
    data = [(load_cycles(c), c.c_rate) for c in cells]
    cap, _ = fit_joint_throughput([(cy.ah_since_ref.to_numpy(), cy.q_discharge_Ah.to_numpy(), c) for cy, c in data])

    def resid(p):
        lnb, a_r, z_r = p[len(data):]
        out = []
        for (cy, c), r0 in zip(data, p[:len(data)]):
            out.append(r0 * (1 + np.exp(lnb + a_r * c) * cy.ah_since_ref.to_numpy() ** z_r)
                       - cy.r_dc_discharge_mohm.to_numpy())
        return np.concatenate(out)

    p0 = np.r_[[cy.r_dc_discharge_mohm.iloc[:5].mean() for cy, _ in data], -4, 0.2, 0.8]
    s = least_squares(resid, p0, bounds=(np.r_[[1] * len(data), -15, -3, 0.1], np.r_[[200] * len(data), 3, 3, 2]))
    r0s, (lnb, a_r, z_r) = s.x[:len(data)], s.x[len(data):]
    res_rmse = float(np.sqrt(np.mean(s.fun ** 2)))
    i2c = int(np.argmin([abs(c - 2) for _, c in data]))
    return {
        "q0_Ah": float(cap["Q0"][i2c]), "B": cap["B"], "alpha": cap["alpha_per_C"], "z": cap["z"],
        "r0_mohm": float(r0s[i2c]), "beta_R": float(np.exp(lnb)), "alpha_R": float(a_r), "z_R": float(z_r),
        "resistance_fit_rmse_mohm": res_rmse,
        "ea_capacity_J_mol": 30e3, "ea_resistance_J_mol": 20e3, "t_ref_C": 25.0,
        "note": "capacity law: throughput power law with C-rate stress fitted on both cells; resistance law fitted on the 1-s DC resistance; "
                "activation energies are literature-typical assumptions (no temperature data)",
    }


@dataclass(frozen=True)
class PackConfig:
    n_modules: int = 8
    groups_per_module: int = 10
    parallel: int = 4  # 80s4p = 320 cells
    c_rate: float = 2.0
    t_inlet_C: float = 25.0
    dT_path_K: float = 0.0  # inlet -> outlet
    dT_center_K: float = 0.0
    t_noise_K: float = 0.0
    r_th_K_per_W: float = 4.0
    sigma_q0: float = 0.0
    sigma_r0: float = 0.0
    sigma_aging: float = 0.0
    sigma_leak_pct: float = 0.0
    balancing: str = "passive"
    passive_ah_per_cycle: float = 0.03  # 60 mA for 30 min
    active_efficiency: float = 0.85
    aging_scale: float = 1.0  # 1 = as tested
    n_cycles: int = 1500
    step_cycles: int = 1  # ageing update interval

    @property
    def n_groups(self):
        return self.n_modules * self.groups_per_module

    @property
    def n_cells(self):
        return self.n_groups * self.parallel


def arrhenius(t_c, ea, t_ref_c):
    return np.exp(ea / RG * (1.0 / (t_ref_c + 273.15) - 1.0 / (t_c + 273.15)))


def simulate(cfg: PackConfig, cell: dict, n_mc: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    G, P = cfg.n_groups, cfg.parallel
    shape = (n_mc, G, P)
    q0 = cell["q0_Ah"] * (1 + cfg.sigma_q0 * rng.standard_normal(shape))
    r0 = cell["r0_mohm"] / 1000 * (1 + cfg.sigma_r0 * rng.standard_normal(shape))
    m_cap = np.exp(cfg.sigma_aging * rng.standard_normal(shape) - 0.5 * cfg.sigma_aging ** 2)
    m_res = np.exp(cfg.sigma_aging * rng.standard_normal(shape) - 0.5 * cfg.sigma_aging ** 2)
    leak = cfg.sigma_leak_pct / 100 * cell["q0_Ah"] * P * rng.standard_normal((n_mc, G))
    gpos = np.arange(G)
    t_path = cfg.t_inlet_C + cfg.dT_path_K * gpos / max(G - 1, 1)
    within = (gpos % cfg.groups_per_module) / max(cfg.groups_per_module - 1, 1)
    t_cool = t_path + cfg.dT_center_K * (1 - (2 * within - 1) ** 2)
    t_cool = np.broadcast_to(t_cool[None, :, None], shape) + cfg.t_noise_K * rng.standard_normal(shape)

    loss = np.zeros(shape)
    growth = np.zeros(shape)
    offset = np.zeros((n_mc, G))
    i_string = cfg.c_rate * NOMINAL_CAPACITY_AH * P
    hist = {k: [] for k in ("pack_Ah", "cell_mean_Ah", "cell_min_Ah", "t_spread_K", "t_max_C", "t_min_C", "i_share_max",
                            "soc_spread_Ah", "bleed_Wh")}
    usable0 = None
    n_steps = int(np.ceil(cfg.n_cycles / cfg.step_cycles))
    for step in range(n_steps):
        q = q0 * (1 - loss)
        r = r0 * (1 + growth)
        t_cell = t_cool
        for _ in range(2):
            r_t = r * arrhenius(t_cell, -cell["ea_resistance_J_mol"], cell["t_ref_C"])
            g_cond = 1 / r_t
            i_cell = i_string * g_cond / g_cond.sum(axis=2, keepdims=True)
            t_cell = t_cool + cfg.r_th_K_per_W * i_cell ** 2 * r_t
        c_cell = i_cell / NOMINAL_CAPACITY_AH
        cap_g = q.sum(axis=2)
        if cfg.balancing == "active":
            usable = cap_g.min(1) + cfg.active_efficiency * (cap_g.mean(1) - cap_g.min(1))
            offset[:] = 0
            bleed = np.zeros(n_mc)
        else:
            d = offset - offset.min(axis=1, keepdims=True)
            usable = (cap_g - d).min(axis=1)
            bleed = np.zeros(n_mc)
            for _ in range(cfg.step_cycles):
                offset += leak
                if cfg.balancing == "passive":
                    corr = np.minimum(offset - offset.min(axis=1, keepdims=True), cfg.passive_ah_per_cycle)
                    offset -= corr
                    bleed += corr.sum(axis=1) * 3.7
        usable = np.maximum(usable, 0)
        if usable0 is None:
            usable0 = usable.copy()
        dah = 2 * usable[:, None, None] * q / cap_g[:, :, None] * cfg.step_cycles
        a_t = arrhenius(t_cell, cell["ea_capacity_J_mol"], cell["t_ref_C"])
        s_cap = cfg.aging_scale * cell["B"] * m_cap * np.exp(cell["alpha"] * c_cell) * a_t
        s_res = cfg.aging_scale * cell["beta_R"] * m_res * np.exp(cell["alpha_R"] * c_cell) * arrhenius(
            t_cell, cell["ea_resistance_J_mol"], cell["t_ref_C"])
        ah_eq = (loss / s_cap) ** (1 / cell["z"])  # equivalent-throughput rule
        loss = np.minimum(s_cap * (ah_eq + dah) ** cell["z"], 0.99)
        ah_eq_r = (growth / s_res) ** (1 / cell["z_R"])
        growth = s_res * (ah_eq_r + dah) ** cell["z_R"]
        for _ in range(cfg.step_cycles):
            hist["pack_Ah"].append(usable / P)
            hist["cell_mean_Ah"].append(q.mean(axis=(1, 2)))
            hist["cell_min_Ah"].append(q.min(axis=(1, 2)))
            hist["t_spread_K"].append(t_cell.max(axis=(1, 2)) - t_cell.min(axis=(1, 2)))
            hist["t_max_C"].append(t_cell.max(axis=(1, 2)))
            hist["t_min_C"].append(t_cell.min(axis=(1, 2)))
            hist["i_share_max"].append((i_cell / (i_string / P)).max(axis=(1, 2)))
            hist["soc_spread_Ah"].append(offset.max(1) - offset.min(1))
            hist["bleed_Wh"].append(bleed / cfg.step_cycles)
    return {k: np.asarray(v)[: cfg.n_cycles].T for k, v in hist.items()}


def eol_cycles(traj: np.ndarray, ref: float | None = None, frac: float = EOL_FRACTION) -> np.ndarray:
    """First cycle below frac * ref for every Monte Carlo run (censored at the horizon)."""
    cyc = np.arange(1, traj.shape[1] + 1, dtype=float)
    e = np.array([first_crossing(cyc, t / (t[0] if ref is None else ref), frac) for t in traj])
    return np.where(np.isfinite(e), e, traj.shape[1])


def analytic_pack(cfg: PackConfig, cell: dict, loss_path: np.ndarray) -> np.ndarray:
    """Expected minimum of S normal group capacities (Blom approximation)."""
    mu0, s_q, s_m = cell["q0_Ah"], cfg.sigma_q0, cfg.sigma_aging
    L = loss_path
    mu = mu0 * (1 - L)
    var = (mu0 * s_q * (1 - L)) ** 2 + (mu0 * L * s_m) ** 2
    S = cfg.n_groups
    z = norm.ppf((1 - 0.375) / (S + 0.25))
    g_mu, g_sd = cfg.parallel * mu, np.sqrt(cfg.parallel * var)
    return (g_mu + z * g_sd) / cfg.parallel


def scenarios(base: PackConfig):
    var = dict(sigma_q0=0.01, sigma_r0=0.05, sigma_aging=0.10)
    therm = dict(dT_path_K=10.0, dT_center_K=3.0, t_noise_K=0.5)
    leak = dict(sigma_leak_pct=0.03)  # ~1 %/month at one cycle per day
    return {
        "S0 ideal (identical cells, uniform T)": replace(base),
        "S1 + cell-to-cell variation": replace(base, **var),
        "S2 + temperature gradient": replace(base, **var, **therm),
        "S3 + self-discharge spread, passive balancing": replace(base, **var, **therm, **leak, balancing="passive"),
        "S4 + self-discharge spread, no balancing": replace(base, **var, **therm, **leak, balancing="none"),
        "S5 + self-discharge spread, active balancing": replace(base, **var, **therm, **leak, balancing="active"),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Task 5 - pack scaling")
    p.add_argument("--n-mc", type=int, default=200, help="Monte Carlo packs per scenario")
    args = p.parse_args(argv)
    ensure_dirs(OUT)
    t0 = time.time()
    cell = calibrate_cell_model()
    log.info("cell model: %s", {k: round(v, 5) if isinstance(v, float) else v for k, v in cell.items()})
    # the cells self-heated in the test, so that temperature is the Arrhenius reference
    i_cell = PackConfig().c_rate * NOMINAL_CAPACITY_AH
    cell["t_ref_C"] = 25.0 + PackConfig().r_th_K_per_W * i_cell ** 2 * cell["r0_mohm"] / 1000

    # as tested: EOL within ~15 cycles at 2C
    raw = []
    for name, cfg in list(scenarios(PackConfig(n_cycles=80)).items())[:3]:
        h = simulate(cfg, cell, args.n_mc, seed=1)
        raw.append({"scenario": name, "pack_eol_median": float(np.nanmedian(eol_cycles(h["pack_Ah"]))),
                    "mean_cell_eol_median": float(np.nanmedian(eol_cycles(h["cell_mean_Ah"])))})
    pd.DataFrame(raw).to_csv(OUT / "scenario_summary_as_tested.csv", index=False)

    # scale the rate so an ideal cell lasts ~1000 cycles, otherwise imbalance never shows up
    target = 1000.0
    scale = 1.0
    for _ in range(4):
        h = simulate(PackConfig(n_cycles=int(target * 1.6), aging_scale=scale), cell, 1)
        e = float(eol_cycles(h["pack_Ah"])[0])
        scale *= (e / target) ** cell["z"]
    cell["aging_scale_application"] = scale
    write_json(cell, OUT / "cell_model_parameters.json")
    log.info("as-tested EOL (ideal pack) %.1f cycles; application ageing scale %.4f", raw[0]["pack_eol_median"], scale)
    base = PackConfig(aging_scale=scale)

    # EOL = 80 % of the ideal pack's initial capacity
    ref_ah = float(np.median(simulate(scenarios(base)["S0 ideal (identical cells, uniform T)"], cell, 1)["pack_Ah"][:, 0]))
    res, rows, curves = {}, [], []
    for name, cfg in scenarios(base).items():
        t1 = time.time()
        h = simulate(cfg, cell, args.n_mc, seed=1)
        res[name] = h
        pack_eol = eol_cycles(h["pack_Ah"], ref_ah)
        cell_eol = eol_cycles(h["cell_mean_Ah"], ref_ah)
        weak_eol = eol_cycles(h["cell_min_Ah"], ref_ah)
        rows.append({"scenario": name, "pack_eol_median": np.nanmedian(pack_eol),
                     "pack_eol_p05": np.nanpercentile(pack_eol, 5), "pack_eol_p95": np.nanpercentile(pack_eol, 95),
                     "mean_cell_eol_median": np.nanmedian(cell_eol), "weakest_cell_eol_median": np.nanmedian(weak_eol),
                     "pack_vs_cell_eol_pct": 100 * (np.nanmedian(pack_eol) / np.nanmedian(cell_eol) - 1),
                     "initial_pack_capacity_vs_ideal_pct": 100 * (float(np.median(h["pack_Ah"][:, 0])) / ref_ah - 1),
                     "pack_retention_at_cycle_500": float(np.median(h["pack_Ah"][:, 499] / h["pack_Ah"][:, 0])),
                     "cell_retention_at_cycle_500": float(np.median(h["cell_mean_Ah"][:, 499] / h["cell_mean_Ah"][:, 0])),
                     "max_temperature_spread_K": float(np.median(h["t_spread_K"].max(1))),
                     "max_current_share": float(np.median(h["i_share_max"][:, 0])),
                     "soc_spread_end_Ah": float(np.median(h["soc_spread_Ah"][:, -1])),
                     "balancing_loss_Wh_per_cycle": float(np.median(h["bleed_Wh"].mean(1))),
                     "runtime_s": round(time.time() - t1, 2)})
        for key in ("pack_Ah", "cell_mean_Ah", "cell_min_Ah"):
            arr = h[key] / ref_ah
            curves.append(pd.DataFrame({"scenario": name, "quantity": key, "cycle": np.arange(1, arr.shape[1] + 1),
                                        "median": np.median(arr, 0), "p05": np.percentile(arr, 5, 0),
                                        "p95": np.percentile(arr, 95, 0)}))
        log.info("  %-48s pack EOL %.1f (cell %.1f) cycles, %.1f s", name, rows[-1]["pack_eol_median"],
                 rows[-1]["mean_cell_eol_median"], time.time() - t1)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "scenario_summary.csv", index=False)
    curves = pd.concat(curves, ignore_index=True)
    curves.to_csv(OUT / "scenario_curves.csv", index=False)

    ideal_eol = summ.iloc[0].pack_eol_median
    sens = []
    full = scenarios(base)["S3 + self-discharge spread, passive balancing"]
    sweeps = {"sigma_q0": [0, 0.005, 0.01, 0.02, 0.03], "sigma_aging": [0, 0.05, 0.1, 0.2, 0.3],
              "dT_path_K": [0, 5, 10, 15, 20], "sigma_leak_pct": [0, 0.01, 0.03, 0.06, 0.1],
              "passive_ah_per_cycle": [0, 0.003, 0.01, 0.03, 0.1]}
    for par, vals in sweeps.items():
        for v in vals:
            h = simulate(replace(full, **{par: v}, n_cycles=1300), cell, max(args.n_mc // 4, 30), seed=2)
            sens.append({"parameter": par, "value": v,
                         "pack_eol_median": float(np.nanmedian(eol_cycles(h["pack_Ah"], ref_ah))),
                         "pack_eol_rel_to_ideal_pct": 100 * (np.nanmedian(eol_cycles(h["pack_Ah"], ref_ah)) / ideal_eol - 1)})
    sens = pd.DataFrame(sens)
    sens.to_csv(OUT / "sensitivity.csv", index=False)

    bench = []
    for n_mod in (1, 8, 80, 800):
        cfg = replace(full, n_modules=n_mod, n_cycles=200)
        t1 = time.time()
        h = simulate(cfg, cell, 1, seed=3)
        dt = time.time() - t1
        bench.append({"level": "L1 Monte Carlo (1 pack, 200 cycles, step = 1 cycle)", "n_cells": cfg.n_cells, "runtime_s": dt,
                      "runtime_per_cell_cycle_us": 1e6 * dt / (cfg.n_cells * cfg.n_cycles)})
    ref_cfg = replace(scenarios(base)["S1 + cell-to-cell variation"], n_cycles=1300)
    t1 = time.time()
    ref = simulate(ref_cfg, cell, args.n_mc, seed=4)
    t_ref = time.time() - t1
    ref_eol = np.nanmedian(eol_cycles(ref["pack_Ah"], ref_ah))
    ref_curve = np.median(ref["pack_Ah"] / ref_ah, 0)
    acc = [{"level": "L1 Monte Carlo, step 1 cycle (reference)", "runtime_s": t_ref, "pack_eol": ref_eol,
            "eol_error_cycles": 0.0, "curve_rmse_pct": 0.0}]
    for step in (10, 50, 100, 250):
        t1 = time.time()
        h = simulate(replace(ref_cfg, step_cycles=step), cell, args.n_mc, seed=4)
        dt = time.time() - t1
        e = np.nanmedian(eol_cycles(h["pack_Ah"], ref_ah))
        cur = np.median(h["pack_Ah"] / ref_ah, 0)
        acc.append({"level": f"L1 Monte Carlo, step {step} cycles", "runtime_s": dt, "pack_eol": e,
                    "eol_error_cycles": e - ref_eol, "curve_rmse_pct": 100 * float(np.sqrt(np.mean((cur - ref_curve) ** 2)))})
    t1 = time.time()
    ideal = simulate(replace(ref_cfg, sigma_q0=0, sigma_r0=0, sigma_aging=0), cell, 1, seed=4)
    loss_path = 1 - ideal["cell_mean_Ah"][0] / cell["q0_Ah"]
    an = analytic_pack(ref_cfg, cell, loss_path)
    dt = time.time() - t1
    an_rel = an / ref_ah
    e = first_crossing(np.arange(1, len(an_rel) + 1, dtype=float), an_rel, EOL_FRACTION)
    acc.append({"level": "L0 analytic order statistics", "runtime_s": dt, "pack_eol": e, "eol_error_cycles": e - ref_eol,
                "curve_rmse_pct": 100 * float(np.sqrt(np.mean((an_rel - ref_curve) ** 2)))})
    acc = pd.DataFrame(acc)
    acc.to_csv(OUT / "fidelity_accuracy.csv", index=False)
    bench = pd.DataFrame(bench)
    bench.to_csv(OUT / "scalability_benchmark.csv", index=False)

    write_json({"config_base": asdict(base), "cell_model": cell, "scenarios": summ.to_dict(orient="records"),
                "fidelity": acc.to_dict(orient="records"), "scalability": bench.to_dict(orient="records"),
                "runtime_s": round(time.time() - t0, 1)}, OUT / "summary.json")
    log.info("\n%s", summ[["scenario", "pack_eol_median", "mean_cell_eol_median", "pack_vs_cell_eol_pct",
                            "max_temperature_spread_K", "balancing_loss_Wh_per_cycle"]].round(2).to_string(index=False))
    log.info("\n%s\n%s", acc.round(4).to_string(index=False), bench.round(4).to_string(index=False))
    plot_scenarios(curves, summ, res)
    plot_scaling(acc, bench)
    log.info("done in %.0f s", time.time() - t0)
    return 0


def plot_scenarios(curves, summ, res):
    names = list(summ.scenario)
    fig, axes = subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    for i, n in enumerate(names):
        d = curves[(curves.scenario == n) & (curves.quantity == "pack_Ah")]
        ax.plot(d.cycle, d["median"], color=SERIES[i], lw=1.8,
                label=n + (" (= S2: balancing keeps up)" if n.startswith("S3") else ""))
        ax.fill_between(d.cycle, d.p05, d.p95, color=SERIES[i], alpha=0.12, lw=0)
    d = curves[(curves.scenario == names[1]) & (curves.quantity == "cell_mean_Ah")]
    ax.plot(d.cycle, d["median"], color=INK, lw=1.2, ls="--", label="mean cell (S1)")
    ax.axhline(EOL_FRACTION, color=MUTED, lw=0.8)
    ax.set(title="Pack usable capacity (median, 5-95 % band)", xlabel="Cycle (application-scaled ageing)",
           ylabel="Retention (-)", xlim=(0, 1500), ylim=(0.5, 1.02))
    ax.legend(fontsize=7)
    ax = axes[1]
    y = np.arange(len(names))
    ax.barh(y, summ.pack_eol_median, color=[SERIES[i] for i in range(len(names))], height=0.6)
    ax.errorbar(summ.pack_eol_median, y, xerr=[summ.pack_eol_median - summ.pack_eol_p05,
                                               summ.pack_eol_p95 - summ.pack_eol_median],
                fmt="none", ecolor=INK2, capsize=3, lw=1)
    for yi, v in zip(y, summ.pack_eol_median):
        ax.annotate(f"{v:.1f}", (v, yi), xytext=(14, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set_yticks(y, [n.split(" ", 1)[0] for n in names])
    ax.invert_yaxis()
    ax.set(title="Pack EOL (80 % of initial pack capacity)", xlabel="Cycles")
    ax.grid(axis="y", visible=False)
    ax = axes[2]
    h = res[names[2]]
    ax.plot(np.arange(1, h["t_max_C"].shape[1] + 1), np.median(h["t_max_C"], 0), color=SERIES[2], label="hottest cell (S2)")
    ax.plot(np.arange(1, h["t_min_C"].shape[1] + 1), np.median(h["t_min_C"], 0), color=SERIES[0],
            label="coolest cell (S2)")
    ax.fill_between(np.arange(1, h["t_min_C"].shape[1] + 1), np.median(h["t_min_C"], 0), np.median(h["t_max_C"], 0),
                    color=MUTED, alpha=0.10, lw=0)
    ax.set(title="Cell temperatures in the pack (S2: 10 K coolant rise)", xlabel="Cycle", ylabel="Temperature (C)",
           xlim=(0, 1500))
    ax.legend(fontsize=7.5)
    save_fig(fig, OUT / "fig_5a_pack_scenarios.png")


def plot_scaling(acc, bench):
    fig, axes = subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    ax.loglog(bench.n_cells, bench.runtime_s, marker="o", color=SERIES[0], label="L1 Monte Carlo, 200 cycles")
    ref = bench.runtime_s.iloc[-1] / bench.n_cells.iloc[-1]
    ax.loglog(bench.n_cells, ref * bench.n_cells, color=MUTED, ls="--", lw=1, label="linear scaling")
    ax.set(title="Runtime vs pack size", xlabel="Cells in pack", ylabel="Runtime (s)")
    ax.legend(fontsize=7.5)
    ax = axes[1]
    for i, r in acc.iterrows():
        ax.scatter(max(r.runtime_s, 1e-4), abs(r.eol_error_cycles) + 0.01, s=50, color=SERIES[i % len(SERIES)],
                   label=f"{r.level}: |err| {abs(r.eol_error_cycles):.2f} cyc")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(title="Accuracy vs cost (pack EOL error vs reference)", xlabel="Runtime (s)", ylabel="|EOL error| + 0.01 (cycles)")
    ax.legend(fontsize=6.8, loc="lower left")
    save_fig(fig, OUT / "fig_5b_scalability.png")


if __name__ == "__main__":
    raise SystemExit(main())
