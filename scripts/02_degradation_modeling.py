"""Task 2 - degradation modelling

A  capacity fade per cycle + linear, exponential, sqrt(t) and throughput power law fits
B  dV/dQ of charge and discharge for 10 cycles
C  polynomial vs physics-informed vs LSTM, trained on cycles 2-50, tested on 51-100

Output: outputs/02_degradation/degradation_results.xlsx + figures
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

PROJECT = Path(__file__).resolve().parents[1]
IN_DIR = PROJECT / "outputs" / "01_preprocessing"
OUT_DIR = PROJECT / "outputs" / "02_degradation"

LAST_TRAIN_CYCLE = 50
DVA_CYCLES = [2, 13, 24, 35, 46, 56, 67, 78, 89, 100]  # 10 cycles spread from 2 to 100
DVDQ = "dV/dQ (V/Ah, sign flipped for discharge)"
WINDOW = 5

CELL_COLOR = {"2C": "#2a78d6", "3C": "#eb6834"}
MODEL_COLOR = ["#1baf7a", "#eda100", "#6250d6", "#e87ba4"]
CYCLE_COLOR = plt.cm.Blues(np.linspace(0.35, 1, len(DVA_CYCLES)))
plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.color": "#e6e5e1",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titlelocation": "left"})


def rmse_mAh(measured, predicted):
    return 1000 * np.sqrt(np.mean((np.asarray(measured) - np.asarray(predicted)) ** 2))


def r_squared(measured, predicted):
    measured, predicted = np.asarray(measured), np.asarray(predicted)
    return 1 - np.sum((measured - predicted) ** 2) / np.sum((measured - measured.mean()) ** 2)


def show(fig):
    """Show the figure in Spyder's Plots pane (or Jupyter), just close it when run from a terminal."""
    ipython = sys.modules.get("IPython")
    if ipython is not None and ipython.get_ipython() is not None:
        plt.show()
    else:
        plt.close(fig)


def save_panels(fig, name):
    """Each plot of a multi-panel figure on its own: separate_plots/<name>_1.png, _2.png, ..."""
    out = OUT_DIR / "separate_plots"
    out.mkdir(exist_ok=True)
    renderer = fig.canvas.get_renderer()
    for i, ax in enumerate(fig.axes, 1):
        box = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()).padded(0.05)
        fig.savefig(out / f"{name}_{i}.png", dpi=300, bbox_inches=box)


def load_cells():
    cycles, series = {}, {}
    for file in sorted(IN_DIR.glob("*_cycles.csv")):
        c = pd.read_csv(file)
        # Ah passed before the cycle starts
        c["Ah throughput (Ah)"] = (c["Charge capacity (Ah)"] + c["Discharge capacity (Ah)"]).cumsum().shift(1, fill_value=0)
        c["Test time (h)"] = c["Start time (s)"] / 3600
        c = c[c["Coulombic efficiency"].notna()].reset_index(drop=True)
        name = f"{c['C-rate'].median():.0f}C"
        c.insert(0, "Cell", name)
        cycles[name] = c
        series[name] = pd.read_csv(str(file).replace("_cycles.csv", "_timeseries.csv.gz"))
    return dict(sorted(cycles.items())), series


def linear(n, q0, a):
    return q0 - a * n


def exponential(n, a, b):
    return a * np.exp(-b * n)


def square_root_time(t, q0, a):
    return q0 - a * np.sqrt(t)


def throughput_power_law(ah, q0, b, z):
    return q0 - b * ah ** z


# name: (type, function, x, params, p0, equation)
MODELS = {
    "Linear": ("empirical", linear, "Cycle_Index", ["Q0", "a"], [1.7, 0.01], "Q = Q0 - a*N"),
    "Exponential": ("empirical", exponential, "Cycle_Index", ["a", "b"], [1.7, 0.01], "Q = a*exp(-b*N)"),
    "Square-root time": ("semi-empirical", square_root_time, "Test time (h)", ["Q0", "a"], [1.7, 0.1],
                         "Q = Q0 - a*sqrt(t)"),
    "Throughput power law": ("semi-empirical", throughput_power_law, "Ah throughput (Ah)", ["Q0", "B", "z"],
                             [1.7, 0.01, 1.0], "Q = Q0 - B*Ah^z"),
}


def capacity_fade(c):
    q = c["Discharge capacity (Ah)"]
    fade = c[["Cell", "Cycle_Index", "Test time (h)", "Ah throughput (Ah)", "Discharge capacity (Ah)"]].copy()
    fade["Capacity retention (%)"] = 100 * q / q.iloc[0]
    fade["Capacity loss per cycle (mAh)"] = -1000 * q.diff()

    fits = []
    for name, (kind, f, x_col, names, p0, equation) in MODELS.items():
        params, _ = curve_fit(f, c[x_col], q, p0=p0, maxfev=20000)
        fade[f"{name} fit (Ah)"] = f(c[x_col], *params)
        fits.append({"Cell": c["Cell"].iloc[0], "Model": name, "Type": kind, "Equation": equation,
                     "x": x_col, "Parameters": ", ".join(f"{n} = {v:.4g}" for n, v in zip(names, params)),
                     "RMSE (mAh)": rmse_mAh(q, fade[f"{name} fit (Ah)"]),
                     "R2": r_squared(q, fade[f"{name} fit (Ah)"])})
    return fade, pd.DataFrame(fits)


def dvdq_curve(ts, cycle, step):
    """Resample one charge/discharge on 200 capacity points and take dV/dQ (-dV/dQ for discharge)."""
    d = ts[(ts["Cycle_Index"] == cycle) & (ts["Step"] == step)]
    q, v = d["Capacity(Ah)"].to_numpy(), d["Voltage(V)"].to_numpy()
    q_grid = np.linspace(0, q.max(), 200)
    v_grid = np.interp(q_grid, q, v)
    sign = -1 if step == "discharge" else 1  # make the slope positive
    dvdq = sign * savgol_filter(v_grid, 21, 3, deriv=1, delta=q_grid[1])
    return q_grid, v_grid, dvdq


def dva_curves(cell, ts):
    rows = []
    for n in DVA_CYCLES:
        for step in ["charge", "discharge"]:
            q, v, dvdq = dvdq_curve(ts, n, step)
            rows.append(pd.DataFrame({"Cell": cell, "Cycle_Index": n, "Step": step,
                                      "Capacity (Ah)": q, "Voltage (V)": v, DVDQ: dvdq}))
    return pd.concat(rows, ignore_index=True)


def statistical_regression(train, n_test):
    coef = np.polyfit(train["Cycle_Index"], train["Discharge capacity (Ah)"], 2)
    future = train["Cycle_Index"].iloc[-1] + np.arange(1, n_test + 1)
    return np.polyval(coef, train["Cycle_Index"]), np.polyval(coef, future)


def physics_informed(train, n_test):
    """Throughput law, stepped forward: each cycle adds 2 x its capacity to the throughput."""
    ah, q = train["Ah throughput (Ah)"], train["Discharge capacity (Ah)"]
    params, _ = curve_fit(throughput_power_law, ah, q, p0=[1.7, 0.01, 1.0], maxfev=20000)
    last = train.iloc[-1]
    ah_next = last["Ah throughput (Ah)"] + last["Charge capacity (Ah)"] + last["Discharge capacity (Ah)"]
    forecast = []
    for _ in range(n_test):
        q_next = throughput_power_law(ah_next, *params)
        forecast.append(q_next)
        ah_next += 2 * q_next
    return throughput_power_law(ah, *params), np.array(forecast)


def lstm(train, n_test, seed=0):
    """Predicts the next capacity change from the last 5 capacities, then runs recursively."""
    import torch
    torch.manual_seed(seed)
    q = train["Discharge capacity (Ah)"].to_numpy()
    r = q / q[0]
    change = np.diff(r)
    scale = np.abs(change).mean()
    x = np.array([r[i:i + WINDOW] for i in range(len(r) - WINDOW)])
    y = change[WINDOW - 1:] / scale
    x_t = torch.tensor(x, dtype=torch.float32).unsqueeze(-1)
    y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = torch.nn.LSTM(1, 16, batch_first=True)
            self.out = torch.nn.Linear(16, 1)

        def forward(self, inp):
            h, _ = self.lstm(inp)
            return self.out(h[:, -1])

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(400):
        opt.zero_grad()
        loss = torch.mean((net(x_t) - y_t) ** 2)
        loss.backward()
        opt.step()

    with torch.no_grad():
        fit = r[WINDOW - 1:-1] + net(x_t).numpy().ravel() * scale
        hist = list(r)
        for _ in range(n_test):
            inp = torch.tensor(hist[-WINDOW:], dtype=torch.float32).view(1, WINDOW, 1)
            hist.append(max(hist[-1] + float(net(inp)) * scale, 0.0))
    fit = np.r_[np.full(WINDOW, np.nan), fit] * q[0]
    return fit, np.array(hist[len(r):]) * q[0]


# name: (model, function, colour)
APPROACHES = {"Statistical regression": ("2nd-order polynomial in N", statistical_regression, "#1baf7a"),
              "Physics-informed": ("throughput power law + charge per cycle", physics_informed, "#e87ba4"),
              "Machine learning (LSTM)": ("LSTM, window of 5 cycles", lstm, "#6250d6")}


def compare_models(c):
    q = c["Discharge capacity (Ah)"].to_numpy()
    is_train = (c["Cycle_Index"] <= LAST_TRAIN_CYCLE).to_numpy()
    train = c[is_train]
    curves = c[["Cell", "Cycle_Index", "Discharge capacity (Ah)"]].copy()
    curves.insert(2, "Part", np.where(is_train, "training", "forecast"))
    rows = []
    for name, (model, function, _) in APPROACHES.items():
        try:
            fit, forecast = function(train, int((~is_train).sum()))
        except ImportError:
            print(f"  {name}: skipped (PyTorch not installed)")
            continue
        whole = np.r_[np.asarray(fit, float), forecast]
        curves[f"{name} (Ah)"] = whole
        ok = ~np.isnan(whole)  # LSTM has no value for the first 5 cycles
        rows.append({"Cell": c["Cell"].iloc[0], "Approach": name, "Model": model,
                     "RMSE fit, cycles 2-50 (mAh)": rmse_mAh(q[is_train & ok], whole[is_train & ok]),
                     "RMSE forecast, cycles 51-100 (mAh)": rmse_mAh(q[~is_train], whole[~is_train]),
                     "RMSE whole curve, cycles 2-100 (mAh)": rmse_mAh(q[ok], whole[ok])})
    return pd.DataFrame(rows), curves


def plot_fade(fade, fits):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for cell, f in fade.groupby("Cell"):
        ax[0, 0].plot(f["Cycle_Index"], f["Capacity retention (%)"], color=CELL_COLOR[cell], lw=2, label=cell)
        ax[0, 1].plot(f["Cycle_Index"], f["Capacity loss per cycle (mAh)"], color=CELL_COLOR[cell], lw=0.8, alpha=0.4)
        ax[0, 1].plot(f["Cycle_Index"], f["Capacity loss per cycle (mAh)"].rolling(5, center=True).mean(),
                      color=CELL_COLOR[cell], lw=2, label=f"{cell} (5-cycle average)")
    ax[0, 0].set(title="Capacity retention (cycle 2 = 100 %)", xlabel="Cycle", ylabel="Retention (%)")
    ax[0, 1].set(title="Capacity lost per cycle", xlabel="Cycle", ylabel="mAh per cycle")
    for i, (cell, f) in enumerate(fade.groupby("Cell")):
        a = ax[1, i]
        a.plot(f["Cycle_Index"], f["Discharge capacity (Ah)"], "o", ms=3, color="#52514e", label="measured")
        for j, name in enumerate(MODELS):
            err = fits[(fits["Cell"] == cell) & (fits["Model"] == name)]["RMSE (mAh)"].iloc[0]
            a.plot(f["Cycle_Index"], f[f"{name} fit (Ah)"], color=MODEL_COLOR[j], lw=1.8,
                   label=f"{name} ({MODELS[name][0]}), RMSE {err:.0f} mAh")
        a.set(title=f"{cell} cell: model fits", xlabel="Cycle", ylabel="Discharge capacity (Ah)")
    for a in ax.ravel():
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_2a_capacity_fade_fits.png", dpi=300)
    save_panels(fig, "fig_2a_capacity_fade_fits")
    show(fig)


def draw_dva(ax, c, cell, step):
    for n, color in zip(DVA_CYCLES, CYCLE_COLOR):
        d = c[(c["Cycle_Index"] == n) & (c["Step"] == step)]
        ax.plot(d["Capacity (Ah)"], d[DVDQ], color=color, lw=1.6, label=f"cycle {n}")
    ax.set(title=f"{cell} cell: DVA of the {step}", xlabel=f"{step.capitalize()}d capacity Q (Ah)",
           ylabel="-dV/dQ (V/Ah)" if step == "discharge" else "dV/dQ (V/Ah)", ylim=(0, 2.5))
    ax.legend(fontsize=7.5, ncol=2, title="light = early, dark = late", title_fontsize=7.5)


def plot_dva(curves):
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.6))
    for i, (cell, c) in enumerate(curves.groupby("Cell")):
        for j, step in enumerate(["discharge", "charge"]):
            draw_dva(ax[i, j], c, cell, step)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_2b_dvdq.png", dpi=300)
    show(fig)
    for cell, c in curves.groupby("Cell"):
        for step in ["discharge", "charge"]:
            fig, ax = plt.subplots(figsize=(8, 5.5))
            draw_dva(ax, c, cell, step)
            fig.tight_layout()
            fig.savefig(OUT_DIR / "separate_plots" / f"fig_2b_dva_{cell}_{step}.png", dpi=300)
            show(fig)


def draw_comparison(ax, cell, curves, comparison):
    d = curves[curves["Cell"] == cell]
    train, test = d[d["Part"] == "training"], d[d["Part"] == "forecast"]
    q0 = d["Discharge capacity (Ah)"].iloc[0]
    low = d[[f"{name} (Ah)" for name in APPROACHES if f"{name} (Ah)" in d]].min().min()
    ax.plot(train["Cycle_Index"], train["Discharge capacity (Ah)"], "o", ms=3.5, color="#0b0b0b",
            label="measured, used for training")
    ax.plot(test["Cycle_Index"], test["Discharge capacity (Ah)"], "o", ms=3.5, mfc="none", color="#52514e",
            label="measured, not seen by the models")
    for name, (_, _, color) in APPROACHES.items():
        if f"{name} (Ah)" not in d:
            continue
        err = comparison[(comparison["Cell"] == cell) & (comparison["Approach"] == name)][
            "RMSE forecast, cycles 51-100 (mAh)"].iloc[0]
        ax.plot(d["Cycle_Index"], d[f"{name} (Ah)"], color=color, lw=2, label=f"{name}, forecast RMSE {err:.1f} mAh")
    ax.axvline(LAST_TRAIN_CYCLE + 0.5, color="#8a8984", ls="--", lw=1)
    ax.axhline(0, color="#8a8984", lw=0.8)
    ax.text(LAST_TRAIN_CYCLE - 1, 1.06 * q0, "training", ha="right", fontsize=9, color="#52514e")
    ax.text(LAST_TRAIN_CYCLE + 2, 1.06 * q0, "forecast", ha="left", fontsize=9, color="#52514e")
    ax.set(title=f"{cell} cell: models trained on cycles 2-{LAST_TRAIN_CYCLE}, forecast to cycle 100",
           xlabel="Cycle", ylabel="Discharge capacity (Ah)", xlim=(0, 102), ylim=(min(0, low) - 0.04 * q0, 1.12 * q0))
    ax.legend(fontsize=8, loc="lower left")


def plot_comparison(curves, comparison):
    cells = list(dict.fromkeys(curves["Cell"]))
    fig, ax = plt.subplots(1, len(cells), figsize=(14, 5.5))
    for a, cell in zip(np.atleast_1d(ax), cells):
        draw_comparison(a, cell, curves, comparison)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_2c_model_comparison.png", dpi=300)
    show(fig)
    for cell in cells:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        draw_comparison(ax, cell, curves, comparison)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "separate_plots" / f"fig_2c_model_comparison_{cell}.png", dpi=300)
        show(fig)


def main():
    (OUT_DIR / "separate_plots").mkdir(parents=True, exist_ok=True)
    cycles, series = load_cells()

    print("A. capacity fade and model fits")
    fade, fits = zip(*[capacity_fade(c) for c in cycles.values()])
    fade, fits = pd.concat(fade, ignore_index=True), pd.concat(fits, ignore_index=True)
    print(fits[["Cell", "Model", "Type", "Parameters", "RMSE (mAh)", "R2"]].round(4).to_string(index=False))

    print(f"\nB. differential voltage analysis of charge and discharge, cycles {DVA_CYCLES}")
    curves = pd.concat([dva_curves(cell, ts) for cell, ts in series.items()], ignore_index=True)
    capacity = curves.groupby(["Cell", "Step", "Cycle_Index"])["Capacity (Ah)"].max().unstack("Cycle_Index")
    print("capacity of each charge / discharge (Ah):")
    print(capacity.round(3).to_string())

    print(f"\nC. model comparison (trained on cycles 2-{LAST_TRAIN_CYCLE}, curves over cycles 2-100)")
    comparison, model_curves = zip(*[compare_models(c) for c in cycles.values()])
    comparison, model_curves = pd.concat(comparison, ignore_index=True), pd.concat(model_curves, ignore_index=True)
    print(comparison.round(1).to_string(index=False))

    with pd.ExcelWriter(OUT_DIR / "degradation_results.xlsx", engine="openpyxl") as xl:
        fade.round(4).to_excel(xl, sheet_name="Capacity fade", index=False)
        fits.round(4).to_excel(xl, sheet_name="Model fits", index=False)
        curves.round(4).to_excel(xl, sheet_name="DVA curves", index=False)
        comparison.round(1).to_excel(xl, sheet_name="Model comparison", index=False)
        model_curves.round(4).to_excel(xl, sheet_name="Model curves", index=False)
        for sheet in xl.book.worksheets:
            for column in sheet.columns:
                sheet.column_dimensions[column[0].column_letter].width = 24

    plot_fade(fade, fits)
    plot_dva(curves)
    plot_comparison(model_curves, comparison)
    print(f"\nresults written to {OUT_DIR}")


if __name__ == "__main__":
    main()
