"""Shared stuff: paths, loading the Task 1 tables, plot style, fit helpers."""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_DIR / "outputs"
PRE_DIR = OUT_DIR / "01_preprocessing"

NOMINAL_CAPACITY_AH = 2.4  # assumed, see Task 1
DPI = 300
EOL_FRACTION = 0.80  # EOL = 80 % of the first full cycle
REF_CYCLE = 2  # first full cycle


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    return logging.getLogger(name)


def ensure_dirs(*dirs: Path) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def write_json(obj, path: Path) -> None:
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)
    path.write_text(json.dumps(obj, indent=2, default=conv))


@dataclass(frozen=True)
class Cell:
    cell_id: str
    c_rate: float
    current_a: float

    @property
    def short(self) -> str:
        return f"{self.c_rate:.0f}C"

    @property
    def label(self) -> str:
        return f"{self.short} cell ({self.current_a:.1f} A)"


# short internal names for Task 1's columns
CYCLE_COLUMNS = {
    "Cycle_Index": "cycle", "Start Date_Time": "datetime_start", "Start time (s)": "t_start_s",
    "Charge current (A)": "charge_current_A", "Discharge current (A)": "discharge_current_A",
    "Charge capacity (Ah)": "q_charge_Ah", "Discharge capacity (Ah)": "q_discharge_Ah",
    "Charge energy (Wh)": "e_charge_Wh", "Discharge energy (Wh)": "e_discharge_Wh",
    "Charge time (s)": "charge_duration_s", "Discharge time (s)": "discharge_duration_s",
    "Rest time (s)": "rest_duration_s", "C-rate": "c_rate_discharge",
    "Coulombic efficiency": "coulombic_efficiency", "Cycle duration (min)": "cycle_duration_min",
    "Energy throughput (Wh)": "energy_throughput_Wh",
}
SERIES_COLUMNS = {"Cycle_Index": "cycle", "Step": "step_type", "Time_s": "test_time_s", "Current(A)": "current_A",
                  "Voltage(V)": "voltage_V", "Capacity(Ah)": "capacity_step_Ah"}


def _cycle_files() -> list[Path]:
    files = sorted(PRE_DIR.glob("*_cycles.csv"))
    if not files:
        raise SystemExit("outputs/01_preprocessing not found - run scripts/01_data_preprocessing.py first")
    return files


def load_cells() -> list[Cell]:
    cells = []
    for f in _cycle_files():
        g = pd.read_csv(f)
        g = g[(g["Charge capacity (Ah)"] > 0) & (g["Discharge capacity (Ah)"] > 0)]
        cells.append(Cell(f.name[: -len("_cycles.csv")], float(g["C-rate"].median()),
                          float(g["Discharge current (A)"].abs().median())))
    return sorted(cells, key=lambda c: c.c_rate)


@lru_cache(maxsize=None)
def _cycle_table(cid: str) -> pd.DataFrame:
    c = pd.read_csv(PRE_DIR / f"{cid}_cycles.csv", parse_dates=["Start Date_Time"]).rename(columns=CYCLE_COLUMNS)
    complete = (c["q_charge_Ah"] > 0) & (c["q_discharge_Ah"] > 0)
    c["is_complete"] = complete
    c["anomaly_flags"] = np.where(~complete, "incomplete cycle", np.where(c["coulombic_efficiency"] > 1, "CE > 1", ""))
    c["ah_throughput_Ah"] = c["q_charge_Ah"] + c["q_discharge_Ah"]
    c["cum_ah_throughput_Ah"] = c["ah_throughput_Ah"].cumsum()
    c["energy_efficiency"] = (c["e_discharge_Wh"] / c["e_charge_Wh"]).where(complete)
    c["v_hysteresis_V"] = (c["e_charge_Wh"] / c["q_charge_Ah"].replace(0, np.nan)
                           - c["e_discharge_Wh"] / c["q_discharge_Ah"].replace(0, np.nan))

    ts = pd.read_csv(PRE_DIR / f"{cid}_timeseries.csv.gz", usecols=["Step_ID", "Cycle_Index", "Step", "Current(A)",
                                                                    "Voltage(V)"])
    steps = ts.groupby("Step_ID").agg(cycle=("Cycle_Index", "first"), step=("Step", "first"),
                                      i_mean=("Current(A)", "mean"), i_first=("Current(A)", "first"),
                                      v_first=("Voltage(V)", "first"), v_last=("Voltage(V)", "last"))
    prev = steps.shift(1)
    # 1-s DC resistance: jump from the end of a rest to the first point under load
    jump = (steps["step"] != "rest") & (prev["step"] == "rest") & (steps["i_first"].abs() >= 0.9 * steps["i_mean"].abs())
    steps["r_dc"] = np.where(jump, 1000 * (steps["v_first"] - prev["v_last"]) / steps["i_first"], np.nan)
    for kind in ("charge", "discharge"):
        c[f"r_dc_{kind}_mohm"] = c["cycle"].map(steps[steps["step"] == kind].groupby("cycle")["r_dc"].mean())
        # relaxed voltage = last point of the rest after a charge / discharge
        relaxed = steps[(steps["step"] == "rest") & (prev["step"] == kind)].groupby("cycle")["v_last"].first()
        c[f"v_relax_after_{kind}_V"] = c["cycle"].map(relaxed)
    return c


def load_cycles(cell: Cell | str, valid_only: bool = True) -> pd.DataFrame:
    cid = cell.cell_id if isinstance(cell, Cell) else cell
    cy = _cycle_table(cid).copy()
    cy["valid_for_modeling"] = cy["is_complete"]
    if valid_only:
        cy = cy[cy["valid_for_modeling"]].reset_index(drop=True)
    cy["k"] = cy["cycle"] - REF_CYCLE
    cy["retention"] = cy["q_discharge_Ah"] / cy["q_discharge_Ah"].iloc[0]
    cy["t_h"] = (cy["t_start_s"] - cy["t_start_s"].iloc[0]) / 3600.0
    cy["ah_since_ref"] = cy["cum_ah_throughput_Ah"] - cy["cum_ah_throughput_Ah"].iloc[0] + cy["ah_throughput_Ah"].iloc[0]
    return cy


def load_timeseries(cell: Cell | str) -> pd.DataFrame:
    cid = cell.cell_id if isinstance(cell, Cell) else cell
    return pd.read_csv(PRE_DIR / f"{cid}_timeseries.csv.gz", usecols=list(SERIES_COLUMNS)).rename(columns=SERIES_COLUMNS)


def step_curve(ts: pd.DataFrame, cycle: int, step_type: str) -> tuple[np.ndarray, np.ndarray]:
    """V(Q) of one step; points with the same counter value (1 mAh) are averaged."""
    d = ts[(ts["cycle"] == cycle) & (ts["step_type"] == step_type)]
    g = d.groupby("capacity_step_Ah")["voltage_V"].mean()
    return g.index.to_numpy(dtype=float), g.to_numpy(dtype=float)


def fit_curve(f, x, y, p0_list, bounds=(-np.inf, np.inf), sigma=None):
    from scipy.optimize import curve_fit
    best = (None, None, np.inf)
    for p0 in p0_list:
        try:
            popt, pcov = curve_fit(f, x, y, p0=p0, bounds=bounds, sigma=sigma, maxfev=20000)
            sse = float(np.sum((y - f(x, *popt)) ** 2))
            if sse < best[2]:
                best = (popt, pcov, sse)
        except Exception:
            continue
    return best


def first_crossing(x, y, threshold: float) -> float:
    """First x where y drops below threshold, NaN if it never does."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    below = np.flatnonzero(y < threshold)
    if len(below) == 0:
        return np.nan
    i = below[0]
    if i == 0:
        return float(x[0])
    x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
    return float(x0 + (threshold - y0) * (x1 - x0) / (y1 - y0)) if y1 != y0 else float(x1)


SURFACE, INK, INK2, GRID, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#8a8984"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def cell_color(i: int) -> str:
    return SERIES[i] if i < len(SERIES) else MUTED


def setup_style() -> None:
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
        "legend.frameon": False, "legend.fontsize": 8.5, "axes.titlelocation": "left",
    })


def subplots(nrows=1, ncols=1, figsize=(7, 4), **kw):
    setup_style()
    import matplotlib.pyplot as plt
    return plt.subplots(nrows, ncols, figsize=figsize, **kw)


def save_fig(fig, path: Path, title: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    save_panels(fig, path)
    show(fig)


def show(fig) -> None:
    """Show the figure in Spyder's Plots pane (or Jupyter), just close it when run from a terminal."""
    import sys
    import matplotlib.pyplot as plt
    ipython = sys.modules.get("IPython")
    if ipython is not None and ipython.get_ipython() is not None:
        plt.show()
    else:
        plt.close(fig)


def save_panels(fig, path: Path) -> None:
    """Each plot of a multi-panel figure on its own, in separate_plots/ next to the figure."""
    axes = [ax for ax in fig.axes if ax.axison]
    if len(axes) < 2:
        return
    out = path.parent / "separate_plots"
    out.mkdir(exist_ok=True)
    renderer = fig.canvas.get_renderer()
    for i, ax in enumerate(axes, 1):
        box = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()).padded(0.05)
        fig.savefig(out / f"{path.stem}_{i}.png", dpi=DPI, bbox_inches=box)
