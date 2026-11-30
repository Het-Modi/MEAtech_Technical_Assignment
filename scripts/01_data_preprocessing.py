"""Task 1 - data preprocessing

Reads the cycler exports, checks the data, makes one row per cycle and calculates
C-rate, coulombic efficiency, cycle duration and energy throughput. Also plots the
coulombic efficiency trends.

Output (outputs/01_preprocessing): <file>_cycle_summary.xlsx, <file>_cycles.csv,
<file>_timeseries.csv.gz, data_check.txt and fig_1_coulombic_efficiency_trends.png
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook

NOMINAL_CAPACITY = 2.4  # Ah, assumed (cell type not given): 4.8 A = 2C, 7.2 A = 3C
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "outputs" / "01_preprocessing"
LOG = []

CELL_COLOR = {"2C": "#2a78d6", "3C": "#eb6834"}
plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.color": "#e6e5e1",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titlelocation": "left"})


def say(text):
    print(text)
    LOG.append(text)


def to_seconds(x):
    """Test_Time is a time below 24 h and a string ('1-08:39:24') above."""
    if isinstance(x, str):
        d, h, m, s = re.match(r"(?:(\d+)-)?(\d+):(\d+):(\d+)", x).groups(default="0")
        return int(d) * 86400 + int(h) * 3600 + int(m) * 60 + int(s)
    return x.hour * 3600 + x.minute * 60 + x.second


def read_and_check(file):
    df = pd.read_excel(file)
    say(f"\n{file.name}: {len(df)} rows, cycles {df['Cycle_Index'].min()}-{df['Cycle_Index'].max()}")

    say(f"  Temperature(℃) missing in {(df['Temperature(℃)'] == '-').mean():.0%} of rows -> not used")
    df["Time_s"] = df["Test_Time(s)"].map(to_seconds)
    n = len(df)
    df = df.drop_duplicates(subset=["Time_s", "Current(A)", "Voltage(V)", "Capacity(Ah)", "Energy(Wh)", "Cycle_Index"])
    say(f"  duplicate rows removed: {n - len(df)}")
    say(f"  time always increasing: {df['Time_s'].is_monotonic_increasing}, largest gap: {df['Time_s'].diff().max():.0f} s")
    say(f"  Date_Time runs backwards {int((df['Date_Time'].diff().dt.total_seconds() < 0).sum())} times "
        f"-> Test_Time(s) is used as the clock")

    df["Step"] = np.sign(df["Current(A)"].round(2)).map({1: "charge", -1: "discharge", 0: "rest"})
    new_step = (df["Step"] != df["Step"].shift()) | (df["Cycle_Index"] != df["Cycle_Index"].shift())
    df["Step_ID"] = new_step.cumsum()
    return df.reset_index(drop=True)


def extract_cycles(df):
    steps = df.groupby("Step_ID").agg(Cycle_Index=("Cycle_Index", "first"), Step=("Step", "first"),
                                      Start=("Time_s", "first"), Current=("Current(A)", "mean"),
                                      Capacity=("Capacity(Ah)", "max"), Energy=("Energy(Wh)", "max"))
    steps["Duration"] = steps["Start"].shift(-1).fillna(df["Time_s"].iloc[-1]) - steps["Start"]
    # counters restart every step but keep the old value during a rest
    steps.loc[steps["Step"] == "rest", ["Capacity", "Energy"]] = 0

    def per_cycle(step, column, how):
        return steps[steps["Step"] == step].groupby("Cycle_Index")[column].agg(how)

    cycles = df.groupby("Cycle_Index").agg(**{
        "Start Date_Time": ("Date_Time", "first"),
        "Start time (s)": ("Time_s", "first"),
        "Data points": ("Data_Point", "size"),
        "Max voltage (V)": ("Voltage(V)", "max"),
        "Min voltage (V)": ("Voltage(V)", "min"),
    })
    cycles["Charge current (A)"] = per_cycle("charge", "Current", "mean")
    cycles["Discharge current (A)"] = per_cycle("discharge", "Current", "mean")
    cycles["Charge capacity (Ah)"] = per_cycle("charge", "Capacity", "sum")
    cycles["Discharge capacity (Ah)"] = per_cycle("discharge", "Capacity", "sum")
    cycles["Charge energy (Wh)"] = per_cycle("charge", "Energy", "sum")
    cycles["Discharge energy (Wh)"] = per_cycle("discharge", "Energy", "sum")
    cycles["Charge time (s)"] = per_cycle("charge", "Duration", "sum")
    cycles["Discharge time (s)"] = per_cycle("discharge", "Duration", "sum")
    cycles["Rest time (s)"] = per_cycle("rest", "Duration", "sum")
    fill = [c for c in cycles.columns if "capacity" in c or "energy" in c or "time (s)" in c]
    cycles[fill] = cycles[fill].fillna(0)  # cycle 1 has no charge

    incomplete = cycles.index[(cycles["Charge capacity (Ah)"] == 0) | (cycles["Discharge capacity (Ah)"] == 0)]
    say(f"  incomplete cycles (no charge or no discharge): {list(incomplete)}")
    return cycles.reset_index()


def calculate_features(c):
    complete = (c["Charge capacity (Ah)"] > 0) & (c["Discharge capacity (Ah)"] > 0)
    f = pd.DataFrame({"Cycle_Index": c["Cycle_Index"]})
    f["C-rate"] = c["Discharge current (A)"].abs() / NOMINAL_CAPACITY
    f["Coulombic efficiency"] = (c["Discharge capacity (Ah)"] / c["Charge capacity (Ah)"]).where(complete)
    f["Cycle duration (min)"] = (c["Charge time (s)"] + c["Discharge time (s)"] + c["Rest time (s)"]) / 60
    f["Energy throughput (Wh)"] = c["Charge energy (Wh)"] + c["Discharge energy (Wh)"]
    say(f"  cycles with coulombic efficiency > 1: {list(f['Cycle_Index'][f['Coulombic efficiency'] > 1])}")
    say(f[complete].describe().loc[["mean", "min", "max"]].drop(columns="Cycle_Index").round(3).to_string())
    return f


def save_excel(cycles, path):
    cycles.to_excel(path, sheet_name="Cycle data", index=False)

    wb = load_workbook(path)
    letter = {cell.value: cell.column_letter for cell in wb["Cycle data"][1]}
    ws = wb.create_sheet("Features")
    ws.append(["Nominal capacity (Ah)", NOMINAL_CAPACITY, "assumed (cell type not given): 4.8 A = 2C and 7.2 A = 3C at 2.4 Ah"])
    ws.append([])
    ws.append(["Cycle_Index", "C-rate", "Coulombic efficiency", "Cycle duration (min)", "Energy throughput (Wh)"])
    for r in range(2, len(cycles) + 2):
        cell = lambda name: f"'Cycle data'!{letter[name]}{r}"
        current, q_ch, q_dis = cell("Discharge current (A)"), cell("Charge capacity (Ah)"), cell("Discharge capacity (Ah)")
        ws.append([
            f"={cell('Cycle_Index')}",
            f'=IF({current}="","",ABS({current})/$B$1)',
            f'=IF(OR({q_ch}=0,{q_dis}=0),"",{q_dis}/{q_ch})',
            f"=({cell('Charge time (s)')}+{cell('Discharge time (s)')}+{cell('Rest time (s)')})/60",
            f"={cell('Charge energy (Wh)')}+{cell('Discharge energy (Wh)')}",
        ])

    for sheet in wb.worksheets:
        for column in sheet.columns:
            sheet.column_dimensions[column[0].column_letter].width = 22
    wb.calculation.fullCalcOnLoad = True
    wb.save(path)
    say(f"  saved {path.relative_to(ROOT)}")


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


def plot_efficiency(tables):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for cell, c in tables.items():
        c = c[(c["Charge capacity (Ah)"] > 0) & (c["Discharge capacity (Ah)"] > 0)]
        n, color = c["Cycle_Index"], CELL_COLOR[cell]
        ce = c["Coulombic efficiency"].rolling(9, center=True, min_periods=3)
        ax[0].plot(n, c["Coulombic efficiency"], color=color, lw=0.8, alpha=0.45)
        ax[0].plot(n, ce.median(), color=color, lw=2.2, label=f"{cell} cell: 9-cycle median")
        ax[0].fill_between(n, ce.quantile(0.25), ce.quantile(0.75), color=color, alpha=0.15, lw=0)

        ee = c["Discharge energy (Wh)"] / c["Charge energy (Wh)"]
        ax[1].plot(n, ee, color=color, lw=0.8, alpha=0.45)
        ax[1].plot(n, ee.rolling(9, center=True, min_periods=3).median(), color=color, lw=2.2, label=f"{cell} cell")

        q_ch, q_dis = c["Charge capacity (Ah)"], c["Discharge capacity (Ah)"]
        ax[2].plot(n, (q_ch - q_dis).cumsum(), color=color, lw=2.2, label=f"{cell}: cumulative charge imbalance (Q_ch - Q_dis)")
        ax[2].plot(n, q_dis.iloc[0] - q_dis, color=color, lw=1.6, ls="--", label=f"{cell}: discharge capacity lost since cycle 2")
    ax[0].axhline(1.0, color="#52514e", lw=0.8)
    ax[0].annotate("cycle 2: CE > 1 (first complete cycle)", (3, 1.0085), fontsize=7.5, color="#52514e")
    ax[0].set(title="Coulombic efficiency per cycle", xlabel="Cycle", ylabel="Q_dis / Q_ch (-)", ylim=(0.982, 1.011))
    ax[0].legend(fontsize=7.5, loc="lower right")
    ax[1].set(title="Energy (round-trip) efficiency per cycle", xlabel="Cycle", ylabel="E_dis / E_ch (-)")
    ax[1].legend(fontsize=7.5)
    ax[2].set(title="Cumulative charge imbalance vs capacity loss", xlabel="Cycle", ylabel="Ah")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_1_coulombic_efficiency_trends.png", dpi=300)
    save_panels(fig, "fig_1_coulombic_efficiency_trends")
    show(fig)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tables = {}
    for file in sorted(DATA_DIR.glob("*.xlsx")):
        df = read_and_check(file)
        cycles = extract_cycles(df)
        features = calculate_features(cycles)
        save_excel(cycles, OUT_DIR / f"{file.stem}_cycle_summary.xlsx")
        table = cycles.merge(features, on="Cycle_Index")
        table.to_csv(OUT_DIR / f"{file.stem}_cycles.csv", index=False)
        tables[f"{features['C-rate'].median():.0f}C"] = table
        df[["Data_Point", "Time_s", "Date_Time", "Cycle_Index", "Step", "Step_ID", "Current(A)", "Voltage(V)",
            "Capacity(Ah)", "Energy(Wh)"]].to_csv(OUT_DIR / f"{file.stem}_timeseries.csv.gz", index=False)
        say(f"  saved {file.stem}_cycles.csv and {file.stem}_timeseries.csv.gz")
    (OUT_DIR / "data_check.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    plot_efficiency(dict(sorted(tables.items())))
