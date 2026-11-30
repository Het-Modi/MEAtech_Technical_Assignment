"""Task 3 - anomaly detection

Four indicators per cycle: capacity, coulombic efficiency, energy efficiency and mean discharge
voltage. Each cycle is compared with a quadratic through its 10 neighbours (modified z-score,
limit 3.5), then DBSCAN and an autoencoder label it healthy or outlier. Outlier = 2 of 3 agree.

Output: outputs/03_anomaly/anomaly_results.xlsx + figures
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor

PROJECT = Path(__file__).resolve().parents[1]
IN_DIR = PROJECT / "outputs" / "01_preprocessing"
OUT_DIR = PROJECT / "outputs" / "03_anomaly"

INDICATORS = {"Discharge capacity (Ah)": "capacity", "Coulombic efficiency": "coulombic efficiency",
              "Energy efficiency": "energy efficiency", "Mean discharge voltage (V)": "mean discharge voltage"}
Z_LIMIT = 3.5  # Iglewicz & Hoaglin
DBSCAN_EPS, DBSCAN_MIN = 3.0, 5

CELL_COLOR = {"2C": "#2a78d6", "3C": "#eb6834"}
plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.color": "#e6e5e1",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titlelocation": "left"})


def modified_z(x):
    """Modified z-score, 0.6745 (x - median) / MAD."""
    x = np.asarray(x, float)
    mad = np.median(np.abs(x - np.median(x)))
    return 0.6745 * (x - np.median(x)) / mad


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


def load_indicators():
    frames = []
    for file in sorted(IN_DIR.glob("*_cycles.csv")):
        c = pd.read_csv(file)
        c = c[c["Coulombic efficiency"].notna()].reset_index(drop=True)
        frames.append(pd.DataFrame({
            "Cell": f"{c['C-rate'].median():.0f}C",
            "Cycle_Index": c["Cycle_Index"],
            "Discharge capacity (Ah)": c["Discharge capacity (Ah)"],
            "Coulombic efficiency": c["Coulombic efficiency"],
            "Energy efficiency": c["Discharge energy (Wh)"] / c["Charge energy (Wh)"],
            "Mean discharge voltage (V)": c["Discharge energy (Wh)"] / c["Discharge capacity (Ah)"]}))
    return pd.concat(frames, ignore_index=True).sort_values(["Cell", "Cycle_Index"], ignore_index=True)


def expected_trend(y, skip=None, half=5):
    """Quadratic through the 10 neighbouring cycles, leaving the cycle itself out."""
    y = np.asarray(y, float)
    n = len(y)
    skip = np.zeros(n, bool) if skip is None else skip
    trend = np.empty(n)
    for i in range(n):
        start = min(max(0, i - half), n - 2 * half - 1)
        neighbours = [j for j in range(start, start + 2 * half + 1) if j != i and not skip[j]]
        coef = np.polyfit(neighbours, y[neighbours], 2)
        trend[i] = np.polyval(coef, i)
    return trend


def trend_deviations(d):
    d = d.copy()
    for col, name in INDICATORS.items():
        y = d[col].to_numpy()
        first = modified_z(y - expected_trend(y))
        trend = expected_trend(y, skip=np.abs(first) > Z_LIMIT)  # 2nd pass without the flagged cycles
        d[f"Expected {name}"] = trend
        d[f"z {name}"] = modified_z(y - trend)
    return d


def autoencoder_error(X, n_networks=5, trim=0.10):
    """Mean rebuild error of 5 small autoencoders, each refit without its worst 10 %."""
    errors = []
    for seed in range(n_networks):
        def network():
            return MLPRegressor(hidden_layer_sizes=(6, 2, 6), activation="tanh", solver="lbfgs",
                                alpha=1e-3, max_iter=5000, random_state=seed)
        ae = network().fit(X, X)
        e = np.mean((ae.predict(X) - X) ** 2, axis=1)
        normal = e <= np.quantile(e, 1 - trim)
        ae = network().fit(X[normal], X[normal])
        errors.append(np.mean((ae.predict(X) - X) ** 2, axis=1))
    return np.mean(errors, axis=0)


def plot_trends(df):
    for cell, d in df.groupby("Cell"):
        fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
        for a, (col, name) in zip(ax.ravel(), INDICATORS.items()):
            a.plot(d["Cycle_Index"], d[col], "o", ms=3, color=CELL_COLOR[cell], label="measured")
            a.plot(d["Cycle_Index"], d[f"Expected {name}"], color="#52514e", lw=1.2, label="expected trend")
            odd = d[np.abs(d[f"z {name}"]) > Z_LIMIT]
            a.scatter(odd["Cycle_Index"], odd[col], s=110, facecolors="none", edgecolors="#e34948", linewidths=1.6,
                      label=f"deviation (|z| > {Z_LIMIT})", zorder=3)
            for _, r in odd.iterrows():
                a.annotate(f"{int(r['Cycle_Index'])}", (r["Cycle_Index"], r[col]), xytext=(7, 5),
                           textcoords="offset points", fontsize=8)
            a.set(title=f"{cell} cell: {name}", xlabel="Cycle", ylabel=col)
            a.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"fig_3a_trend_deviations_{cell}.png", dpi=300)
        save_panels(fig, f"fig_3a_trend_deviations_{cell}")
        show(fig)


def plot_clusters(df, zcols):
    P = PCA(n_components=2).fit_transform(np.clip(df[zcols].to_numpy(), -10, 10))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for cell in CELL_COLOR:
        m = (df["Cell"] == cell).to_numpy()
        h = m & (df["Label"] == "healthy").to_numpy()
        o = m & (df["Label"] == "outlier").to_numpy()
        ax.scatter(P[h, 0], P[h, 1], s=22, color=CELL_COLOR[cell], alpha=0.7, label=f"{cell} cell: healthy")
        ax.scatter(P[o, 0], P[o, 1], s=110, color=CELL_COLOR[cell], edgecolors="#0b0b0b", linewidths=1.5,
                   label=f"{cell} cell: outlier")
        for x, y, n in zip(P[o, 0], P[o, 1], df["Cycle_Index"][o]):
            ax.annotate(f"{cell} cycle {n}", (x, y), xytext=(7, 5), textcoords="offset points", fontsize=8)
    ax.set(title="Healthy vs outlier cycles (DBSCAN + autoencoder)", xlabel="Principal component 1 of the z-scores",
           ylabel="Principal component 2 of the z-scores")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_3b_clusters.png", dpi=300)
    show(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_indicators()
    zcols = [f"z {name}" for name in INDICATORS.values()]

    df = pd.concat([trend_deviations(d) for _, d in df.groupby("Cell")], ignore_index=True)
    z = df[zcols].to_numpy()
    df["Trend deviation"] = (np.abs(z) > Z_LIMIT).any(axis=1)
    df["Deviating indicators"] = [", ".join(n for n, v in zip(INDICATORS.values(), row) if abs(v) > Z_LIMIT)
                                  for row in z]

    # clip so one extreme value doesn't dominate
    df["DBSCAN cluster"] = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN).fit(np.clip(z, -10, 10)).labels_
    df["DBSCAN outlier"] = df["DBSCAN cluster"] == -1

    X = df.groupby("Cell")[list(INDICATORS)].transform(lambda s: (s - s.mean()) / s.std()).to_numpy()
    df["Autoencoder error z"] = modified_z(np.log(autoencoder_error(X)))
    df["Autoencoder outlier"] = df["Autoencoder error z"] > Z_LIMIT

    # outlier if 2 of 3 methods agree
    methods = ["Trend deviation", "DBSCAN outlier", "Autoencoder outlier"]
    df["Methods flagging"] = df[methods].sum(axis=1)
    df["Label"] = np.where(df["Methods flagging"] >= 2, "outlier", "healthy")

    flagged = df[df["Methods flagging"] >= 1][["Cell", "Cycle_Index", "Label", "Methods flagging"] + methods +
                                              ["Deviating indicators"] + zcols + ["Autoencoder error z"]]
    print("cycles flagged by at least one method:")
    print(flagged.round(2).to_string(index=False))
    print("\nflags per method:", {m: int(df[m].sum()) for m in methods})
    print("outliers (at least 2 of 3 methods):", df[df["Label"] == "outlier"][["Cell", "Cycle_Index"]].values.tolist())

    with pd.ExcelWriter(OUT_DIR / "anomaly_results.xlsx", engine="openpyxl") as xl:
        df.round(4).to_excel(xl, sheet_name="Cycle scores", index=False)
        flagged.round(3).to_excel(xl, sheet_name="Flagged cycles", index=False)
        for sheet in xl.book.worksheets:
            for column in sheet.columns:
                sheet.column_dimensions[column[0].column_letter].width = 22

    plot_trends(df)
    plot_clusters(df, zcols)
    print(f"\nresults written to {OUT_DIR}")


if __name__ == "__main__":
    main()
