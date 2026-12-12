"""Descriptive distributions and threshold sensitivity for labeled Nycto events."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from benchmark.four_step_nycto_analysis import write_csv


def run(source, output):
    with source.open(encoding="utf-8", newline="") as stream:
        data = list(csv.DictReader(stream))
    features = [key for key in data[0] if key.startswith("p")
                and not key.endswith("_n") and key != "prior_slope"]
    groups = {label: [r for r in data if r["choice"] == label]
              for label in ("selected", "descent")}

    def values(rows, key):
        return np.array([float(row[key]) if row[key] else np.nan for row in rows])

    distributions = []
    figure, axes = plt.subplots(4, 3, figsize=(13, 12), layout="constrained")
    for ax, key in zip(axes.flat, features):
        series = []
        for label, rows in groups.items():
            samples = values(rows, key)
            samples = samples[np.isfinite(samples)]
            series.append(samples)
            quantiles = np.percentile(samples, [25, 50, 75]) if samples.size else [None] * 3
            distributions.append(dict(feature=key, choice=label, n=len(samples),
                                      missing=len(rows) - len(samples),
                                      q1=quantiles[0], median=quantiles[1], q3=quantiles[2]))
        ax.boxplot(series, tick_labels=[f"DP ({len(series[0])})", f"Descente ({len(series[1])})"])
        for i, samples in enumerate(series, 1):
            if i == 2:
                ax.scatter(np.full(len(samples), i), samples, color="tab:orange", zorder=3)
        ax.set_title(key.upper())
        ax.grid(axis="y", alpha=.25)
    figure.suptitle("Nycto · mesures sur quatre pas · choix selon la référence")
    figure.savefig(output / "distributions.png", dpi=150)
    plt.close(figure)
    write_csv(output / "distributions.csv", distributions)

    fields = ["prior_slope", *features]
    for label, rows in {"all_labeled": groups["selected"] + groups["descent"], **groups}.items():
        correlations = []
        counts = []
        for x in fields:
            corr, sizes = {"parameter": x}, {"parameter": x}
            a = values(rows, x)
            for y in fields:
                b = values(rows, y)
                finite = np.isfinite(a) & np.isfinite(b)
                sizes[y] = int(finite.sum())
                corr[y] = (float(spearmanr(a[finite], b[finite]).statistic)
                           if finite.sum() >= 5 and np.ptp(a[finite]) and np.ptp(b[finite])
                           else None)
            correlations.append(corr)
            counts.append(sizes)
        write_csv(output / f"spearman_{label}.csv", correlations)
        write_csv(output / f"spearman_n_{label}.csv", counts)

    grid = []
    for low, high in ((0, 5), (5, 15), (15, np.inf)):
        for label, rows in groups.items():
            subset = [r for r in rows if low <= abs(float(r["prior_slope"])) < high]
            for e in (.8, .9):
                for c in (None, .8, .9):
                    passed = [r for r in subset if r["p1"] and e <= float(r["p1"]) <= 1.25
                              and (c is None or (r["p2"] and float(r["p2"]) >= c
                                   and min(int(r["p2_descent_n"]), int(r["p2_selected_n"])) >= 3))]
                    grid.append(dict(prior_abs_min=low, prior_abs_max=high, choice=label,
                                     e_min=e, c_min=c, passed=len(passed), total=len(subset),
                                     chirps=len({r["chirp_id"] for r in subset})))
    write_csv(output / "slope_threshold_grid.csv", grid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.features, args.output)
