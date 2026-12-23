#!/usr/bin/env python3
"""Reproduce journal Figures 2–3 from tree reconstruction process_labels.csv."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("process_labels", type=Path,
                    help="process_labels.csv produced by tree_reconstruction.py")
    ap.add_argument("--out", type=Path, default=Path("figures"))
    ap.add_argument("--dpi", type=int, default=600)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(args.process_labels)
    required = {"pid", "ppid", "t", "label_official", "label_corrected", "exe"}
    if missing := required - set(d.columns):
        ap.error(f"Missing columns: {sorted(missing)}")
    if d.duplicated(["pid", "ppid"]).any():
        ap.error("Input must contain one row per (PID, PPID) pair.")
    for col in ["pid", "ppid", "t", "label_official", "label_corrected"]:
        d[col] = pd.to_numeric(d[col], errors="raise")
    if d[list(required - {"exe"})].isna().any().any():
        ap.error("Missing process identifiers, timestamps or labels.")
    if not d.label_official.isin([0, 1]).all() or not d.label_corrected.isin([0, 1]).all():
        ap.error("Labels must be binary.")
    if (d.label_corrected < d.label_official).any():
        ap.error("Refined labels must preserve official attacks.")
    official = d.label_official.eq(1)
    recovered = d.label_official.eq(0) & d.label_corrected.eq(1)
    benign = d.label_corrected.eq(0)
    if not official.any():
        ap.error("No official attack processes; cannot define time origin.")

    d["hours"] = (d.t - d.loc[official, "t"].min()) / 3600
    d["pid_k"] = d.pid / 1000
    font_names = {f.name for f in font_manager.fontManager.ttflist}
    family = "Times New Roman" if "Times New Roman" in font_names else (
        "Liberation Serif" if "Liberation Serif" in font_names else "DejaVu Serif")
    plt.rcParams.update({
        "font.family": family, "font.size": 12, "axes.labelsize": 12,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
        "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "axes.axisbelow": True,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })

    def scatter(ax):
        for mask, label, color, marker, size, z in [
            (benign, "Processes remaining benign", "#9b9b9b", "o", 4, 2),
            (recovered, "Recovered by tree reconstruction", "#1769b0", "o", 6, 3),
            (official, "Officially labeled attack", "#e26b29", "^", 25, 4),
        ]:
            s = d.loc[mask]
            ax.scatter(s.hours, s.pid_k, c=color, label=label, marker=marker,
                       s=size, alpha=0.85, linewidths=0.3,
                       edgecolors="white" if marker == "^" else "none", zorder=z)
        ax.set_xlabel("Hours since first labeled attack action")
        ax.set_ylabel("Process ID (×1000)")
        ax.grid(color="#dedede", linewidth=0.6)

    def export(fig, stem):
        for ext in ("png", "pdf"):
            fig.savefig(args.out / f"{stem}.{ext}", dpi=args.dpi)
        plt.close(fig)

    # Figure 2: entire Phase 2 process population.
    fig, ax = plt.subplots(figsize=(7.0, 4.0), layout="constrained")
    scatter(ax)
    ax.legend(loc="upper left", frameon=False, markerscale=1.4)
    ax.set_xticks(range(0, 71, 10))
    ax.set_yticks(range(0, 251, 50))
    ax.set_xlim(d.hours.min() - 2.0, d.hours.max() + 2.0)
    ax.set_ylim(-5, max(255, d.pid_k.max() + 5))
    export(fig, "Figure_2")

    # Figure 3: exact recovered cp processes for the two documented parents.
    groups = {}
    for parent in (59438, 64561):
        g = d.loc[recovered & d.ppid.eq(parent) &
                  d.exe.fillna("").str.rsplit("/", n=1).str[-1].eq("cp")]
        if g.empty:
            ap.error(f"No recovered cp processes under PID {parent}.")
        groups[parent] = g
        print(f"Parent {parent}: {len(g):,} recovered cp processes")
    lo = min(g.hours.min() for g in groups.values()) - 0.07
    hi = max(g.hours.max() for g in groups.values()) + 0.045
    bottom = min(g.pid_k.min() for g in groups.values()) - 0.8
    top = max(g.pid_k.max() for g in groups.values()) + 1.0
    fig, ax = plt.subplots(figsize=(7.0, 4.0), layout="constrained")
    scatter(ax)
    ax.set_xlim(lo, hi)
    ax.set_ylim(bottom, top)
    ax.set_xticks([17.6, 17.8, 18.0, 18.2])
    ax.set_yticks([60, 62, 64, 66, 68, 70])
    # Text positions are relative to the axes; arrows point to actual observed data.
    for parent, textxy, staging in [
        (59438, (0.045, 0.72), "staged/.s"),
        (64561, (0.53, 0.88), "/tmp/.s"),
    ]:
        g = groups[parent].sort_values("t")
        target = g.iloc[int(0.8 * (len(g) - 1))]
        ax.annotate(f"Parent {parent}\n{len(g):,} cp → {staging}",
                    xy=(target.hours, target.pid_k), xytext=textxy,
                    textcoords="axes fraction", fontsize=11, ha="left",
                    va="top", arrowprops={"arrowstyle": "-", "color": "#444444",
                                          "lw": 0.9, "shrinkA": 4, "shrinkB": 4})
    export(fig, "Figure_3")
    print(f"Process pairs: {len(d):,}; official: {official.sum():,}; "
          f"recovered: {recovered.sum():,}; remaining benign: {benign.sum():,}")
    print(f"Font: {family}; PNG: {args.dpi} dpi; PDF: vector.")

if __name__ == "__main__":
    main()
