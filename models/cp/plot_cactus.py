"""Cactus plot: instances solved to optimality vs. time — CP, DIDP, DP.

Seed 00, m in {4, 6, 8, 10, 12, 14} (84 instances).
CP from cp_m468101214_t600.csv; DIDP from didp_m468101214_t600.csv.
DP from computational_results_dataset_D1.csv (exact_time).

Usage:
    .venv/bin/python models/cp/plot_cactus.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CP_OUT = ROOT / "results" / "cp"
DIDP_OUT = ROOT / "results" / "didp"
PLOT_OUT = ROOT / "results" / "plots"
CP_CSV = CP_OUT / "cp_m468101214_t600.csv"
DIDP_CSV = DIDP_OUT / "didp_m468101214_t600.csv"
CUTOFF = 600.0
DP_CSV = ROOT / "instance" / "benchmarks" / "computational_results_dataset_D1.csv"
MS = (4, 6, 8, 10, 12, 14)
PAR = 10
CP_COLOR, DP_COLOR, DIDP_COLOR = "#c44e52", "#4c72b0", "#55a868"


def _load_solver_csvs(paths, proven_only=True):
    """{(m, n): time_s or None}. Later files overwrite earlier on the same key."""
    res = {}
    for path in paths:
        if not path.exists():
            continue
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if not r["instance"].endswith("seed_00.txt"):
                    continue
                m, n = int(r["m"]), int(r["n"])
                if m not in MS:
                    continue
                t = float(r["time_s"]) if r.get("time_s") else None
                if proven_only:
                    ok = r.get("proven") == "True" and t is not None and t <= CUTOFF
                    res[(m, n)] = t if ok else None
                else:
                    gap = float(r["gap"]) if r.get("gap") else None
                    if r.get("proven") == "True":
                        gap = 0.0
                    res[(m, n)] = (gap, t)
    return res


def load_cp():
    return _load_solver_csvs([CP_CSV], proven_only=False)


def load_didp():
    return _load_solver_csvs([DIDP_CSV], proven_only=True)


def load_dp(keys):
    res = {}
    with open(DP_CSV, newline="") as f:
        for r in csv.DictReader(f):
            m, n = int(r["m"]), int(r["n"])
            if (m, n) in keys and int(r["seed"]) == 0:
                res[(m, n)] = float(r["exact_time"])
    return res


def cp_time(entry):
    gap, t = entry
    if gap is None or t is None or gap > 0.0:
        return None
    return min(t, CUTOFF)


def par(times, k=PAR):
    return sum(t if t is not None else k * CUTOFF for t in times) / len(times)


def cactus(ax, times, label, color, ls):
    solved = sorted(t for t in times if t is not None)
    xs = [1e-4] + solved + [CUTOFF]
    ys = [0] + list(range(1, len(solved) + 1)) + [len(solved)]
    ax.step(xs, ys, where="post", color=color, ls=ls, lw=2, label=label)
    return len(solved)


def main():
    didp = load_didp()
    keys = sorted(didp)
    cp = load_cp()
    dp = load_dp(set(keys))
    missing_cp = [k for k in keys if k not in cp]
    missing_dp = [k for k in keys if k not in dp]
    assert not missing_cp and not missing_dp, f"missing cp={missing_cp} dp={missing_dp}"

    plt.style.use("seaborn-v0_8")
    fig, ax = plt.subplots(figsize=(8, 5))
    n_inst = len(keys)
    print(f"cutoff={CUTOFF:g}s  PAR{PAR}  ({n_inst} instances)  m={sorted({m for m,_ in keys})}")
    print(f"  DIDP keys: m12 n's = {sorted(n for m,n in keys if m==12)}")
    print(f"{'solver':<8}{'basis':>7}{'solved':>9}{'PAR10':>10}")

    cp_times = [cp_time(cp[k]) for k in keys]
    ns = cactus(ax, cp_times, f"CP ({sum(t is not None for t in cp_times)}/{n_inst})", CP_COLOR, "-")
    print(f"{'CP':<8}{'proven':>7}{ns:>6}/{n_inst}{par(cp_times):>10.2f}")

    dp_times = [dp[k] for k in keys]
    cactus(ax, dp_times, f"DP ({n_inst}/{n_inst})", DP_COLOR, "-")
    print(f"{'DP':<8}{'exact':>7}{n_inst:>6}/{n_inst}{par(dp_times):>10.2f}")

    didp_times = [didp[k] for k in keys]
    nd = cactus(ax, didp_times, f"DIDP ({sum(t is not None for t in didp_times)}/{n_inst})", DIDP_COLOR, "-")
    print(f"{'DIDP':<8}{'proven':>7}{nd:>6}/{n_inst}{par(didp_times):>10.2f}")

    ax.set_xscale("log")
    ax.set_xlim(1e-3, CUTOFF * 1.2)
    ax.set_ylim(0, n_inst + 1)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Num. instances solved to optimality")
    ax.set_title(
        f"Higher is better: D1 seed_00, m = 4 to 14 (cutoff {CUTOFF:g}s)"
    )
    ax.legend(title="Strategy", loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    fig.tight_layout()
    PLOT_OUT.mkdir(parents=True, exist_ok=True)
    png = PLOT_OUT / "cactus_m468.png"
    fig.savefig(png, dpi=160, bbox_inches="tight")
    print(f"fig: {png}")


if __name__ == "__main__":
    main()
