"""CP-only experiment: D1 m=4, one seed per n, TimeLimit 100s.

Reports CPO's own incumbent, dual bound, relative gap, and time to prove.
Does not use published DP optima or DP times.

Writes a split plot: runtime below TimeLimit, CPO gap (%) above it when unsolved.

Usage:
    .venv/bin/python models/cp/run_cp.py 600 --m 4,6,8,10,12,14 [-j JOBS]
    .venv/bin/python models/cp/run_cp.py 600 --m 4,6,8,10,12,14 --plot-only
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from docplex.cp.solver.solver import CpoSolverException

from models.cp.robotic_cell_cp import solve_instance  # noqa: E402

BENCH = ROOT / "instance" / "benchmarks"
OUT = ROOT / "results" / "cp"
LOG_DIR = OUT / "logs"
PLOT_DIR = OUT / "plots"
CSV_PATH = OUT / "cp_m4.csv"
PNG_PATH = PLOT_DIR / "cp_m4.png"
_NAME = re.compile(r"m_(\d+)_n_(\d+)_seed_(\d+)")
# Rainbow over the plotted m series: red (low) → purple (high)
_M_COLORS = {
    4: "#e41a1c",   # red
    6: "#ff7f00",   # orange
    8: "#ffbf00",   # yellow
    10: "#4daf4a",  # green
    12: "#377eb8",  # blue
    14: "#984ea3",  # purple
}


def seed00_for_m(ms: list[int]) -> list[Path]:
    folder = (BENCH / "dataset_D1").resolve()
    paths = []
    for m in ms:
        paths.extend(folder.glob(f"m_{m:02d}_n_*_seed_00.txt"))
    return sorted(
        paths,
        key=lambda p: (
            int(_NAME.search(p.name).group(1)),
            int(_NAME.search(p.name).group(2)),
        ),
    )


def metrics_from_sol(sol):
    bound = gap = None
    branches = fails = nsols = None
    if sol is None:
        return bound, gap, branches, fails, nsols
    bound = sol.get_objective_bound()
    gap = sol.get_objective_gap()
    if bound is not None:
        bound = float(bound)
    if gap is not None:
        gap = float(gap)
    infos = sol.get_solver_infos() or {}
    branches = infos.get("NumberOfBranches")
    fails = infos.get("NumberOfFails")
    nsols = infos.get("NumberOfSolutions")
    return bound, gap, branches, fails, nsols


def run_one(path: str, time_limit: float, workers: int) -> dict:
    path = Path(path)
    m = int(_NAME.search(path.name).group(1))
    n = int(_NAME.search(path.name).group(2))
    row = {
        "instance": path.name,
        "m": m,
        "n": n,
        "status": None,
        "proven": False,
        "obj": None,
        "bound": None,
        "gap": None,
        "time_s": None,
        "branches": None,
        "fails": None,
        "n_solutions": None,
        "note": "",
    }
    try:
        obj, proven, t, status, sol, *_ = solve_instance(
            path, time_limit, log="Quiet", workers=workers
        )
    except CpoSolverException as e:
        msg = str(e)
        row["note"] = "CPO community size limit" if "size limit" in msg else msg.split("\n")[0][:80]
        row["status"] = row["note"]
        return row

    bound, gap, branches, fails, nsols = metrics_from_sol(sol)
    if proven:
        gap = 0.0
        if bound is None and obj is not None:
            bound = float(obj)
    row.update(
        status=status,
        proven=proven,
        obj=obj,
        bound=bound,
        gap=gap,
        time_s=t,
        branches=branches,
        fails=fails,
        n_solutions=nsols,
        note="proven" if proven else ("feasible" if obj is not None else "no incumbent"),
    )
    return row


_GAP_MAX = 1.0  # upper pane shows CPO gap ratio in [0, 1]


def _split_y(time_s, proven, gap, tlim, gap_max=_GAP_MAX):
    """Runtime in [0, tlim]; unsolved instances sit in (tlim, 2 tlim] for gap in (0, gap_max]."""
    if proven:
        return min(time_s, tlim)
    g = gap if gap is not None else 0.0
    return tlim * (1.0 + g / gap_max)


def plot(rows, time_limit, png_path=None):
    """Single-axis split plot: time below TimeLimit, gap ratio above. Color = m."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    png_path = Path(png_path) if png_path else PNG_PATH
    usable = [r for r in rows if r["time_s"] is not None]
    if not usable:
        return

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.set_facecolor("#eaeaf2")
    fig.patch.set_facecolor("white")
    ax.grid(True, color="white", linewidth=1.2)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ms = sorted({r["m"] for r in usable})
    for i, m in enumerate(ms):
        color = _M_COLORS.get(m, plt.cm.tab10(i))
        series = sorted((r for r in usable if r["m"] == m), key=lambda r: r["n"])
        proved = [r for r in series if r["proven"]]
        open_ = [r for r in series if not r["proven"]]
        labeled = False
        if proved:
            ax.plot(
                [r["n"] for r in proved],
                [_split_y(r["time_s"], True, 0.0, time_limit) for r in proved],
                "-",
                color=color,
                alpha=0.45,
                lw=1.2,
            )
            ax.scatter(
                [r["n"] for r in proved],
                [_split_y(r["time_s"], True, 0.0, time_limit) for r in proved],
                s=36,
                zorder=3,
                color=color,
                label=f"m={m}",
            )
            labeled = True
        if open_:
            ax.scatter(
                [r["n"] for r in open_],
                [_split_y(r["time_s"], False, r["gap"], time_limit) for r in open_],
                s=42,
                zorder=3,
                color=color,
                marker="D",
                label=None if labeled else f"m={m}",
            )

    ax.axhline(time_limit, color="0.25", ls="--", lw=1.2, zorder=2)

    time_ticks = [0, time_limit / 2, time_limit]
    gap_ticks = [_GAP_MAX / 3, 2 * _GAP_MAX / 3, _GAP_MAX]
    yticks = list(time_ticks) + [time_limit * (1 + g / _GAP_MAX) for g in gap_ticks]
    ylabels = [f"{t:g}" for t in time_ticks] + [f"{g:.3g}" for g in gap_ticks]
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_ylim(0, 2 * time_limit)
    ax.set_ylabel("time [s] and opt gap [ratio]")
    ax.set_xlabel("instance size n (jobs)")
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ns = [r["n"] for r in usable]
    ax.set_xlim(min(ns) - 1, max(ns) + 1)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    m_label = ",".join(str(m) for m in ms)
    ax.set_title(f"CP · m={{{m_label}}} · seed_00 · {time_limit:.0f}s")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("time_limit", nargs="?", type=float, default=100.0)
    parser.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--m", dest="ms", default="4", help="comma-separated machine counts, e.g. 4,6,8")
    parser.add_argument("--plot-only", action="store_true", help="rebuild the split plot from the CSV")
    args = parser.parse_args()
    ms = [int(x) for x in args.ms.split(",") if x.strip()]
    stem = "cp_m" + "".join(str(m) for m in ms) + f"_t{int(args.time_limit)}"
    csv_path = OUT / f"{stem}.csv"
    png_path = PLOT_DIR / f"{stem}.png"
    if len(ms) == 1 and args.time_limit == 100:
        csv_path, png_path = CSV_PATH, PNG_PATH

    if args.plot_only:
        src = csv_path if csv_path.exists() else CSV_PATH
        rows = []
        with open(src, newline="") as f:
            for raw in csv.DictReader(f):
                row = dict(raw)
                row["m"] = int(row["m"]) if row.get("m") else 4
                row["n"] = int(row["n"])
                row["proven"] = row["proven"] == "True"
                row["time_s"] = float(row["time_s"]) if row["time_s"] else None
                row["gap"] = float(row["gap"]) if row["gap"] else None
                rows.append(row)
        PLOT_DIR.mkdir(parents=True, exist_ok=True)
        plot(rows, args.time_limit, png_path)
        print(f"fig: {png_path}")
        return

    instances = seed00_for_m(ms)
    jobs = max(1, min(args.jobs, len(instances) or 1))
    print(
        f"CP-only  m={ms}  {len(instances)} instances  TimeLimit={args.time_limit}s  "
        f"{jobs} parallel  Workers={args.workers}",
        flush=True,
    )
    print(
        f"{'m':>3} {'n':>4} {'obj':>7} {'bound':>7} {'gap %':>8} {'time':>8} {'proven':>7}  status",
        flush=True,
    )

    payloads = [(str(p), args.time_limit, args.workers) for p in instances]
    rows = []
    if jobs == 1:
        for payload in payloads:
            rows.append(run_one(*payload))
            r = rows[-1]
            gap_s = f"{100*r['gap']:.3f}" if r["gap"] is not None else "—"
            print(
                f"{r['m']:>3} {r['n']:>4} {str(r['obj'] if r['obj'] is not None else '—'):>7} "
                f"{str(int(r['bound']) if r['bound'] is not None else '—'):>7} {gap_s:>8} "
                f"{(f'{r['time_s']:.2f}s' if r['time_s'] is not None else '—'):>8} "
                f"{str(r['proven']):>7}  {r['note']}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futs = {pool.submit(run_one, *p): p[0] for p in payloads}
            for fut in as_completed(futs):
                r = fut.result()
                rows.append(r)
                gap_s = f"{100*r['gap']:.3f}" if r["gap"] is not None else "—"
                print(
                    f"{r['m']:>3} {r['n']:>4} {str(r['obj'] if r['obj'] is not None else '—'):>7} "
                    f"{str(int(r['bound']) if r['bound'] is not None else '—'):>7} {gap_s:>8} "
                    f"{(f'{r['time_s']:.2f}s' if r['time_s'] is not None else '—'):>8} "
                    f"{str(r['proven']):>7}  {r['note']}",
                    flush=True,
                )
        rows.sort(key=lambda r: (r["m"], r["n"]))

    OUT.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "instance", "m", "n", "status", "proven", "obj", "bound", "gap",
        "time_s", "branches", "fails", "n_solutions", "note",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        log_path = LOG_DIR / (Path(r["instance"]).stem + ".log")
        lines = ["solver: IBM CP Optimizer", f"instance: {r['instance']}"]
        lines.extend(f"{k}: {r[k]}" for k in fields if k != "instance")
        log_path.write_text("\n".join(lines) + "\n")
    plot(rows, args.time_limit, png_path)
    n_ok = sum(1 for r in rows if r["proven"])
    n_run = sum(1 for r in rows if r["time_s"] is not None)
    print(f"\n{n_run} solved, {n_ok} proved  csv={csv_path}  fig={png_path}  logs={LOG_DIR}")


if __name__ == "__main__":
    main()
