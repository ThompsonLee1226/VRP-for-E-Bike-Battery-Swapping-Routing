# -*- coding: utf-8 -*-
"""Rank snapshots by net outflow ratio, to pick the hours the experiments run on.

net_flow = sum_j(lam_j - rho_j) / sum_j(lam_j + rho_j)   over the grids in scope.
It is the share of the region's bike flow (rentals + returns) that is net outflow:
1 = every movement is a rental (pure demand), 0 = returns exactly cover rentals,
negative = the region gains stock.  Higher = demand-dominated.

Usage
-----
    python select_snapshots.py
    python select_snapshots.py --all-hours --top 5
    python select_snapshots.py --all-hours --ranks 1 2 50 200 400
    python select_snapshots.py --span 5
    python select_snapshots.py --k 20 --region R06
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
REGION_DIR = os.path.abspath(os.path.join(ROOT, "..", "region_partition"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PRED = os.path.join(ROOT, "2_Training", "Training_Results",
                    "20260727_115935", "prediction_CB_Hurdle.csv")
COL_LOW = "low_power_bike_count"
PEAK_HOURS = [7, 8, 9, 17, 18, 19]


def load(region_k=None, region_id=None):
    """The whole prediction table, optionally cut to one sub-region."""
    df = pd.read_csv(PRED)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["h3"] = df["h3"].astype(str)
    rent = "rent_pred" if "rent_pred" in df.columns else "rent"
    ret = "return_pred" if "return_pred" in df.columns else "return"
    df = df.rename(columns={rent: "lam", ret: "rho"})
    if region_id is not None:
        if REGION_DIR not in sys.path:
            sys.path.insert(0, REGION_DIR)
        import region_api as RA
        cells = {str(c) for c in RA.region_cells(int(region_k), str(region_id))}
        df = df[df["h3"].isin(cells)]
    return df


def rank(df, hours=None, min_flow=0.0):
    """One row per snapshot, sorted by net_flow descending.

    net_flow is scale-free, so a quiet hour with two predicted rentals and none
    returned scores a perfect 1.0 and outranks a real peak.  ``min_flow`` drops
    those; the printed ``flow`` column is what to read it against.
    """
    g = df.groupby("datetime").agg(rentals=("lam", "sum"),
                                   returns=("rho", "sum"),
                                   low=(COL_LOW, "sum"),
                                   grids=("h3", "count")).reset_index()
    g["flow"] = g["rentals"] + g["returns"]
    g["drain"] = g["rentals"] - g["returns"]
    g["net_flow"] = g["drain"] / g["flow"].replace(0, float("nan"))
    g["hour"] = g["datetime"].dt.hour
    g = g[g["flow"] >= min_flow]
    if hours:
        g = g[g["hour"].isin(hours)]
    # datetime as the secondary key keeps the order total and reproducible.
    return g.sort_values(["net_flow", "datetime"], ascending=[False, True],
                         kind="mergesort").reset_index(drop=True)


def _fmt(g):
    print("%-17s %9s %9s %8s %7s %6s" %
          ("datetime", "net_flow", "flow", "drain", "low", "grids"))
    print("-" * 62)
    for _, r in g.iterrows():
        print("%-17s %9.4f %9.0f %8.0f %7.0f %6d" %
              (str(r["datetime"])[:16], r["net_flow"], r["flow"], r["drain"],
               r["low"], r["grids"]))


def _cli(picks):
    return " ".join('"%s"' % d.strftime("%Y/%m/%d %H:%M") for d in picks)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("Usage\n-----\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--hours", nargs="+", type=int, default=PEAK_HOURS)
    ap.add_argument("--all-hours", action="store_true")
    ap.add_argument("--ranks", nargs="+", type=int, default=None, metavar="R",
                    help="pick these explicit 1-based ranks of the ranking "
                         "(e.g. --ranks 1 2 50 200 400)")
    ap.add_argument("--span", type=int, default=0, metavar="N",
                    help="pick N snapshots evenly spaced across the ranking")
    ap.add_argument("--k", type=int, default=None, help="partition granularity (10 or 20)")
    ap.add_argument("--region", default=None, help="sub-region id, e.g. R06")
    ap.add_argument("--min-flow", type=float, default=0.0, metavar="F",
                    help="drop snapshots whose total flow (rentals + returns) is "
                         "below F.  net_flow is a ratio, so without this the ranking "
                         "is topped by quiet hours that score 1.0 off one rental")
    args = ap.parse_args()
    if (args.k is None) != (args.region is None):
        ap.error("--k and --region must be given together")

    hours = None if args.all_hours else args.hours
    g = rank(load(args.k, args.region), hours, args.min_flow)
    scope = "k%d %s" % (args.k, args.region) if args.region else "full region"
    print("scope: %s   criterion: sum(lam-rho) / sum(lam+rho)" % scope)
    print("pool : %d snapshots%s\n"
          % (len(g), "" if args.all_hours else " in hours %s" % (args.hours,)))

    if args.span:
        n, k = len(g), min(args.span, len(g))
        idx = [0] if k == 1 else sorted({int(round(i * (n - 1) / (k - 1)))
                                         for i in range(k)})
        print("SPAN selection: %d snapshots evenly spaced over the ranking\n" % len(idx))
        _fmt(g.loc[idx])
        print("\nCLI:\n    --snapshots %s" % _cli(g.loc[idx, "datetime"]))
        return 0

    if args.ranks:
        bad = [r for r in args.ranks if r < 1 or r > len(g)]
        if bad:
            print("\n[error] rank(s) %s outside the %d-snapshot pool; pass --all-hours "
                  "to rank over every hour." % (", ".join(map(str, bad)), len(g)))
            return 1
        idx = [r - 1 for r in args.ranks]
        print("RANK selection: %s\n" % ", ".join("rank %d" % r for r in args.ranks))
        _fmt(g.loc[idx])
        zero = [r for r, i in zip(args.ranks, idx) if g.loc[i, "drain"] <= 0]
        if zero:
            print("\n[note] rank(s) %s have no net outflow (drain <= 0): returns cover "
                  "demand\nthere, so do-nothing is already at the ceiling.  They are a "
                  "CONTROL, not a test of skill." % ", ".join(map(str, zero)))
        print("\nCLI:\n    --snapshots %s" % _cli(g.loc[idx, "datetime"]))
        print("\nDEFAULT_SNAPSHOTS = [%s]" % _cli(g.loc[idx, "datetime"]))
        return 0

    print("SELECTED (top %d by net_flow)\n" % args.top)
    _fmt(g.head(args.top))
    print("\nDEFAULT_SNAPSHOTS = [%s]" % _cli(g.head(args.top)["datetime"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
