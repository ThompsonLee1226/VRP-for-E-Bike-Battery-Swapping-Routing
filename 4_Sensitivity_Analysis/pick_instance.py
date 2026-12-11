# -*- coding: utf-8 -*-
"""Rank (region, snapshot) pairs by net outflow ratio, to pick where and when to run.

net_flow = sum_j(lam_j - rho_j) / sum_j(lam_j + rho_j)   over the grids of the region.
It is the share of the region's bike flow (rentals + returns) that is net outflow:
1 = every movement is a rental (pure demand), 0 = returns exactly cover rentals,
negative = the region gains stock.  Higher = demand-dominated.

Usage
-----
    python pick_instance.py
    python pick_instance.py --k 20 --top 20
    python pick_instance.py --k 10 --regions R01 R02
    python pick_instance.py --k 20 --ts "2025/10/26 17:00"
"""
import argparse
import json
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


def region_map(k):
    """{h3 -> region_id} for partition k."""
    if REGION_DIR not in sys.path:
        sys.path.insert(0, REGION_DIR)
    import region_api as RA
    path = os.path.join(REGION_DIR, "regions", "partition_k%d.json" % k)
    with open(path, encoding="utf-8") as fh:
        ids = [r["region_id"] for r in json.load(fh)["regions"]]
    return {str(c): rid for rid in ids for c in RA.region_cells(k, rid)}


def rank(k, regions=None, ts=None, min_flow=0.0):
    """One row per (region, snapshot), sorted by net_flow descending.

    net_flow is scale-free, so a pair with two predicted rentals and none returned
    scores a perfect 1.0 and outranks a real morning peak.  ``min_flow`` drops
    those; the printed ``flow`` column is what to read it against.
    """
    df = pd.read_csv(PRED)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["h3"] = df["h3"].astype(str)
    rent = "rent_pred" if "rent_pred" in df.columns else "rent"
    ret = "return_pred" if "return_pred" in df.columns else "return"
    df = df.rename(columns={rent: "lam", ret: "rho"})
    df["region"] = df["h3"].map(region_map(k))
    df = df.dropna(subset=["region"])
    if regions:
        df = df[df["region"].isin(regions)]
    if ts:
        df = df[df["datetime"] == pd.Timestamp(ts)]

    g = df.groupby(["datetime", "region"]).agg(rentals=("lam", "sum"),
                                               returns=("rho", "sum"),
                                               low=(COL_LOW, "sum"),
                                               grids=("h3", "count")).reset_index()
    g["flow"] = g["rentals"] + g["returns"]
    g["drain"] = g["rentals"] - g["returns"]
    g["net_flow"] = g["drain"] / g["flow"].replace(0, float("nan"))
    g = g[g["flow"] >= min_flow]
    return g.sort_values(["net_flow", "datetime"], ascending=[False, True],
                         kind="mergesort").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("Usage\n-----\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=20, help="partition granularity (10 or 20)")
    ap.add_argument("--top", type=int, default=15, help="how many pairs to print")
    ap.add_argument("--regions", nargs="+", default=None, help="only these region ids")
    ap.add_argument("--ts", default=None, help="only this snapshot, e.g. '2025/10/26 17:00'")
    ap.add_argument("--min-flow", type=float, default=0.0, metavar="F",
                    help="drop pairs whose total flow (rentals + returns) is below F. "
                         "net_flow is a ratio, so without this the ranking is topped by "
                         "near-empty pairs that score 1.0 off one rental")
    args = ap.parse_args()

    g = rank(args.k, args.regions, args.ts, args.min_flow)
    print("partition k=%d   criterion: sum(lam-rho) / sum(lam+rho)   pairs: %d\n"
          % (args.k, len(g)))
    print("%-17s %-7s %6s %9s %8s %7s %6s" %
          ("snapshot", "region", "grids", "net_flow", "flow", "drain", "low"))
    print("-" * 68)
    for _, r in g.head(args.top).iterrows():
        print("%-17s %-7s %6d %9.4f %8.0f %7.0f %6.0f" %
              (str(r["datetime"])[:16], r["region"], r["grids"], r["net_flow"],
               r["flow"], r["drain"], r["low"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
