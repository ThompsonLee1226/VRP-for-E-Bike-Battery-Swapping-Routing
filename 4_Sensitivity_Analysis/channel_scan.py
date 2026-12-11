# -*- coding: utf-8 -*-
"""Rank (region, snapshot) pairs by how much one swapping route could possibly change.

A swap in ``des_route_eval`` is a RECLASSIFICATION, not a delivery:

    low  -> normal   adds one SERVICEABLE unit     worth 1.0 (a saved rental)
    soon -> normal   leaves n_soon + n_normal alone  worth 0.2 (a mix shift)

so a route can only cut unserved demand by converting a low battery sitting at a
grid that would otherwise run dry, and everything else is capped at 0.2 per swap.
Per grid, over the horizon T:

    over_j    = max(0, (lam_j - rho_j) * T - (n_soon_j + n_normal_j))
    addr_j    = min(n_low_j, over_j)
    rescue    = min(sum_j addr_j, C_max)        <- ceiling of the 1.0 channel
    mix       = min(sum_j n_soon_j, C_max)      <- ceiling of the 0.2 channel
    ceiling   = rescue + 0.2 * mix

``ceiling / serv`` is the largest relative gain any route can achieve; ``net_flow``
(see select_snapshots.py) is uncorrelated with it.

Usage
-----
    python channel_scan.py
    python channel_scan.py --k 10 --top 25
    python channel_scan.py --ts "2025/11/08 08:00"
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
REGION_DIR = os.path.abspath(os.path.join(ROOT, "..", "region_partition"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PRED = os.path.join(ROOT, "2_Training", "Training_Results",
                    "20260727_115935", "prediction_CB_Hurdle.csv")
C_MAX, T = 20, 1.0
COL_LOW = "low_power_bike_count"
COL_SOON = "soon_low_power_bike_count"
COL_NORM = "normal_power_bike_count"


def region_map(k):
    """{h3 -> region_id} for partition k."""
    if REGION_DIR not in sys.path:
        sys.path.insert(0, REGION_DIR)
    import region_api as RA
    path = os.path.join(REGION_DIR, "regions", "partition_k%d.json" % k)
    with open(path, encoding="utf-8") as fh:
        ids = [r["region_id"] for r in json.load(fh)["regions"]]
    return {str(c): rid for rid in ids for c in RA.region_cells(k, rid)}


def scan(k=20, ts=None):
    """One row per (region, snapshot) with the two channel ceilings."""
    df = pd.read_csv(PRED)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["h3"] = df["h3"].astype(str)
    rent = "rent_pred" if "rent_pred" in df.columns else "rent"
    ret = "return_pred" if "return_pred" in df.columns else "return"
    df = df.rename(columns={rent: "lam", ret: "rho"})
    df["region"] = df["h3"].map(region_map(k))
    df = df.dropna(subset=["region"])
    if ts:
        df = df[df["datetime"] == pd.Timestamp(ts)]

    df["serv"] = df[COL_SOON] + df[COL_NORM]
    df["over"] = ((df["lam"] - df["rho"]) * T - df["serv"]).clip(lower=0)
    df["addr"] = np.minimum(df[COL_LOW], df["over"])

    g = df.groupby(["datetime", "region"]).agg(
        n=("h3", "size"), low=(COL_LOW, "sum"), soon=(COL_SOON, "sum"),
        serv=("serv", "sum"), over=("over", "sum"), addr=("addr", "sum"),
        lam=("lam", "sum"), rho=("rho", "sum")).reset_index()
    g["flow"] = g["lam"] + g["rho"]
    g["drain"] = g["lam"] - g["rho"]
    g["net_flow"] = g["drain"] / g["flow"].replace(0, float("nan"))
    g["rescue"] = g["addr"].clip(upper=C_MAX)
    g["mix"] = g["soon"].clip(upper=C_MAX)
    g["ceiling"] = g["rescue"] + 0.2 * g["mix"]
    g["rel_pct"] = 100 * g["ceiling"] / g["serv"].replace(0, float("nan"))
    return g.sort_values(["ceiling", "datetime"], ascending=[False, True],
                         kind="mergesort").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("Usage\n-----\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=20, help="partition granularity (10 or 20)")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--ts", default=None, help="one snapshot, e.g. '2025/11/08 08:00'")
    ap.add_argument("--by", choices=["ceiling", "rel_pct", "over"], default="ceiling",
                    help="ranking key: absolute ceiling, relative ceiling, or unmet demand")
    args = ap.parse_args()

    g = scan(args.k, args.ts).sort_values(args.by, ascending=False)
    print("partition k=%d   key=%s   pairs=%d\n" % (args.k, args.by, len(g)))
    print("%-17s %-6s %5s %6s %6s %7s %5s %5s %8s %7s" %
          ("snapshot", "region", "grids", "low", "soon", "over", "addr",
           "rescue", "ceiling", "%serv"))
    print("-" * 84)
    for _, r in g.head(args.top).iterrows():
        print("%-17s %-6s %5d %6.0f %6.0f %7.2f %5.1f %5.1f %8.2f %6.2f%%" %
              (str(r["datetime"])[:16], r["region"], r["n"], r["low"], r["soon"],
               r["over"], r["addr"], r["rescue"], r["ceiling"], r["rel_pct"]))

    print("\n  dataset-wide headroom (all %d pairs):" % len(g))
    print("    addr >= 5 (rescue worth 5 units) : %d" % (g["addr"] >= 5).sum())
    print("    addr >= 3                       : %d" % (g["addr"] >= 3).sum())
    print("    addr >= 1                       : %d" % (g["addr"] >= 1).sum())
    print("    over  > 0 (demand is lost)      : %d" % (g["over"] > 0).sum())
    print("    ceiling >= 6 (>= %.1f%% of a baseline of ~300): %d"
          % (100 * 6 / 300, (g["ceiling"] >= 6).sum()))
    print("    best rel_pct                    : %.2f%%" % g["rel_pct"].max())

    c = g[["net_flow", "over", "addr", "low", "ceiling", "rel_pct"]]
    print("\n  Spearman correlation with the ceiling:")
    print(c.corr(method="spearman")["ceiling"].round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
