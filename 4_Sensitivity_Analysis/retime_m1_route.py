# -*- coding: utf-8 -*-
"""Retime an STGraph route from PLA breakpoints to physical arrivals and re-score it.

main_delta/main_SOS2 emit ``arrival_time = u[node].X``, the MIP's time-index value,
which is a PLA breakpoint (a multiple of T/P_intervals).  The heuristics emit the
physical arrival ``cum_travel + swap_service``.  Both are handed to the same DES,
so an M1 route is delivered up to one breakpoint later than the vehicle could
actually deliver it.  This rewrites the times along the same route order and
re-runs the paired DES, isolating that quantisation from every other difference.

Usage
-----
    python retime_m1_route.py --run Results/policy_comparison_k20_R01_20261013_184517
    python retime_m1_route.py --run <dir> --k 20 --region R01 --ts "2025/11/08 07:00"
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "3_Optimization"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import Pre_Process as PP
import des_route_eval as DES
from main_delta import build_full_travel_time_matrix

PRED_FILE = os.path.join(ROOT, "2_Training", "Training_Results",
                         "20260727_115935", "prediction_CB_Hurdle.csv")
T_TOTAL, P_INT, SWAP_C, SPEED = 1.0, 12, 0.02, 30.0


def physical_times(route, travel_time):
    """Recompute each stop's physical arrival: cumulative travel + swap service."""
    depot, out, cum = 0, [], 0.0
    prev = depot
    for g, _t, y in route:
        arr = cum + travel_time[prev][g]
        out.append((g, round(arr, 6), int(y)))
        cum = arr + SWAP_C * int(y)
        prev = g
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("Usage\n-----\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a policy_comparison output directory")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--region", default=None)
    ap.add_argument("--ts", default=None)
    ap.add_argument("--n-rep", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261003)
    args = ap.parse_args(argv)

    run = os.path.abspath(args.run)
    manifest = json.load(open(os.path.join(run, "manifest.json"), encoding="utf-8"))
    k = args.k or manifest.get("region_k")
    region = args.region or manifest.get("region_id")
    ts = args.ts or manifest["snapshots"][0]
    tag = ts.replace("/", "").replace(" ", "_").replace(":", "")

    grids, gp, snap = PP.prepare_optimize_inputs(
        PRED_FILE, target_datetime=ts, region_k=k, region_id=region)
    coords = PP.extract_grid_coordinates(snap)
    dep_lat, dep_lon = PP.resolve_region_depot(k, region)
    travel_time = build_full_travel_time_matrix(grids, coords, dep_lat, dep_lon, SPEED)

    def load(name):
        p = os.path.join(run, "routes", tag, name + ".json")
        with open(p, encoding="utf-8") as fh:
            return [(e["grid"], e["arrival_time"], e.get("y", e.get("y_swapped", 0)))
                    for e in json.load(fh)]

    routes = {"NONE": []}
    for name in ("M1", "M6", "P4", "P3"):
        try:
            routes[name] = load(name)
        except FileNotFoundError:
            continue
    routes["M1_phys"] = physical_times(routes["M1"], travel_time)

    th_s = gp[grids[0]]["theta_soon"]
    th_n = gp[grids[0]]["theta_normal"]
    print("instance k%s %s @ %s   grids=%d" % (k, region, ts, len(grids)))
    print("M1 reported span %.4f  ->  physical span %.4f"
          % (max(t for _, t, _ in routes["M1"]),
             max(t for _, t, _ in routes["M1_phys"])))
    print("scoring %d routes x %d CRN reps ..." % (len(routes), args.n_rep), flush=True)

    score_cells = None
    sim_gp, th_s_sim, th_n_sim = gp, th_s, th_n
    if region:
        full_grids, full_gp, _ = PP.prepare_optimize_inputs(PRED_FILE, target_datetime=ts)
        sim_gp = full_gp
        th_s_sim = full_gp[full_grids[0]]["theta_soon"]
        th_n_sim = full_gp[full_grids[0]]["theta_normal"]
        score_cells = set(grids)

    ev = DES.evaluate_paired(sim_gp, routes, T_TOTAL, th_s_sim, th_n_sim,
                             n_rep=args.n_rep, seed=args.seed, dt=0.005,
                             score_cells=score_cells)
    key = "r_served_quality" if score_cells else "served_quality"
    dkey = "r_lost" if score_cells else "lost"
    print("\n%-9s %12s %20s %10s" % ("method", "R:quality", "d vs NONE", "R:lost"))
    for n in routes:
        q = ev[key][n]
        d = q.get("paired_delta")
        ci = q.get("paired_ci95")
        tag2 = "" if d is None else (" REAL" if abs(d) > ci else " ns")
        print("%-9s %12.3f %20s %10.3f"
              % (n, q["mean"],
                 "   (floor)" if d is None else "%+.3f+-%.3f%s" % (d, ci, tag2),
                 ev[dkey][n]["mean"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
