# -*- coding: utf-8 -*-
"""Re-evaluate every route saved by a policy_comparison run on one exact-Omega scale.

M1 reports its SOS2-PLA objective while the heuristics report exact Omega, so the
run's own ``model_objective`` column mixes two scales.  This rebuilds Omega as
``main_heuristic`` does and scores every route with the same ``evaluate_route``.

Usage
-----
    python check_objective_parity.py --run Results/policy_comparison_k20_R01_20261013_124736
    python check_objective_parity.py --run <dir> --k 20 --region R01 --ts "2025/10/27 09:00"
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "3_Optimization"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import Pre_Process as PP
import main_heuristic as H
from Grid_Utility import calculate_operational_utility

PRED_FILE = os.path.join(ROOT, "2_Training", "Training_Results",
                         "20260727_115935", "prediction_CB_Hurdle.csv")


def tag_of(ts):
    return ts.replace("/", "").replace(" ", "_").replace(":", "")


def build_scale(ts, k, region):
    """Exactly what main_heuristic builds: Omega, tau, travel_time, active set."""
    grids, gp, snap = PP.prepare_optimize_inputs(
        PRED_FILE, target_datetime=ts, region_k=k, region_id=region)
    coords = PP.extract_grid_coordinates(snap)
    depot = (PP.resolve_region_depot(k, region) if region
             else (sum(c[0] for c in coords.values()) / len(coords),
                   sum(c[1] for c in coords.values()) / len(coords)))
    Omega, tau = PP.generate_offline_utility_matrix(
        grids, 20, 1.0, H.P_INTERVALS, gp, calculate_operational_utility,
        y_levels=H.Y_LEVELS)
    active = H.filter_zero_utility_grids(grids, Omega)
    tt = H.build_full_travel_time_matrix(active, coords, depot[0], depot[1], 30.0)
    return Omega, tau, tt, active, depot


def score_route(path, Omega, tau, tt):
    """Re-evaluate one saved route under the exact objective.

    Returns ``(result_or_None, dropped)``.  ``dropped`` lists grids the route
    stops at that are not in the common active set -- the individual pipelines
    each derive their own active set, so a route can reference a grid this
    shared scale does not have.  Those are reported rather than silently
    trimmed, because a non-empty ``dropped`` means the two methods were not
    solving over the same grid set.
    """
    with open(path, encoding="utf-8") as fh:
        saved = json.load(fh)
    stops = [e["grid"] for e in saved if e.get("grid") not in (None, "DEPOT")]
    dropped = [g for g in stops if g not in tt]
    route = [0] + [g for g in stops if g in tt] + [0]
    return H.evaluate_route(route, tt, Omega, tau, 20, 1.0, 0.02, H.Y_LEVELS), dropped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("Usage\n-----\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a policy_comparison output directory")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--region", default=None)
    ap.add_argument("--ts", default=None, help="only this snapshot (default: all found)")
    args = ap.parse_args(argv)

    run = os.path.abspath(args.run)
    routes_root = os.path.join(run, "routes")
    if not os.path.isdir(routes_root):
        raise SystemExit(f"no routes/ under {run}")

    with open(os.path.join(run, "manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    k = args.k if args.k is not None else manifest.get("region_k")
    region = args.region if args.region is not None else manifest.get("region_id")

    # The route directories are named by *tag*, not by the timestamp they came
    # from, so go through the manifest's snapshot list rather than the listing.
    ts_list = [args.ts] if args.ts else manifest.get("snapshots") or []
    for ts in ts_list:
        d = os.path.join(routes_root, tag_of(ts))
        if not os.path.isdir(d):
            print(f"[skip] {ts}: no {tag_of(ts)}")
            continue

        Omega, tau, tt, active, depot = build_scale(ts, k, region)
        print("\n" + "=" * 74)
        print("  %s   instance=%s   active grids=%d   depot=(%.5f, %.5f)"
              % (ts, f"k{k}_{region}" if region else "full", len(active), depot[0], depot[1]))
        print("=" * 74)
        print("  %-6s %14s  %6s %8s  %s" % ("method", "exact_Omega", "swaps", "makespan", "note"))
        rows = []
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            name = os.path.splitext(os.path.basename(p))[0]
            res, dropped = score_route(p, Omega, tau, tt)
            note = f"{len(dropped)} grid(s) outside shared active set" if dropped else ""
            if res is None:
                print("  %-6s %14s  %6s %8s  INFEASIBLE under exact objective"
                      % (name, "—", "—", "—"))
                continue
            obj, swaps, makespan, _ = res
            rows.append((name, obj, swaps, makespan))
            print("  %-6s %14.6f  %6d %8.4f  %s" % (name, obj, swaps, makespan, note))

        m1 = next((r for r in rows if r[0] == "M1"), None)
        m6 = next((r for r in rows if r[0] == "M6"), None)
        bench = [r for r in rows if r[0].startswith("P")]
        if m1 and bench:
            best_b = max(bench, key=lambda r: r[1])
            verdict = "M1 WINS" if m1[1] > best_b[1] else "M1 LOSES"
            print("  -> M1 %.6f vs best benchmark %s %.6f   [%s]"
                  % (m1[1], best_b[0], best_b[1], verdict))
        if m6:
            print("  -> M6 %.6f" % m6[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
