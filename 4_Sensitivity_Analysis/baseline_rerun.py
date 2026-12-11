# -*- coding: utf-8 -*-
"""Re-run the formulation comparison (M1 vs the Big-M baselines M3/M4/M5) in one session.

Defaults to a single sub-region, where the route covers enough of the instance
for the formulations to be told apart.  Every row of the output table comes from
one environment in one run.

Usage
-----
    python baseline_rerun.py
    python baseline_rerun.py --regions R01
    python baseline_rerun.py --k 10 --regions R02
    python baseline_rerun.py --full
    python baseline_rerun.py --ts ""2025/11/08 07:00""
"""
import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "3_Optimization"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from main_SOS2 import run_optimization_pipeline as run_sos2
from main_delta import run_optimization_pipeline as run_delta
from main_delta_MCF import run_optimization_pipeline as run_mcf

DATA = os.path.join(ROOT, "2_Training", "Training_Results",
                    "20260727_115935", "prediction_CB_Hurdle.csv")

DEFAULT_K = 20
DEFAULT_REGIONS = ["R01"]
DEFAULT_TS = "2025/11/05 18:00"

CASES = [("M3", run_sos2, dict(P_intervals=5),  "SOS2-PLA + MTZ"),
         ("M4", run_delta, dict(P_intervals=5), "Delta + MTZ"),
         ("M5", run_mcf,  dict(P_intervals=10), "Delta + MCF + lazy MTZ")]


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Formulation comparison (M3/M4/M5) on one sub-region or the whole area.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage\n-----\n", 1)[-1],
    )
    p.add_argument("--k", type=int, default=DEFAULT_K,
                   help=f"partition granularity, 10 or 20 (default: {DEFAULT_K})")
    p.add_argument("--regions", nargs="+", default=None,
                   help=f"sub-region ids to run, e.g. R01 R03 (default: {DEFAULT_REGIONS[0]})")
    p.add_argument("--full", action="store_true",
                   help="run the whole service area instead of a sub-region (old behaviour)")
    p.add_argument("--ts", default=DEFAULT_TS, help=f"instance hour (default: {DEFAULT_TS})")
    p.add_argument("--time-limit", type=float, default=1200.0,
                   help="per-case solver time limit in seconds (default: 1200)")
    return p.parse_args(argv)


def run_one(eid, fn, extra, desc, scope, ts, time_limit_s, batch_dir):
    """Run a single (case, instance) pair and return the summary row."""
    region_k, region_id, label = scope
    d = os.path.join(batch_dir, label, eid)
    os.makedirs(d, exist_ok=True)

    print("\n" + "=" * 62, flush=True)
    print("  %s  (%s)  |  instance=%s" % (eid, desc, label), flush=True)
    print("=" * 62, flush=True)

    common = dict(data_file=DATA, target_datetime=ts,
                  depot_lat=None, depot_lon=None,
                  vehicle_speed_kmh=30.0, C_max=20, T_total=1.0,
                  y_levels=list(range(1, 11)), swap_time_c=0.02,
                  max_travel_time=0.2, verbose=True,
                  instance_name="baseline_rerun_" + label, time_limit_s=time_limit_s,
                  region_k=region_k, region_id=region_id)

    rec = dict(experiment=eid, desc=desc, region_k=region_k, region_id=region_id,
               instance=label, target_datetime=ts,
               status=None, objective=None, MIPGap=None, elapsed=None,
               best_bound=None, dual_int_ratio=None,
               num_vars=None, num_constrs=None, bb_nodes=None,
               visited=None, swaps=None, active_grids=None)

    t0 = time.perf_counter()
    try:
        res = fn(experiment_id=eid, output_dir=d, **common, **extra)
        col = res.get("collector")
        s = res.get("summary", {})
        ps = res.get("pruning_stats", {})
        rec.update(status=str(res.get("status")), objective=res.get("objective"),
                   visited=s.get("num_visited"), swaps=s.get("total_swaps"),
                   active_grids=ps.get("active_grids"))
        if col is not None:
            for a, k in [("mip_gap_pct", "MIPGap"), ("num_vars", "num_vars"),
                         ("num_constrs", "num_constrs"), ("bb_nodes", "bb_nodes"),
                         ("best_bound", "best_bound")]:
                rec[k] = getattr(col, a, None)
        # dual/integer ratio, the quantity reported in Table 5
        try:
            if rec["best_bound"] and rec["objective"]:
                rec["dual_int_ratio"] = round(rec["best_bound"] / rec["objective"], 3)
        except Exception:
            pass
    except Exception as exc:
        rec["status"] = "ERROR: %s" % str(exc)[:110]
        print("  [ERROR] %s" % exc, flush=True)

    rec["elapsed"] = round(time.perf_counter() - t0, 2)
    print("  -> %s obj=%s gap=%s t=%.0fs vars=%s cons=%s nodes=%s  [%s]"
          % (rec["status"], rec["objective"], rec["MIPGap"], rec["elapsed"],
             rec["num_vars"], rec["num_constrs"], rec["bb_nodes"], label), flush=True)
    return rec


def write_summary(rows, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    args = parse_args(argv)

    if args.full:
        # (region_k, region_id, label)
        scopes = [(None, None, "full")]
        scope_tag = "full"
    else:
        regions = args.regions if args.regions else DEFAULT_REGIONS
        scopes = [(args.k, rid, "k%d_%s" % (args.k, rid)) for rid in regions]
        scope_tag = "k%d_%s" % (args.k, "-".join(regions))

    batch = os.path.join(HERE, "Results",
                         "baseline_rerun_%s_%s" % (scope_tag, time.strftime("%Y%m%d_%H%M%S")))
    os.makedirs(batch, exist_ok=True)

    print("=" * 62)
    print("  baseline_rerun  |  instances: %s" % ", ".join(s[2] for s in scopes))
    print("  hour: %s   time limit: %.0fs/case   data: %s"
          % (args.ts, args.time_limit, os.path.basename(DATA)))
    print("  output: %s" % batch)
    print("=" * 62, flush=True)

    csv_path = os.path.join(batch, "baseline_rerun_summary.csv")
    rows = []
    for scope in scopes:
        for eid, fn, extra, desc in CASES:
            rows.append(run_one(eid, fn, extra, desc, scope, args.ts,
                                args.time_limit, batch))
            write_summary(rows, csv_path)   # rewrite each time: partial results survive Ctrl-C

    print("\nDONE -> %s" % batch, flush=True)
    print("summary -> %s" % csv_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
