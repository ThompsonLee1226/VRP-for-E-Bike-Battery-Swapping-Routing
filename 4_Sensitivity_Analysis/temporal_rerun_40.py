# -*- coding: utf-8 -*-
"""40-snapshot weekday operating-window main experiment.

Design (pre-registered in 0_Paper/实验设计与精简参考_20261207.md):
  * 10 weekdays, each weekday type twice (first and last full occurrence)
  * 4 fixed hours: 07:00, 11:00, 15:00, 18:00
  * 10 x 4 = 40 snapshots, all within the weekday window 07:00-20:00
  * no weekends, no night snapshots; no exclusions after the run

The 11 remaining weekday-slot snapshots are held out and are NOT used here:
  2025/10/23 11:00, 15:00, 18:00   (07:00 unavailable: prediction starts 11:00)
  2025/10/31 07:00, 11:00, 15:00, 18:00
  2025/11/03 07:00, 11:00, 15:00, 18:00

All solver parameters are identical to temporal_rerun.py / temporal_sensitivity.py,
so the 40-snapshot run is directly comparable with the old 20-snapshot run.

Usage
-----
    python temporal_rerun_40.py                       # full 40-snapshot run
    python temporal_rerun_40.py --only "2025/10/24 07:00"   # smoke test
    python temporal_rerun_40.py --batch <existing dir>      # resume/skip solved

Resume semantics: if a per-snapshot directory already contains a *metrics*.json,
that snapshot is skipped and its metrics are read back into the summary.  This
makes an interrupted run safe to restart without duplicating solver work.
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "3_Optimization"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from main_STGraph import run_optimization_pipeline

DATA_FILE = os.path.join(ROOT, "2_Training", "Training_Results",
                         "20260727_115935", "prediction_CB_Hurdle.csv")

SPEED, C_MAX, T_TOTAL, P_INT = 30.0, 20, 1.0, 12
SWAP_C, MAX_TRAVEL, K_NB = 0.02, 0.2, 50
Y_LEVELS = list(range(1, 11))
TIME_LIMIT = 1200

# 10 dates: first and last full occurrence of each weekday in the test period.
# 2025/10/23 (Thu) is partial (predictions start at 11:00), so 2025/10/30 is the
# first complete Thursday.
DATES_40 = [
    "2025/10/24",  # Fri
    "2025/10/27",  # Mon
    "2025/10/28",  # Tue
    "2025/10/29",  # Wed
    "2025/10/30",  # Thu
    "2025/11/04",  # Tue
    "2025/11/05",  # Wed
    "2025/11/06",  # Thu
    "2025/11/07",  # Fri
    "2025/11/10",  # Mon
]
HOURS_40 = ["07:00", "11:00", "15:00", "18:00"]
TIMESTAMPS = [f"{d} {h}" for d in DATES_40 for h in HOURS_40]

assert len(TIMESTAMPS) == 40, len(TIMESTAMPS)
assert len(set(TIMESTAMPS)) == 40

FIELDS = ["datetime", "status", "elapsed_seconds", "MIPGap", "objective",
          "total_swaps", "num_visited", "makespan_hrs",
          "utility_soon", "utility_normal", "utility_low",
          "original_grids", "active_grids", "removed_grids", "feasible_arcs",
          "num_vars", "num_constrs", "bb_nodes"]


def ts_dir_name(ts):
    """'2025/10/24 07:00' -> '20251024_0700' (same convention as old batches)."""
    return ts.replace("/", "").replace(" ", "_").replace(":", "")


def fill_from_metrics(rec, metrics):
    """Populate a summary row from an existing metrics JSON (resume path)."""
    rec["status"] = metrics.get("solve_status") or metrics.get("status")
    rec["objective"] = metrics.get("objective_value", metrics.get("best_obj"))
    rec["MIPGap"] = metrics.get("mip_gap_pct")
    if rec["MIPGap"] is None:
        rec["MIPGap"] = metrics.get("mip_gap")
    rec["total_swaps"] = metrics.get("total_swaps")
    rec["num_visited"] = metrics.get("num_visited_grids", metrics.get("num_visited"))
    rec["makespan_hrs"] = metrics.get("makespan_hrs")
    rec["utility_soon"] = metrics.get("utility_soon")
    rec["utility_normal"] = metrics.get("utility_normal")
    rec["utility_low"] = metrics.get("utility_low")
    rec["original_grids"] = metrics.get("original_grid_count")
    rec["active_grids"] = metrics.get("active_grid_count")
    rec["removed_grids"] = metrics.get("removed_zero_utility")
    rec["feasible_arcs"] = metrics.get("feasible_arc_count")
    rec["num_vars"] = metrics.get("num_vars")
    rec["num_constrs"] = metrics.get("num_constrs")
    rec["bb_nodes"] = metrics.get("bb_nodes")
    for key in ("elapsed_seconds", "cpu_time_s", "runtime_s", "elapsed_s"):
        if metrics.get(key) is not None:
            rec["elapsed_seconds"] = metrics[key]
            break


def write_outputs(batch, rows, manifest, summary_name):
    """Atomically rewrite the summary CSV and the run manifest."""
    csv_path = os.path.join(batch, summary_name)
    tmp_csv = csv_path + ".tmp"
    with open(tmp_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp_csv, csv_path)

    manifest["records"] = rows
    manifest["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp_json = os.path.join(batch, "run_manifest.json.tmp")
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp_json, os.path.join(batch, "run_manifest.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default=None,
                    help="existing batch dir to resume; default = new timestamped dir")
    ap.add_argument("--only", nargs="*", default=None,
                    help="run only these timestamps (smoke test)")
    ap.add_argument("--time-limit", type=int, default=TIME_LIMIT)
    ap.add_argument("--P", type=int, default=P_INT, dest="p_intervals",
                    help="time intervals; default 12. P=16/24 for the stop-cap "
                         "sensitivity")
    args = ap.parse_args()

    p_int = args.p_intervals
    if p_int < 2:
        sys.exit("--P must be >= 2")

    timestamps = TIMESTAMPS
    if args.only:
        unknown = [t for t in args.only if t not in TIMESTAMPS]
        if unknown:
            sys.exit("unknown timestamp(s): %s" % unknown)
        timestamps = [t for t in TIMESTAMPS if t in args.only]

    if p_int == P_INT:
        prefix = "temporal_rerun_40_"
        summary_name = "temporal_rerun40_summary.csv"
        exp_name = "temporal_rerun_40"
        inst_name = "temporal_rerun40"
    else:
        prefix = "temporal_rerun_P%d_" % p_int
        summary_name = "temporal_rerun_P%d_summary.csv" % p_int
        exp_name = "temporal_rerun_P%d" % p_int
        inst_name = exp_name

    if args.batch:
        batch = os.path.abspath(args.batch)
    else:
        if args.only and len(timestamps) == 1:
            suffix = "smoke_"
        elif args.only:
            suffix = "subset_"
        else:
            suffix = ""
        batch = os.path.join(HERE, "Results",
                             prefix + suffix +
                             time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(batch, exist_ok=True)

    manifest = {
        "experiment": exp_name,
        "batch_dir": batch,
        "data_file": DATA_FILE,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "finished_at": None,
        "total_wall_seconds": None,
        "design": {
            "dates": DATES_40,
            "hours": HOURS_40,
            "n_timestamps": len(TIMESTAMPS),
            "held_out": [
                "2025/10/23 11:00", "2025/10/23 15:00", "2025/10/23 18:00",
                "2025/10/31 07:00", "2025/10/31 11:00", "2025/10/31 15:00",
                "2025/10/31 18:00", "2025/11/03 07:00", "2025/11/03 11:00",
                "2025/11/03 15:00", "2025/11/03 18:00",
            ],
        },
        "parameters": {
            "vehicle_speed_kmh": SPEED, "C_max": C_MAX, "T_total": T_TOTAL,
            "P_intervals": p_int, "y_levels": Y_LEVELS,
            "swap_time_c": SWAP_C, "max_travel_time": MAX_TRAVEL,
            "K_neighbors": K_NB, "geo_fencing": True, "knn_enabled": True,
            "time_limit_s": args.time_limit, "experiment_id": "M1",
        },
        "snapshots_requested": timestamps,
        "records": [],
    }

    print("batch dir:", batch, flush=True)
    print("data file:", DATA_FILE, flush=True)
    print("P=%d | snapshots: %d (weekday 07:00/11:00/15:00/18:00)"
          % (p_int, len(timestamps)), flush=True)

    # Preserve the wall-clock timing of snapshots solved in an earlier segment.
    # The metrics JSON only stores solver CPU time; overwriting elapsed_seconds
    # with it on resume would mix wall-clock and CPU time in one column.
    previous = {}
    prev_path = os.path.join(batch, summary_name)
    if args.batch and os.path.exists(prev_path):
        with open(prev_path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("datetime"):
                    previous[r["datetime"]] = r

    run_started = time.perf_counter()
    rows = []
    for i, ts in enumerate(timestamps, 1):
        rec = {k: None for k in FIELDS}
        rec["datetime"] = ts
        d = os.path.join(batch, ts_dir_name(ts))
        os.makedirs(d, exist_ok=True)

        existing = glob.glob(os.path.join(d, "*metrics*.json"))
        if existing:
            print("\n" + "=" * 66, flush=True)
            print("  [%d/%d] %s  (resume: metrics found, skip solve)"
                  % (i, len(timestamps), ts), flush=True)
            print("=" * 66, flush=True)
            prev = previous.get(ts, {})
            try:
                with open(existing[0], encoding="utf-8") as f:
                    fill_from_metrics(rec, json.load(f))
            except Exception as exc:
                rec["status"] = "ERROR reading metrics: %s" % str(exc)[:100]
                if prev:
                    rec.update({k: prev.get(k) for k in FIELDS
                                if prev.get(k) not in (None, "")})
            prev_elapsed = prev.get("elapsed_seconds")
            if prev_elapsed not in (None, "", "None"):
                try:
                    rec["elapsed_seconds"] = float(prev_elapsed)
                except (TypeError, ValueError):
                    pass
            rows.append(rec)
            write_outputs(batch, rows, manifest, summary_name)
            continue

        print("\n" + "=" * 66, flush=True)
        print("  [%d/%d] %s" % (i, len(timestamps), ts), flush=True)
        print("=" * 66, flush=True)

        t0 = time.perf_counter()
        try:
            res = run_optimization_pipeline(
                data_file=DATA_FILE, target_datetime=ts,
                depot_lat=None, depot_lon=None,
                vehicle_speed_kmh=SPEED, C_max=C_MAX, T_total=T_TOTAL,
                P_intervals=p_int, y_levels=Y_LEVELS, swap_time_c=SWAP_C,
                max_travel_time=MAX_TRAVEL, K_neighbors=K_NB,
                output_dir=d, verbose=True,
                experiment_id="M1", instance_name=inst_name,
                geo_fencing=True, knn_enabled=True,
                time_limit_s=args.time_limit,
            )
            col = res.get("collector")
            s = res.get("summary", {})
            ps = res.get("pruning_stats", {})
            rec["status"] = str(res.get("status", "UNKNOWN"))
            rec["objective"] = res.get("objective")
            if rec["objective"] is None and col is not None:
                rec["objective"] = getattr(col, "objective_value", None)
            rec["total_swaps"] = s.get("total_swaps")
            rec["num_visited"] = s.get("num_visited")
            rec["makespan_hrs"] = s.get("makespan_hrs")
            rec["utility_soon"] = s.get("utility_soon")
            rec["utility_normal"] = s.get("utility_normal")
            rec["utility_low"] = s.get("utility_low")
            rec["original_grids"] = ps.get("original_grids")
            rec["active_grids"] = ps.get("active_grids")
            rec["removed_grids"] = ps.get("removed_zero_utility")
            rec["feasible_arcs"] = ps.get("feasible_arcs")
            if col is not None:
                for attr, key in [("mip_gap_pct", "MIPGap"),
                                  ("num_vars", "num_vars"),
                                  ("num_constrs", "num_constrs"),
                                  ("bb_nodes", "bb_nodes")]:
                    try:
                        rec[key] = getattr(col, attr)
                    except Exception:
                        pass
            if rec["MIPGap"] in (None, float("inf")) and "OPTIMAL" in rec["status"]:
                rec["MIPGap"] = 0.0
        except Exception as exc:
            rec["status"] = "ERROR: %s" % str(exc)[:120]
            print("  [ERROR] %s" % exc, flush=True)
            traceback.print_exc()

        rec["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
        rows.append(rec)
        write_outputs(batch, rows, manifest, summary_name)
        print("  -> status=%s  obj=%s  gap=%s  swaps=%s  visit=%s  t=%.1fs"
              % (rec["status"], rec["objective"], rec["MIPGap"],
                 rec["total_swaps"], rec["num_visited"],
                 rec["elapsed_seconds"]), flush=True)

    wall = round(time.perf_counter() - run_started, 2)
    manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest["total_wall_seconds"] = wall
    write_outputs(batch, rows, manifest, summary_name)

    ok = [r for r in rows if isinstance(r["objective"], (int, float))]
    print("\n" + "=" * 66)
    print("DONE. %d/%d snapshots have an objective." % (len(ok), len(rows)))
    print("wall time: %.1f s (%.2f h)" % (wall, wall / 3600.0))
    if ok:
        import statistics as st
        objs = [r["objective"] for r in ok]
        ts = [r["elapsed_seconds"] for r in ok
              if isinstance(r["elapsed_seconds"], (int, float))]
        gaps = [r["MIPGap"] for r in ok if isinstance(r["MIPGap"], (int, float))]
        print("objective  mean=%.4f  sd=%.4f  min=%.4f  max=%.4f"
              % (st.mean(objs), st.pstdev(objs), min(objs), max(objs)))
        if ts:
            print("solve time mean=%.1f  sd=%.1f  min=%.1f  max=%.1f"
                  % (st.mean(ts), st.pstdev(ts), min(ts), max(ts)))
        if gaps:
            print("MIP gap    mean=%.4f%%  max=%.4f%%"
                  % (st.mean(gaps), max(gaps)))
    print("summary  ->", os.path.join(batch, summary_name))
    print("manifest ->", os.path.join(batch, "run_manifest.json"))


if __name__ == "__main__":
    main()
