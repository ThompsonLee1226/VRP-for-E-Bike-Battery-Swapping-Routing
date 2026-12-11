# -*- coding: utf-8 -*-
"""Draw every policy in a policy_comparison run directory.

Writes one combined comparison figure (all policies on one Amap, one layer each)
and, with ``--per-method``, one standalone HTML + PNG per policy.

Usage
-----
    python plot_policy_routes.py --run Results/policy_comparison_k20_R06_20251026_1700
    python plot_policy_routes.py --run <dir> --only "2025/10/27 09:00"
    python plot_policy_routes.py --run <dir> --per-method
"""
import argparse
import csv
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
from route_visualizer import visualize_comparison, visualize_route

PRED_FILE = os.path.join(ROOT, "2_Training", "Training_Results",
                         "20260727_115935", "prediction_CB_Hurdle.csv")


def tag_of(ts):
    return ts.replace("/", "").replace(" ", "_").replace(":", "")


def load_stats(csv_path):
    """{snapshot: {method: {stops, swaps, quality, delta, ci, scope}}} from the run's CSV.

    Prefers the sub-region scope (``R_``) when the run has one: with a global
    simulation those are the verdict, and the region-wide ``DES_`` figures are
    just context.  Falls back to ``DES_`` for region-less runs.
    """
    out = {}
    if not os.path.exists(csv_path):
        return out
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            def num(key):
                v = r.get(key)
                try:
                    return float(v) if v not in (None, "") else None
                except ValueError:
                    return None
            has_r = num("R_served_quality") is not None
            out.setdefault(r["snapshot"], {})[r["method"]] = {
                "stops": r.get("n_stops"), "swaps": r.get("total_swaps"),
                "quality": num("R_served_quality") if has_r else num("DES_served_quality"),
                "delta": num("d_Rquality") if has_r else num("d_quality"),
                "ci": num("d_Rquality_ci") if has_r else num("d_quality_ci"),
                "objective": num("model_objective"), "status": r.get("status"),
                "lost": num("R_lost") if has_r else num("DES_lost"),
                "d_lost": num("d_Rlost") if has_r else num("d_lost"),
                "scope": "sub-region" if has_r else "global",
            }
    return out


def _note(s):
    """One-line verdict for a single-policy figure's title.

    Same numbers as the panel in the comparison figure, so the standalone plot
    and the combined one can never disagree: region-scope quality, the paired
    difference against do-nothing with its CI and the REAL/ns tag, and lost
    demand (the channel the quality total cannot show on its own).
    """
    if not s or s.get("quality") is None:
        return None
    scope = "R" if s.get("scope") == "sub-region" else "G"
    d, ci = s.get("delta"), s.get("ci")
    tag = ""
    if d is not None and ci:
        tag = " REAL" if abs(float(d)) > float(ci) else " ns"
    parts = [f"{scope} DES quality {s['quality']:.3f}"]
    if d is not None:
        parts.append(f"Δ vs NONE {d:+.3f}"
                     + (f"±{ci:.3f}{tag}" if ci else ""))
    if s.get("lost") is not None:
        dl = s.get("d_lost")
        parts.append(f"lost {s['lost']:.3f}"
                     + (f" (Δ{dl:+.3f})" if dl is not None else ""))
    return "   ".join(parts)


def load_routes(snapshot_dir):
    """{method: [{grid, arrival_time, y_swapped}]} for one snapshot."""
    routes = {}
    for p in sorted(glob.glob(os.path.join(snapshot_dir, "*.json"))):
        name = os.path.splitext(os.path.basename(p))[0]
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            data = data.get("route", [])
        routes[name] = [{"grid": e.get("grid"),
                         "arrival_time": e.get("arrival_time", float("nan")),
                         "y_swapped": e.get("y_swapped", e.get("y", 0))}
                        for e in data]
    return routes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("Usage\n-----\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a policy_comparison output directory")
    ap.add_argument("--out", default=None, help="output dir (default: <run>/figs)")
    ap.add_argument("--only", default=None, help="a single snapshot, e.g. '2025/10/27 09:00'")
    ap.add_argument("--coord", default="gcj02", choices=["gcj02", "wgs84", "bd09"])
    ap.add_argument("--per-method", action="store_true",
                    help="also write one standalone HTML+PNG per policy, at a "
                         "size you can read without zooming")
    args = ap.parse_args(argv)

    run = os.path.abspath(args.run)
    manifest_path = os.path.join(run, "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)
    k = manifest.get("region_k")
    region = manifest.get("region_id")
    inst = manifest.get("instance") or (f"k{k}_{region}" if region else "full")
    out_dir = os.path.abspath(args.out or os.path.join(run, "figs"))
    stats = load_stats(os.path.join(run, "policy_comparison.csv"))

    print(f"run      : {run}")
    print(f"instance : {inst}  (k={k}, region={region})")
    print(f"figures  : {out_dir}")

    snapshots = [args.only] if args.only else manifest.get("snapshots") or []
    if not snapshots:
        raise SystemExit("no snapshots in the manifest; pass --only <ts>")

    written = []
    for ts in snapshots:
        sdir = os.path.join(run, "routes", tag_of(ts))
        if not os.path.isdir(sdir):
            print(f"[skip] {ts}: no {tag_of(ts)}")
            continue

        grids, _, snap = PP.prepare_optimize_inputs(
            PRED_FILE, target_datetime=ts, region_k=k, region_id=region)
        coords = PP.extract_grid_coordinates(snap)
        active = coords  # every arm was routed over this same candidate set
        # One depot for the whole batch: the benchmarks place theirs at the
        # candidate centroid, so the region centroid keeps every arm on the
        # same origin (see benchmark_policies.travel_matrix).
        depot = PP.resolve_region_depot(k, region) if region else None

        routes = load_routes(sdir)
        routes = {n: r for n, r in routes.items() if r}
        print(f"\n[{ts}] grids={len(grids)}  methods={len(routes)}")

        html_p, png_p = visualize_comparison(
            routes, active, out_dir, stats=stats.get(ts, {}),
            depot_coords=depot,
            experiment_id="policy_cmp", instance_name=f"{inst}_{tag_of(ts)}",
            coord_system=args.coord, region_k=k, region_id=region, ts=ts)
        for p in (html_p, png_p):
            if p:
                print(f"   [write] {p}")
                written.append(p)

        if args.per_method:
            # One standalone pair per arm.  Same coords, same depot, same stats
            # source as the comparison panel, so a single-policy figure can be
            # read against the combined one without a scale mismatch.
            for name in sorted(routes, key=lambda n: (n in ("M1", "M6"), n)):
                res = {"route": [{"grid": e["grid"], "arrival_time": e["arrival_time"],
                                  "y_swapped": e["y_swapped"]} for e in routes[name]]}
                s = stats.get(ts, {}).get(name, {})
                res["objective"] = s.get("objective")
                res["status"] = s.get("status") or "—"
                try:
                    p = visualize_route(
                        res, active, snap, out_dir, depot_coords=depot,
                        experiment_id=f"route_{name}",
                        instance_name=f"{inst}_{tag_of(ts)}",
                        coord_system=args.coord, region_k=k, region_id=region, ts=ts,
                        note=_note(s), verbose=False)
                except Exception as exc:
                    print(f"   [warn] {name}: per-method figure failed: {exc}")
                    continue
                if p:
                    written.append(p)
            print(f"   [write] {len(routes)} per-method pairs under {out_dir}")

    print(f"\nDONE — {len(written)} file(s) under {out_dir}")
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
