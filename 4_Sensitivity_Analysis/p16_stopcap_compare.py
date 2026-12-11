# -*- coding: utf-8 -*-
"""P=12 vs P=16 stop-cap sensitivity on the 9 snapshots that hit P-1=11.

Reads:
  * Results/temporal_rerun_40_20261210_155719/temporal_rerun40_summary.csv  (P=12)
  * Results/temporal_rerun_P16_subset_20261210_232253/temporal_rerun_P16_summary.csv
  * optional: Results/temporal_rerun_P24_subset_20261211_001144/temporal_rerun_P24_summary.csv

Writes a joined CSV + markdown snippet next to the P16 batch (does not touch
solver outputs).

Usage:
    python p16_stopcap_compare.py
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "Results")

P12 = os.path.join(RES, "temporal_rerun_40_20261210_155719",
                   "temporal_rerun40_summary.csv")
P16 = os.path.join(RES, "temporal_rerun_P16_subset_20261210_232253",
                   "temporal_rerun_P16_summary.csv")
P24 = os.path.join(RES, "temporal_rerun_P24_subset_20261211_001144",
                   "temporal_rerun_P24_summary.csv")

CAPS = {12: 11, 16: 15, 20: 19, 24: 23}


def load(path):
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("datetime"):
                out[r["datetime"]] = r
    return out


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def spearman(xs, ys):
    """Spearman rank correlation for two equal-length numeric lists."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num_ = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num_ / den if den else float("nan")


def main():
    p12, p16, p24 = load(P12), load(P16), load(P24)
    keys = sorted(p16)
    if not keys:
        sys.exit("no P16 rows found: %s" % P16)

    rows = []
    for ts in keys:
        a, b = p12.get(ts, {}), p16[ts]
        c = p24.get(ts, {})
        o12, o16, o24 = num(a.get("objective")), num(b.get("objective")), num(c.get("objective"))
        rows.append({
            "datetime": ts,
            "P12_obj": o12, "P16_obj": o16, "P24_obj": o24,
            "P16_minus_P12": None if o12 is None or o16 is None else o16 - o12,
            "P16_vs_P12_pct": None if not o12 else 100.0 * (o16 - o12) / o12,
            "P12_stops": num(a.get("num_visited")),
            "P16_stops": num(b.get("num_visited")),
            "P24_stops": num(c.get("num_visited")),
            "P12_makespan": num(a.get("makespan_hrs")),
            "P16_makespan": num(b.get("makespan_hrs")),
            "P12_gap": num(a.get("MIPGap")),
            "P16_gap": num(b.get("MIPGap")),
            "P12_time": num(a.get("elapsed_seconds")),
            "P16_time": num(b.get("elapsed_seconds")),
            "P16_status": b.get("status"),
        })

    out_csv = os.path.join(RES, "temporal_rerun_P16_subset_20261210_232253",
                           "p12_vs_p16_stopcap.csv")
    fields = list(rows[0])
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # ---- summary ----
    both = [r for r in rows if r["P12_obj"] is not None and r["P16_obj"] is not None]
    deltas = [r["P16_minus_P12"] for r in both]
    pcts = [r["P16_vs_P12_pct"] for r in both]
    print("joined snapshots:", len(rows), "| with both objectives:", len(both))
    print("P16-P12 objective: mean=%.4f  min=%.4f  max=%.4f"
          % (sum(deltas) / len(deltas), min(deltas), max(deltas)))
    print("P16 vs P12 percent: mean=%.2f%%  min=%.2f%%  max=%.2f%%"
          % (sum(pcts) / len(pcts), min(pcts), max(pcts)))
    print("P16 > P12 in %d/%d snapshots" % (sum(d > 0 for d in deltas), len(deltas)))
    print("Spearman rank corr (P12 vs P16 objectives): %.3f"
          % spearman([r["P12_obj"] for r in both], [r["P16_obj"] for r in both]))
    print("P16 hits stop cap 15: %d/%d"
          % (sum(r["P16_stops"] == CAPS[16] for r in rows), len(rows)))
    print("P12 hits stop cap 11: %d/%d"
          % (sum(r["P12_stops"] == CAPS[12] for r in rows), len(rows)))
    print("P16 certified at 1%% gap: %d/%d"
          % (sum((r["P16_gap"] is not None and r["P16_gap"] <= 1.0
                  and r["P16_status"] and "OPTIMAL" in r["P16_status"])
                 for r in rows), len(rows)))
    print("wrote", out_csv)


if __name__ == "__main__":
    main()
