# -*- coding: utf-8 -*-
"""Produce the paper-ready cross-time-point table.

Two layouts are emitted automatically:
  * 40-snapshot design (hours subset of 07/11/15/18): All + one column per block
  * legacy 24h design: All + Daytime + Night

Usage
-----
    python temporal_table.py                 # latest temporal_rerun_* batch
    python temporal_table.py <batch_dir>     # explicit batch

Outputs (inside the batch directory)
------------------------------------
temporal_paper_table.csv      per-snapshot rows, machine readable
temporal_paper_table.md       Markdown table + summary (for the results doc)
temporal_paper_table.tex      LaTeX table
temporal_paper_table_blocks.csv   block summary, machine readable
"""
import glob
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if len(sys.argv) > 1:
    batch = os.path.abspath(sys.argv[1])
else:
    cands = sorted(glob.glob(os.path.join(HERE, "Results", "temporal_rerun_*")))
    if not cands:
        sys.exit("no temporal_rerun_* batch found")
    batch = cands[-1]

csvs = sorted(glob.glob(os.path.join(batch, "temporal_rebuilt_*.csv")))
if not csvs:
    sys.exit("no temporal_rebuilt_*.csv in %s; run temporal_rebuild.py first" % batch)
src = csvs[-1]
df = pd.read_csv(src)
print("batch:", os.path.basename(batch))
print("source:", os.path.basename(src))

df["dt"] = pd.to_datetime(df["datetime"], format="%Y%m%d_%H%M")
df["hour"] = df.dt.dt.hour
for c in ["objective", "elapsed_seconds", "MIPGap", "num_visited",
          "total_swaps", "makespan_hrs"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
df["ok"] = df["objective"].notna()

hours = sorted(df["hour"].dropna().astype(int).unique())
four_block = set(hours).issubset({7, 11, 15, 18})
print("hours present:", hours, "| layout:", "4-block" if four_block else "day/night")


def ms(x):
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return "-"
    if len(x) == 1:
        return "%.3f" % x.iloc[0]
    return "%.3f $\\pm$ %.3f" % (x.mean(), x.std(ddof=1))


def blk(d):
    d = d[d["ok"]]
    o = d["objective"]
    t = d["elapsed_seconds"]
    g = d["MIPGap"]
    v = d["num_visited"]
    s = d["total_swaps"]
    m = d["makespan_hrs"]
    return dict(
        n=len(d),
        obj=ms(o),
        t=ms(t),
        gap="%.3f" % g.mean() if len(g) else "-",
        gaps="%.2f" % g.max() if len(g) else "-",
        visit=ms(v),
        swaps=ms(s),
        makespan=ms(m),
        cv=(t.std(ddof=1) / t.mean()) if len(t) > 1 and t.mean() else float("nan"),
    )


if four_block:
    blocks = {"All": df, "07:00": df[df.hour == 7], "11:00": df[df.hour == 11],
              "15:00": df[df.hour == 15], "18:00": df[df.hour == 18]}
else:
    df["period"] = df["hour"].apply(lambda h: "Daytime" if 7 <= h <= 22 else "Night")
    blocks = {"All": df,
              "Daytime": df[df.period == "Daytime"],
              "Night": df[df.period == "Night"]}

rows = {k: blk(v) for k, v in blocks.items()}
row_keys = [("n", "n"), ("obj", "Objective"), ("t", "Solve time (s)"),
            ("gap", "MIP gap mean (\\%)"), ("gaps", "MIP gap max (\\%)"),
            ("visit", "Visited grids"), ("swaps", "Swap quantity"),
            ("makespan", "Makespan (h)")]

# ---------------- printed table ----------------
labels = list(blocks.keys())
hdr = ["Metric"] + ["%s (n=%d)" % (k, rows[k]["n"]) for k in labels]
print("\n=== PAPER TABLE ===")
print(" | ".join(hdr))
print(" | ".join(["---"] * len(hdr)))
for key, label in row_keys:
    print(" | ".join([label] + [str(rows[k][key]) for k in labels]))

# ---------------- Markdown ----------------
md = []
md.append("# Cross-time-point paper table\n")
md.append("Source: `%s`  " % os.path.basename(src))
md.append("Batch: `%s`\n" % os.path.basename(batch))
md.append("| " + " | ".join(hdr) + " |")
md.append("|" + "|".join(["---"] * len(hdr)) + "|")
for key, label in row_keys:
    md.append("| " + " | ".join([label] + [str(rows[k][key]) for k in labels]) + " |")
md.append("")

ok = df[df.ok]
md.append("## Run summary\n")
md.append("- Snapshots solved: **%d / %d** (%.1f%%)"
          % (len(ok), len(df), 100.0 * len(ok) / len(df)))
if len(ok):
    md.append("- Objective range: %.4f – %.4f (mean %.4f, SD %.4f)"
              % (ok.objective.min(), ok.objective.max(),
                 ok.objective.mean(), ok.objective.std(ddof=1)))
    md.append("- Solve time: mean %.1f s, SD %.1f s, min %.1f s, max %.1f s"
              % (ok.elapsed_seconds.mean(), ok.elapsed_seconds.std(ddof=1),
                 ok.elapsed_seconds.min(), ok.elapsed_seconds.max()))
    md.append("- MIP gap: mean %.4f%%, max %.4f%%"
              % (ok.MIPGap.mean(), ok.MIPGap.max()))
    md.append("- Time-limit hits (>= 1199 s): %d"
              % int((ok.elapsed_seconds >= 1199).sum()))
    best = ok.loc[ok.objective.idxmax()]
    worst = ok.loc[ok.objective.idxmin()]
    md.append("- Best: `%s` (obj %.4f); worst: `%s` (obj %.4f)"
              % (best["dt"].strftime("%Y/%m/%d %H:%M"), best.objective,
                 worst["dt"].strftime("%Y/%m/%d %H:%M"), worst.objective))
md.append("")

# ---------------- LaTeX ----------------
tex = []
tex.append("\\begin{tabular}{l" + "c" * len(labels) + "}")
tex.append("\\hline")
tex.append(" & ".join(hdr) + " \\\\")
tex.append("\\hline")
for key, label in row_keys:
    tex.append(" & ".join([label] + [str(rows[k][key]) for k in labels]) + " \\\\")
tex.append("\\hline")
tex.append("\\end{tabular}")
tex = "\n".join(tex) + "\n"

# ---------------- write artifacts ----------------
df.drop(columns=["dt", "ok", "period"], errors="ignore").to_csv(
    os.path.join(batch, "temporal_paper_table.csv"), index=False,
    encoding="utf-8-sig")

summary = pd.DataFrame([{"block": k, **v} for k, v in rows.items()])
summary.to_csv(os.path.join(batch, "temporal_paper_table_blocks.csv"),
               index=False, encoding="utf-8-sig")

with open(os.path.join(batch, "temporal_paper_table.md"), "w",
          encoding="utf-8-sig") as f:
    f.write("\n".join(md))

with open(os.path.join(batch, "temporal_paper_table.tex"), "w",
          encoding="utf-8-sig") as f:
    f.write(tex)

print("\nsuccess rate: %d/%d = %.1f%%" % (len(ok), len(df), 100.0 * len(ok) / len(df)))
print("solve-time CV (all): %.3f" % rows["All"]["cv"])
print("solve-time range   : %.1f - %.1f s"
      % (df.elapsed_seconds.min(), df.elapsed_seconds.max()))
print("objective range    : %.3f - %.3f"
      % (df.objective.min(), df.objective.max()))
print("max MIP gap        : %.4f%%" % df.MIPGap.max())
print("time-limit hits    : %d" % int((df.elapsed_seconds >= 1199).sum()))
print("\nwrote temporal_paper_table.{csv,md,tex} and temporal_paper_table_blocks.csv")
