# -*- coding: utf-8 -*-
"""Price one swap on every grid: the model's Omega against the paired DES realisation.

Reports the correlation between the two, the overlap of their top-ranked grids,
and a per-grid time profile (``--profile-grid``).

Usage
-----
    python diagnose_model_vs_des.py --k 20 --region R06 --ts "2025/10/26 17:00"
    python diagnose_model_vs_des.py --k 20 --region R06 --ts "2025/10/26 17:00" --profile-grid 8940e354937ffff --n-rep 800
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "3_Optimization"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

import Pre_Process as PP
import des_route_eval as DES
import main_heuristic as H
from Grid_Utility import calculate_operational_utility

PRED_FILE = os.path.join(ROOT, "2_Training", "Training_Results",
                         "20260727_115935", "prediction_CB_Hurdle.csv")
P_INTERVALS = 12          # same as policy_comparison.P_INT
C_MAX, T_TOTAL, SWAP_C = 20, 1.0, 0.02


def right_round_step(t, tau_list):
    """Smallest breakpoint index with tau >= t (matches main_heuristic)."""
    idx = int(np.searchsorted(np.asarray(tau_list, dtype=float), float(t), side="left"))
    return None if idx >= len(tau_list) else idx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("Usage\n-----\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--region", default="R01")
    ap.add_argument("--ts", default="2025/10/25 07:00")
    ap.add_argument("--u", type=float, default=0.3,
                    help="arrival time (hours) at which every single swap is priced")
    ap.add_argument("--n-rep", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261003)
    ap.add_argument("--profile-grid", default=None,
                    help="instead of the cross-section, sweep the arrival time u for "
                         "ONE grid and print the model's value against the realised one")
    args = ap.parse_args(argv)

    grids, gp, snap = PP.prepare_optimize_inputs(
        PRED_FILE, target_datetime=args.ts, region_k=args.k, region_id=args.region)
    theta_soon = gp[grids[0]]["theta_soon"]
    theta_normal = gp[grids[0]]["theta_normal"]

    # ---- the model's price for one swap at each grid ----------------------
    Omega, tau = PP.generate_offline_utility_matrix(
        grids, C_MAX, T_TOTAL, P_INTERVALS, gp, calculate_operational_utility,
        y_levels=H.Y_LEVELS)

    if args.profile_grid:
        g = args.profile_grid
        if g not in Omega:
            raise SystemExit(f"{g} is not in this instance")
        p = gp[g]
        print("\n" + "=" * 74)
        print(f"  time profile of ONE swap  |  grid {g}  @ {args.ts}")
        print(f"  n_low={p['n_low']:.0f}  n_soon={p['n_soon']:.0f}  n_normal={p['n_normal']:.0f}"
              f"  rho={p['rho']:.2f}  lam={p['lam']:.2f}")
        print("=" * 74)
        print(f"  {'u (h)':>7}{'model Omega':>14}{'realised':>11}{'+/-':>9}{'ratio':>9}")
        for u in (0.05, 0.15, 0.30, 0.45, 0.60, 0.75, 0.85, 0.95):
            s = right_round_step(u, tau)
            mv = max(Omega[g][y][s] for y in H.Y_LEVELS) if s is not None else 0.0
            ev = DES.evaluate_paired(gp, {"NONE": [], "X": [(g, u, 1)]},
                                     T_TOTAL, theta_soon, theta_normal,
                                     n_rep=args.n_rep, seed=args.seed, dt=0.005)
            rv = ev["served_quality"]["X"]["paired_delta"]
            ci = ev["served_quality"]["X"]["paired_ci95"]
            print(f"  {u:>7.2f}{mv:>14.4f}{rv:>11.4f}{ci:>9.4f}"
                  f"{(rv / mv if mv > 1e-9 else float('nan')):>9.3f}")
        return 0

    s_idx = right_round_step(args.u, tau)
    if s_idx is None:
        raise SystemExit(f"u={args.u} is past the end of the horizon")
    model_val = np.array([max(Omega[g][y][s_idx] for y in H.Y_LEVELS) for g in grids])

    # ---- what the DES actually realises for that same swap ----------------
    routes = {"NONE": []}
    for g in grids:
        routes[g] = [(g, args.u, 1)]
    print(f"pricing {len(grids)} single-swap routes at u={args.u}h "
          f"x {args.n_rep} reps (CRN)...", flush=True)
    ev = DES.evaluate_paired(gp, routes, T_TOTAL, theta_soon, theta_normal,
                             n_rep=args.n_rep, seed=args.seed, dt=0.005)
    realised = np.array([ev["served_quality"][g]["paired_delta"] for g in grids])
    realised_ci = np.array([ev["served_quality"][g]["paired_ci95"] for g in grids])

    n_low = np.array([gp[g]["n_low"] for g in grids])
    n_serv = np.array([gp[g]["n_soon"] + gp[g]["n_normal"] for g in grids])
    lam = np.array([gp[g]["lam"] for g in grids])
    rho = np.array([gp[g]["rho"] for g in grids])

    # ---- correlation, overall and per regime ------------------------------
    def corr(a, b, mask=None):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if mask is not None:
            a, b = a[mask], b[mask]
        if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return float("nan"), int(a.size)
        return float(np.corrcoef(a, b)[0, 1]), int(a.size)

    print("\n" + "=" * 78)
    print(f"  instance k{args.k} {args.region} @ {args.ts}   grids={len(grids)}")
    print(f"  model price  = max_y Omega[g][y][s(u={args.u})]      (fluid ODE)")
    print("  realised     = paired DES delta of served_quality vs do-nothing")
    print("=" * 78)

    r_all, n_all = corr(model_val, realised)
    print(f"\n  Pearson r (model vs realised), all grids : {r_all:+.3f}   (n={n_all})")
    for label, mask in (("grids with n_low > 0   ", n_low > 0),
                        ("grids with n_low == 0  ", n_low == 0),
                        ("thin demand (lam <= median)", lam <= np.median(lam)),
                        ("thick demand (lam > median)", lam > np.median(lam))):
        r, n = corr(model_val, realised, mask)
        print(f"  {label}                  : r = {r:+.3f}   (n={n})")

    # ---- how much of the model price is ever collected --------------------
    pos = model_val > 1e-9
    if pos.any():
        frac = np.clip(realised[pos] / model_val[pos], -2.0, 2.0)
        print(f"\n  Realised / model price (grids the model prices > 0, n={pos.sum()}):")
        print(f"     mean {frac.mean():+.3f}   median {np.median(frac):+.3f}   "
              f"min {frac.min():+.3f}   max {frac.max():+.3f}")
        print(f"     grids where the model prices a swap > 0 but the DES realises <= 0: "
              f"{int((realised[pos] <= 0).sum())} / {int(pos.sum())}")

    # ---- the grids the model likes most vs what they actually deliver -----
    order = np.argsort(-model_val)
    print("\n  Top-8 grids by MODEL price:")
    print(f"     {'grid':<18}{'model':>9}{'realised':>10}{'+/-':>8}{'n_low':>7}"
          f"{'n_serv':>7}{'lam':>7}{'rho':>7}")
    for i in order[:8]:
        print(f"     {grids[i]:<18}{model_val[i]:>9.4f}{realised[i]:>10.4f}"
              f"{realised_ci[i]:>8.4f}{n_low[i]:>7.0f}{n_serv[i]:>7.0f}"
              f"{lam[i]:>7.2f}{rho[i]:>7.2f}")
    order2 = np.argsort(-realised)
    print("\n  Top-8 grids by REALISED value:")
    print(f"     {'grid':<18}{'model':>9}{'realised':>10}{'+/-':>8}{'n_low':>7}"
          f"{'n_serv':>7}{'lam':>7}{'rho':>7}")
    for i in order2[:8]:
        print(f"     {grids[i]:<18}{model_val[i]:>9.4f}{realised[i]:>10.4f}"
              f"{realised_ci[i]:>8.4f}{n_low[i]:>7.0f}{n_serv[i]:>7.0f}"
              f"{lam[i]:>7.2f}{rho[i]:>7.2f}")

    overlap = len(set(np.array(grids)[order[:8]]) & set(np.array(grids)[order2[:8]]))
    print(f"\n  Overlap between the model's top-8 and reality's top-8: {overlap}/8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
