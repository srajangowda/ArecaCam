#!/usr/bin/env python3
"""ArecaCam analysis tool v0.2 (run on a laptop: pip install pandas numpy scipy)

Sub-commands
  units    assign frames to palm 'units' by time windows and take a robust per-unit count
  count    compare AI counts with ground-truth counts (MAE, RMSE, bias, R2, Bland-Altman, CCC)
  yield    calibrate harvest weight against AI counts (linear fit, leave-one-out error)
  ergo     paired comparison of head posture between two conditions (crossover study)

Input files (CSV)
  counts.csv       from hub_server.py : server_time,image,plot,pitch_deg,blur,n_bunch,mean_conf
  windows.csv      observer log       : unit_id,start,end  (ISO times, server clock)
  units.csv        output of 'units'  : unit_id,pred_count,n_frames
  ground_truth.csv field counts       : unit_id,gt_count[,harvest_kg]
  ergo.csv         posture study      : participant,condition,value  (e.g. neck extension deg)

Examples
  python3 analyze_yield.py units --counts counts.csv --windows windows.csv --out units.csv
  python3 analyze_yield.py count --units units.csv --gt ground_truth.csv
  python3 analyze_yield.py yield --units units.csv --gt ground_truth.csv
  python3 analyze_yield.py ergo  --csv ergo.csv --a conventional --b arecacam
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats


# ------------------------------------------------------------------ units
def cmd_units(a):
    c = pd.read_csv(a.counts, parse_dates=["server_time"])
    w = pd.read_csv(a.windows, parse_dates=["start", "end"])
    c["blur"] = pd.to_numeric(c["blur"], errors="coerce")
    c["pitch_deg"] = pd.to_numeric(c["pitch_deg"], errors="coerce")
    rows = []
    for _, r in w.iterrows():
        f = c[(c.server_time >= r.start) & (c.server_time <= r.end)]
        n_all = len(f)
        f = f[(f.blur.isna()) | (f.blur >= a.blur_min)]        # drop blurred frames
        if a.pitch_min is not None:
            f = f[f.pitch_deg.isna() | ((f.pitch_deg >= a.pitch_min) & (f.pitch_deg <= a.pitch_max))]
        rows.append({"unit_id": r.unit_id, "pred_count": float(f.n_bunch.median()) if len(f) else np.nan,
                     "n_frames": len(f), "n_frames_raw": n_all})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False))
    print("\nunits without usable frames:", int(out.pred_count.isna().sum()))


# ------------------------------------------------------------------ helpers
def load_pairs(units, gt, col="gt_count"):
    u, g = pd.read_csv(units), pd.read_csv(gt)
    d = u.merge(g, on="unit_id").dropna(subset=["pred_count", col])
    if len(d) < 3:
        raise SystemExit("need at least 3 matched units (found %d)" % len(d))
    return d


def lins_ccc(x, y):
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(ddof=0), y.var(ddof=0)
    cov = ((x - mx) * (y - my)).mean()
    return 2 * cov / (vx + vy + (mx - my) ** 2)


# ------------------------------------------------------------------ count
def cmd_count(a):
    d = load_pairs(a.units, a.gt)
    p, g = d.pred_count.to_numpy(float), d.gt_count.to_numpy(float)
    err = p - g
    n = len(d)
    mae, rmse, bias = np.abs(err).mean(), np.sqrt((err ** 2).mean()), err.mean()
    nz = g > 0
    mape = (np.abs(err[nz]) / g[nz]).mean() * 100 if nz.any() else np.nan
    r2 = np.corrcoef(p, g)[0, 1] ** 2
    slope, icpt, *_ = stats.linregress(g, p)
    sd = err.std(ddof=1)
    boot = [np.abs(err[np.random.randint(0, n, n)]).mean() for _ in range(2000)]
    print("COUNT AGREEMENT (AI vs ground truth), n = %d units" % n)
    print("  MAE            : %.2f bunches (95%% bootstrap CI %.2f to %.2f)" %
          (mae, *np.percentile(boot, [2.5, 97.5])))
    print("  RMSE           : %.2f" % rmse)
    print("  Bias (AI - GT) : %+.2f  (+ = AI over-counts)" % bias)
    print("  MAPE           : %.1f %%" % mape)
    print("  R2             : %.3f" % r2)
    print("  Fit AI = a + b*GT : b = %.2f, a = %.2f" % (slope, icpt))
    print("  Lin's CCC      : %.3f" % lins_ccc(p, g))
    print("  Bland-Altman   : bias %+.2f, limits of agreement %.2f to %.2f" %
          (bias, bias - 1.96 * sd, bias + 1.96 * sd))
    print("  Within +/-1 bunch: %.0f %% of units" % (100 * (np.abs(err) <= 1).mean()))


# ------------------------------------------------------------------ yield
def cmd_yield(a):
    d = load_pairs(a.units, a.gt, col="harvest_kg")
    x, y = d.pred_count.to_numpy(float), d.harvest_kg.to_numpy(float)
    n = len(d)
    res = stats.linregress(x, y)
    loo = []
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        s = stats.linregress(x[m], y[m])
        loo.append(y[i] - (s.intercept + s.slope * x[i]))
    loo = np.array(loo)
    print("YIELD CALIBRATION: harvest_kg = a + b * AI_count, n = %d" % n)
    print("  b = %.3f kg per counted bunch (SE %.3f), a = %.3f kg" % (res.slope, res.stderr, res.intercept))
    print("  R2 = %.3f   p = %.4g" % (res.rvalue ** 2, res.pvalue))
    print("  Leave-one-out RMSE = %.3f kg   MAE = %.3f kg" % (np.sqrt((loo ** 2).mean()), np.abs(loo).mean()))
    if a.palms_per_ha:
        per_palm = res.intercept + res.slope * x.mean()
        print("  Mean predicted per palm = %.2f kg -> %.0f kg/ha at %d palms/ha (illustration)" %
              (per_palm, per_palm * a.palms_per_ha, a.palms_per_ha))
    print("  Caution: calibrate per variety/site/season; validate on plots not used for the fit.")


# ------------------------------------------------------------------ ergonomics
def cmd_ergo(a):
    d = pd.read_csv(a.csv)
    wide = d.pivot_table(index="participant", columns="condition", values="value", aggfunc="mean")
    wide = wide[[a.a, a.b]].dropna()
    x, y = wide[a.a].to_numpy(float), wide[a.b].to_numpy(float)
    diff = y - x
    n = len(diff)
    if n < 3:
        raise SystemExit("need at least 3 complete participants (found %d)" % n)
    t, p = stats.ttest_rel(y, x)
    try:
        w, pw = stats.wilcoxon(diff)
    except ValueError:
        w, pw = np.nan, np.nan
    dz = diff.mean() / diff.std(ddof=1)
    ci = stats.t.interval(0.95, n - 1, loc=diff.mean(), scale=stats.sem(diff))
    print("PAIRED COMPARISON %s vs %s, n = %d participants" % (a.b, a.a, n))
    print("  mean %s = %.2f   mean %s = %.2f" % (a.a, x.mean(), a.b, y.mean()))
    print("  mean difference (%s - %s) = %+.2f  95%% CI %.2f to %.2f" % (a.b, a.a, diff.mean(), *ci))
    print("  paired t = %.2f (p = %.4g); Wilcoxon p = %.4g" % (t, p, pw))
    print("  effect size Cohen's dz = %.2f" % dz)
    print("  Note: small samples; report all participants, check order effects (crossover).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("units"); u.add_argument("--counts", required=True)
    u.add_argument("--windows", required=True); u.add_argument("--out", default="units.csv")
    u.add_argument("--blur-min", dest="blur_min", type=float, default=50.0)
    u.add_argument("--pitch-min", dest="pitch_min", type=float, default=None)
    u.add_argument("--pitch-max", dest="pitch_max", type=float, default=90.0)
    for nme in ("count", "yield"):
        s = sub.add_parser(nme); s.add_argument("--units", required=True); s.add_argument("--gt", required=True)
        if nme == "yield":
            s.add_argument("--palms-per-ha", dest="palms_per_ha", type=int, default=0)
    e = sub.add_parser("ergo"); e.add_argument("--csv", required=True)
    e.add_argument("--a", required=True); e.add_argument("--b", required=True)
    a = ap.parse_args()
    {"units": cmd_units, "count": cmd_count, "yield": cmd_yield, "ergo": cmd_ergo}[a.cmd](a)


if __name__ == "__main__":
    main()
