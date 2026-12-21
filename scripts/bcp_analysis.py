"""Shared survival-analysis helpers used by verify.py, seed_sweep.py and the report."""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test, pairwise_logrank_test
from lifelines.utils import median_survival_times, qth_survival_times

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate_bcp_incidents import RTO_TARGETS, TYPES  # noqa: E402

LABELS = {"cyber": "Cyber", "infrastructure": "Infrastructure", "third_party": "Third-party"}


def add_event(df):
    df = df.copy()
    df["event"] = (~df["censored"]).astype(int)
    return df


def fit_km(sub, label=None):
    return KaplanMeierFitter().fit(sub["recovery_hours"], sub["event"], label=label)


def km_quantile(kmf, q):
    """Time at which S(t) first reaches q; NaN when the curve never gets there."""
    t = float(qth_survival_times(q, kmf.survival_function_.iloc[:, 0]))
    return np.nan if np.isinf(t) else t


def km_quantile_ci(kmf, q):
    """95% CI for the q-th survival time from the confidence band, ordered (lo, hi)."""
    band = kmf.confidence_interval_
    ci = np.array([float(qth_survival_times(q, band.iloc[:, j])) for j in (0, 1)])
    ci[np.isinf(ci)] = np.nan
    return float(ci[0]), float(ci[1])


def km_median_ci(kmf):
    """Median with its 95% CI via lifelines (replaces the custom, reversed helper)."""
    ci = median_survival_times(kmf.confidence_interval_).iloc[0].to_numpy(float)
    ci[np.isinf(ci)] = np.nan
    return float(kmf.median_survival_time_), float(ci[0]), float(ci[1])


def km_surv_at(kmf, t):
    """S(t) with its 95% CI, as (estimate, lower, upper)."""
    ci = kmf.confidence_interval_
    i = ci.index.searchsorted(t, side="right") - 1
    if i < 0:
        return 1.0, 1.0, 1.0
    return float(kmf.survival_function_.iloc[i, 0]), float(ci.iloc[i, 0]), float(ci.iloc[i, 1])


def km_achievement(sub, rto):
    """1 - S(RTO) with 95% CI: probability of recovery within the RTO."""
    if len(sub) == 0 or sub["event"].sum() == 0:
        return np.nan, np.nan, np.nan
    s, lo, hi = km_surv_at(fit_km(sub), rto)
    return 1 - s, 1 - hi, 1 - lo


def type_frames(df):
    return {t: df[df["incident_type"] == t] for t in TYPES}


def estimator_table(df):
    """Truth, naive (uncensored rows only) and Kaplan-Meier estimates by type."""
    rows = []
    for t, sub in type_frames(df).items():
        rto = RTO_TARGETS[t]
        T = sub["true_recovery_hours"]
        unc = sub.loc[~sub["censored"], "recovery_hours"]
        kmf = fit_km(sub)
        med, med_lo, med_hi = km_median_ci(kmf)
        p95 = km_quantile(kmf, 0.05)
        p95_lo, p95_hi = km_quantile_ci(kmf, 0.05)
        s_rto = km_surv_at(kmf, rto)
        s168 = km_surv_at(kmf, 168.0)
        rows.append(dict(
            type=t, n=len(sub), censored=int(sub["censored"].sum()),
            true_mean=T.mean(), true_median=T.median(), true_p95=T.quantile(0.95),
            true_p_exceed_rto=(T > rto).mean(), true_p_exceed_168=(T > 168).mean(),
            naive_mean=unc.mean(), naive_median=unc.median(), naive_p95=unc.quantile(0.95),
            naive_p_exceed_rto=(unc > rto).mean(), naive_p_exceed_168=(unc > 168).mean(),
            km_median=med, km_median_lo=med_lo, km_median_hi=med_hi,
            km_p95=p95, km_p95_lo=p95_lo, km_p95_hi=p95_hi,
            km_p_exceed_rto=s_rto[0], km_p_exceed_rto_lo=s_rto[1], km_p_exceed_rto_hi=s_rto[2],
            km_p_exceed_168=s168[0], km_p_exceed_168_lo=s168[1], km_p_exceed_168_hi=s168[2],
            km_min_s=float(kmf.survival_function_.iloc[:, 0].min()),
        ))
    return pd.DataFrame(rows)


def logrank(df):
    """Multivariate log-rank test using the event indicator."""
    return multivariate_logrank_test(df["recovery_hours"], df["incident_type"],
                                     event_observed=df["event"])


def holm(p):
    """Holm step-down adjustment of a sequence of p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def pairwise_table(df):
    res = pairwise_logrank_test(df["recovery_hours"], df["incident_type"],
                                event_observed=df["event"]).summary.reset_index()
    res.columns = ["a", "b", "test_statistic", "p", "neg_log2_p"]
    res["p_holm"] = holm(res["p"])
    return res


def km_by_type_severity(df):
    """KM achievement 1 - S(RTO) with CI by type and severity."""
    rows = []
    for t in TYPES:
        for sev in ["P1", "P2", "P3"]:
            sub = df[(df["incident_type"] == t) & (df["severity"] == sev)]
            a, lo, hi = km_achievement(sub, RTO_TARGETS[t])
            rows.append(dict(type=t, severity=sev, n=len(sub), achievement=a, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def cv_table(df):
    rows = []
    for t, sub in type_frames(df).items():
        T = sub["true_recovery_hours"]
        rows.append(dict(type=t, cv=T.std() / T.mean()))
    return pd.DataFrame(rows)


def derived_rto(kmf, target=0.8):
    """Time at which the KM estimate of P(recovered) first reaches the target, with CI."""
    q = 1 - target
    return km_quantile(kmf, q), *km_quantile_ci(kmf, q)


def headline(df):
    """Every number quoted in the narrative, by name."""
    d = add_event(df) if "event" not in df else df
    est = estimator_table(d).set_index("type")
    out = {}
    for t in TYPES:
        e = est.loc[t]
        out[f"{t}_n"] = int(e["n"])
        out[f"{t}_censored"] = int(e["censored"])
        for k in ["km_median", "km_median_lo", "km_median_hi", "km_p95", "naive_p95", "naive_mean",
                  "true_median", "true_p95", "true_mean", "km_p_exceed_rto", "km_p_exceed_168"]:
            out[f"{t}_{k}"] = float(e[k])
        out[f"{t}_achievement"] = 1 - float(e["km_p_exceed_rto"])
    out["logrank_stat"] = float(logrank(d).test_statistic)
    return out
