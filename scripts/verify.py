"""Verification harness: build the dataset once, assert invariants, print every headline number.

Run:  python scripts/verify.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.statistics import multivariate_logrank_test
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bcp_analysis as ba  # noqa: E402
import simulate_bcp_incidents as sim  # noqa: E402

pd.set_option("display.width", 200)
TYPES = sim.TYPES


def build(informative):
    return ba.add_event(sim.simulate_incidents(informative_censoring=informative))


df = build(False)
df_inf = build(True)

# ── invariants ───────────────────────────────────────────────────────────────
assert (df["true_recovery_hours"] >= df["outage_hours"] - 1e-9).all(), "recovery < outage"
assert (df["recovery_hours"] <= df["true_recovery_hours"] + 1e-9).all(), "observed > true"
assert sim.csv_sha256(df.drop(columns="event")) == sim.csv_sha256(sim.simulate_incidents()), "same seed, different frame"
if sim.CSV_PATH.exists():
    committed = sim.CSV_PATH.read_bytes()
    assert committed == df.drop(columns="event").to_csv(index=False).encode(), \
        "data/bcp_incidents.csv differs from the regenerated primary dataset"

est = ba.estimator_table(df).set_index("type")
est_inf = ba.estimator_table(df_inf).set_index("type")
for e in (est, est_inf):
    assert ((e["km_median_lo"] <= e["km_median"]) & (e["km_median"] <= e["km_median_hi"])).all(), \
        "median CI out of order"
for t in TYPES:
    unc = df.loc[(df["incident_type"] == t) & ~df["censored"], "recovery_hours"]
    cen = df.loc[(df["incident_type"] == t) & df["censored"], "recovery_hours"]
    assert cen.max() <= 2 * unc.quantile(0.99), f"{t}: censored time above 2x p99"
    assert abs(est.loc[t, "km_median"] / est.loc[t, "true_median"] - 1) <= 0.10, f"{t}: KM median off by >10%"
bad = df[df["censored"] & (df["recovery_hours"] <= df["rto_target_hours"])]
assert bad["rto_met"].isna().all(), "censored below RTO must be NA"
assert df.loc[~df["censored"] & (df["recovery_hours"] <= df["rto_target_hours"]), "rto_met"].eq(True).all()
assert (df.loc[df["recovery_hours"] > df["rto_target_hours"], "rto_met"] == False).all()  # noqa: E712

lr = ba.logrank(df)
indep = multivariate_logrank_test(df["recovery_hours"], df["incident_type"], event_observed=df["event"])
assert lr.test_statistic == indep.test_statistic

# ── report ───────────────────────────────────────────────────────────────────
print(f"N = {len(df)}; by type {df['incident_type'].value_counts().reindex(TYPES).to_dict()}")
print(f"Censored: {df.groupby('incident_type')['censored'].sum().reindex(TYPES).to_dict()}"
      f" (informative scenario: {df_inf.groupby('incident_type')['censored'].sum().reindex(TYPES).to_dict()})")
print(f"Dataset SHA-256: {sim.csv_sha256(df.drop(columns='event'))[:16]}...")
print("\nKM median [95% CI], KM p95, 1 - S(RTO), S(168) [95% CI]")
for t in TYPES:
    e = est.loc[t]
    p95 = "not reached" if np.isnan(e["km_p95"]) else f"{e['km_p95']:.1f}"
    print(f"  {t:15s} median {e['km_median']:.1f} [{e['km_median_lo']:.1f}, {e['km_median_hi']:.1f}]  "
          f"p95 {p95}  1-S(RTO) {1 - e['km_p_exceed_rto']:.3f}  "
          f"S(168) {e['km_p_exceed_168']:.3f} [{e['km_p_exceed_168_lo']:.3f}, {e['km_p_exceed_168_hi']:.3f}]  "
          f"min S {e['km_min_s']:.3f}")
print(f"\nLog-rank (event_observed): chi2 = {lr.test_statistic:.3f}, df = {lr.degrees_of_freedom}, p = {lr.p_value:.2e}")

cols = ["true_median", "naive_median", "km_median", "true_p95", "naive_p95", "km_p95",
        "true_mean", "naive_mean"]
for name, e in [("non-informative", est), ("informative", est_inf)]:
    print(f"\nEstimators vs truth, {name} censoring")
    print(e[cols].round(1).to_string())

print("\nSpearman(outage, true recovery) by type:",
      {t: round(spearmanr(g["outage_hours"], g["true_recovery_hours"])[0], 2)
       for t, g in df.groupby("incident_type")})
print("Share of true recovery < outage: 0 (asserted)")
print("CV of true recovery:", ba.cv_table(df).round(2).set_index("type")["cv"].to_dict())
sweep = pd.read_csv(sim.CSV_PATH.parent / "seed_sweep.csv")


def band(col, d=0, k=1.0):
    q = (sweep[col].dropna() * k).quantile([0.5, 0.025, 0.975])
    return f"{q[0.5]:.{d}f} (95% of seeds {q[0.025]:.{d}f} to {q[0.975]:.{d}f})"


print("\nREADME key findings (seed 42 value; seed-sweep median and 95% range)")
print(f"  Infrastructure P(recovered within 8 h): {100 * (1 - est.loc['infrastructure', 'km_p_exceed_rto']):.0f}%;"
      f" seeds {band('infrastructure_achievement', 0, 100)}%")
print(f"  Cyber KM p95: {est.loc['cyber', 'km_p95']:.0f} h; seeds {band('cyber_km_p95')} h")
print(f"  Cyber naive mean: {est.loc['cyber', 'naive_mean']:.0f} h; true mean {est.loc['cyber', 'true_mean']:.0f} h;"
      f" seeds naive {band('cyber_naive_mean')} h, true {band('cyber_true_mean')} h")
print(f"  Third-party P(recovered within 24 h): {100 * (1 - est.loc['third_party', 'km_p_exceed_rto']):.0f}%;"
      f" seeds {band('third_party_achievement', 0, 100)}%")
print(f"  Informative censoring, cyber median bias: naive {band('inf_cyber_naive_median_bias', 0, 100)}%,"
      f" KM {band('inf_cyber_km_median_bias', 0, 100)}%")
print("\nAll assertions passed.")
