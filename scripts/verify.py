"""Baseline verification harness (P0-0): reproduces the published numbers."""
import sys
from pathlib import Path

import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import simulate_bcp_incidents as sim  # noqa: E402

TYPES = ["cyber", "infrastructure", "third_party"]

# The published report drew the data twice: the exec() of the module ran its
# __main__ block (first draw, written to the CSV), then the notebook drew again.
sim.simulate_incidents(sim.N_INCIDENTS)
df = sim.simulate_incidents(sim.N_INCIDENTS)
df["event"] = (~df["censored"]).astype(int)

print("N by type:", df["incident_type"].value_counts().reindex(TYPES).to_dict())
print("Censored by type:", df.groupby("incident_type")["censored"].sum().reindex(TYPES).to_dict())
for t in TYPES:
    s = df[df["incident_type"] == t]
    kmf = KaplanMeierFitter().fit(s["recovery_hours"], s["event"])
    print(f"{t:15s} KM median {kmf.median_survival_time_:.1f}  S(168)={float(kmf.predict(168)):.3f}"
          f"  true median {s['true_recovery_hours'].median():.1f}")
bug = multivariate_logrank_test(df["recovery_hours"], df["incident_type"], event_col=df["event"])
ok = multivariate_logrank_test(df["recovery_hours"], df["incident_type"], event_observed=df["event"])
print(f"Log-rank as coded {bug.test_statistic:.3f}; correct {ok.test_statistic:.3f}")
