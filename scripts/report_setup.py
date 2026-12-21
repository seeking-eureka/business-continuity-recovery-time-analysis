"""Shared setup for every page of the report: data, estimates and display helpers.

Each Quarto page runs in its own Python session and starts with
``sys.path.insert(0, "scripts"); from report_setup import *``. Importing this module
loads the committed CSV, checks it against the generator and computes every object
the pages quote, so all pages work from identical numbers.
"""
import hashlib
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from great_tables import GT, style, loc
from lifelines import CoxPHFitter, NelsonAalenFitter
from lifelines.statistics import proportional_hazard_test
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bcp_analysis as ba
import simulate_bcp_incidents as sim

pio.renderers.default = "notebook_connected"

TYPES = sim.TYPES
RTO = sim.RTO_TARGETS
LABELS = ba.LABELS
PALETTE = {"cyber": "#D85A30", "infrastructure": "#378ADD", "third_party": "#1D9E75"}
RGBA = {"cyber": "216,90,48", "infrastructure": "55,138,221", "third_party": "29,158,117"}
TARGET_ACHIEVEMENT = 0.80
NOTIFICATION_CAP_H = 1.5
LONG_TAIL_H = 168.0
EXCEED_H = 48.0
ALT_RTO_H = 12.0

df = ba.add_event(sim.load_incidents())

# The analysed data must be exactly what the generator produces for the stated seed.
regen = sim.simulate_incidents()
assert hashlib.sha256(sim.CSV_PATH.read_bytes()).hexdigest() == sim.csv_sha256(regen), \
    "data/bcp_incidents.csv differs from simulate_incidents(seed=42)"
DATA_HASH = hashlib.sha256(sim.CSV_PATH.read_bytes()).hexdigest()

df_inf = ba.add_event(sim.simulate_incidents(informative_censoring=True))
sweep = pd.read_csv(sim.CSV_PATH.parent / "seed_sweep.csv")

est = ba.estimator_table(df).set_index("type")
est_inf = ba.estimator_table(df_inf).set_index("type")
kmf = {t: ba.fit_km(g, LABELS[t]) for t, g in ba.type_frames(df).items()}
lr = ba.logrank(df)
pw = ba.pairwise_table(df)
cv = ba.cv_table(df).set_index("type")["cv"]

assert ((est["km_median_lo"] <= est["km_median"]) & (est["km_median"] <= est["km_median_hi"])).all()
assert est["km_p_exceed_rto"].between(0, 1).all()

# ── formatting helpers ──────────────────────────────────────────────────────
def hrs(x, d=0):
    return "not reached" if pd.isna(x) else f"{x:,.{d}f} hours"

def num(x, d=0):
    return "not reached" if pd.isna(x) else f"{x:,.{d}f}"

def pct(x, d=0):
    return f"{100 * x:.{d}f}%"

def ci_str(lo, hi, d=0, unit=""):
    return f"{num(lo, d)} to {num(hi, d)}{unit}"

def seed_band(col, d=0, scale=1.0, unit=""):
    v = sweep[col].dropna() * scale
    q = v.quantile([0.025, 0.5, 0.975])
    return f"median {q[0.5]:,.{d}f}{unit}, 95% of seeds {q[0.025]:,.{d}f} to {q[0.975]:,.{d}f}{unit}"

n_total = len(df)
n_cens = int(df["censored"].sum())
ACH = {t: ba.km_achievement(g, RTO[t]) for t, g in ba.type_frames(df).items()}
NOTE = f"Sample: {n_total} simulated incidents, {n_cens} censored (seed {sim.RNG_SEED})."

# Infrastructure: analytic probability of recovery within the RTO vs KM
infra_k, infra_scale = sim.INFRA_RECOVERY["k"], sim.INFRA_RECOVERY["scale"]
infra_analytic_8 = stats.weibull_min.cdf(RTO["infrastructure"], c=infra_k, scale=infra_scale)
infra_analytic_12 = stats.weibull_min.cdf(ALT_RTO_H, c=infra_k, scale=infra_scale)
infra_analytic_median = stats.weibull_min.median(c=infra_k, scale=infra_scale)
infra_km_12 = ba.km_achievement(df[df["incident_type"] == "infrastructure"], ALT_RTO_H)
derived = {t: ba.derived_rto(kmf[t], TARGET_ACHIEVEMENT) for t in TYPES}

cyber_p95_analytic = stats.lognorm.ppf(0.95, s=sim.CYBER_RECOVERY["sigma"], scale=np.exp(sim.CYBER_RECOVERY["mu"]))
cyber_mean_analytic = stats.lognorm.mean(s=sim.CYBER_RECOVERY["sigma"], scale=np.exp(sim.CYBER_RECOVERY["mu"]))
cyber_s168_analytic = stats.lognorm.sf(LONG_TAIL_H, s=sim.CYBER_RECOVERY["sigma"], scale=np.exp(sim.CYBER_RECOVERY["mu"]))

realised = {t: stats.spearmanr(g["outage_hours"], g["true_recovery_hours"])[0]
            for t, g in df.groupby("incident_type")}
latent_spearman = 6 / np.pi * np.arcsin(sim.COPULA_RHO / 2)

# Third-party notification what-if
tp = df[df["incident_type"] == "third_party"].copy()
known = tp["notification_hours"].notna()
cap_shift = (tp["notification_hours"] - NOTIFICATION_CAP_H).clip(lower=0).fillna(0)
tp_cap = tp.assign(recovery_hours=(tp["recovery_hours"] - cap_shift).clip(lower=0.01))
tp_post = tp.assign(recovery_hours=(tp["recovery_hours"] - tp["notification_hours"].fillna(0)).clip(lower=0.01))
tp_rto = RTO["third_party"]
tp_breach_actual = 1 - ACH["third_party"][0]
tp_breach_cap = 1 - ba.km_achievement(tp_cap, tp_rto)[0]
tp_breach_post = 1 - ba.km_achievement(tp_post, tp_rto)[0]
tp_notif_median = tp["notification_hours"].median()
tp_notif_p_over_cap = (tp.loc[known, "notification_hours"] > NOTIFICATION_CAP_H).mean()

# Cox model
cox_df = pd.DataFrame({
    "recovery_hours": df["recovery_hours"], "event": df["event"],
    "infrastructure": (df["incident_type"] == "infrastructure").astype(int),
    "third_party": (df["incident_type"] == "third_party").astype(int),
    "sev_P1": (df["severity"] == "P1").astype(int),
    "sev_P2": (df["severity"] == "P2").astype(int),
})
cph = CoxPHFitter().fit(cox_df, "recovery_hours", "event")
ph_test = proportional_hazard_test(cph, cox_df, time_transform="rank").summary
sev_counts = df.groupby(["incident_type", "severity"]).size().unstack(fill_value=0)
sev_rate = df.groupby("severity")["censored"].mean()

def show(frame, **kw):
    return (GT(frame, **kw)
            .tab_style(style=style.text(weight="bold"), locations=loc.column_labels())
            .tab_options(table_font_size="13px"))

def base_layout(fig, height=440, **kw):
    fig.update_layout(
        height=height, margin=dict(l=60, r=30, t=50, b=60),
        plot_bgcolor="white", paper_bgcolor="white",
        font_family="Source Sans Pro, sans-serif",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0), **kw)
    fig.update_xaxes(showgrid=True, gridcolor="#eeeeee")
    fig.update_yaxes(showgrid=True, gridcolor="#eeeeee")
    return fig

def with_ci(e, v, lo, hi, d=1, scale=1.0, unit=""):
    return f"{e[v] * scale:.{d}f}{unit} [{e[lo] * scale:.{d}f}, {e[hi] * scale:.{d}f}]"
