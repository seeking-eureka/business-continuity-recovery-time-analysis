"""
simulate_bcp_incidents.py
─────────────────────────────────────────────────────────────────────────────
Synthetic business-continuity incident generator with known ground truth.

Every parameter below is an ILLUSTRATIVE ASSUMPTION chosen by the author. None
is calibrated to, or taken from, ENISA, Uptime Institute, Verizon DBIR or any
vendor SLA data. The study is a methods demonstration: because the true
recovery time of every incident is kept (``true_recovery_hours``), estimators
can be checked against the truth.

Columns returned
  incident_id         unique identifier
  incident_type       cyber | infrastructure | third_party
  severity            P1 | P2 | P3, from a latent impact score (see below)
  start_dt            incident start
  outage_hours        hours of customer-visible outage; never longer than the
                      true recovery time (the outage sits inside the recovery)
  recovery_hours      OBSERVED hours from incident start to full recovery, or
                      to the end of follow-up if censored: min(T, C)
  true_recovery_hours T, the pre-censoring recovery time (ground truth only)
  rto_target_hours    stated RTO for the type
  rto_met             True: recovered within the RTO. False: observed past the
                      RTO (recovered late or still open). <NA>: censored before
                      the RTO elapsed, so the outcome is unknown
  censored            True if follow-up ended before recovery (event = 0)
  notification_hours  third-party only: hours from start until the vendor
                      notified the firm; <NA> if not yet notified when
                      follow-up ended

True recovery time T (hours from incident start to full recovery)
  Cyber       Lognormal(mu=3.0, sigma=1.5)
  Infra       Weibull(shape k=1.6, scale theta=9.0); median 7.2 h
  Third-party notification N = 0.5 + Gamma(2.0, scale 0.75) plus post-
              notification recovery P = Gamma(3.0, scale 6.0); T = N + P

Outage duration (capped at T)
  Cyber Lognormal(2.5, 1.2), Infra Weibull(1.4, 6.0), Third-party
  Gamma(2.5, scale 5.0) + 2 h. Outage and recovery are linked by a Gaussian
  copula whose latent normals have correlation 0.65; this changes severity
  only, not the recovery-time results.

Severity
  A latent impact score correlated with the recovery latent (latent
  correlation 0.5) is cut at fixed shares (P1 20%, P2 35%, P3 45%), the same
  for every type. Severity effects on recovery are therefore built in.

Censoring: observed time = min(T, C); event = 1 if T <= C
  1. Snapshot truncation, always on: C <= snapshot date - start date.
  2. Non-informative (default): independent loss to follow-up,
     C ~ Exponential(mean LTFU_MEAN_HOURS[type]), independent of T.
  3. Informative (INFORMATIVE_CENSORING=True): an incident is "open when the
     data were pulled" with probability expit(a + b*log(T/median) + c*[P1]),
     rising with true duration and P1 severity; if open, it is cut at
     U(0.2, 0.95) x T.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from scipy.stats import norm

# ── global settings ──────────────────────────────────────────────────────────
RNG_SEED = 42
N_INCIDENTS = 800
OBS_START = pd.Timestamp("2020-01-01")
SNAPSHOT_DATE = pd.Timestamp("2024-06-30")
OBS_HOURS = (SNAPSHOT_DATE - OBS_START).days * 24

# Assumed incident mix and stated RTO policy (illustrative, hours)
TYPE_WEIGHTS = {"cyber": 0.40, "infrastructure": 0.35, "third_party": 0.25}
RTO_TARGETS = {"cyber": 24.0, "infrastructure": 8.0, "third_party": 24.0}
TYPES = list(TYPE_WEIGHTS)

# Recovery and outage distributions
CYBER_RECOVERY = dict(mu=3.0, sigma=1.5)
CYBER_OUTAGE = dict(mu=2.5, sigma=1.2)
INFRA_RECOVERY = dict(k=1.6, scale=9.0)
INFRA_OUTAGE = dict(k=1.4, scale=6.0)
TP_NOTIFICATION = dict(minimum=0.5, shape=2.0, scale=0.75)
TP_POST_NOTIFICATION = dict(shape=3.0, scale=6.0)
TP_OUTAGE = dict(shape=2.5, scale=5.0, offset=2.0)
OUTAGE_FLOOR = {"cyber": 0.5, "infrastructure": 0.25, "third_party": 0.5}

COPULA_RHO = 0.65          # latent correlation, outage vs recovery
SEVERITY_RHO = 0.5         # latent correlation, impact score vs recovery
SEVERITY_SHARES = {"P1": 0.20, "P2": 0.35, "P3": 0.45}

# Censoring
INFORMATIVE_CENSORING = False
LTFU_MEAN_HOURS = {"cyber": 700.0, "infrastructure": 100.0, "third_party": 250.0}
INFORMATIVE_INTERCEPT = -2.4
INFORMATIVE_LOG_DURATION = 1.0
INFORMATIVE_P1_BUMP = 0.5
OPEN_FRACTION_RANGE = (0.2, 0.95)

CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "bcp_incidents.csv"


# ── sampling helpers ─────────────────────────────────────────────────────────
def _correlated_normals(rng, n, rho):
    cov = [[1.0, rho], [rho, 1.0]]
    return rng.multivariate_normal([0.0, 0.0], cov, size=n)


def sample_lognormal(u, mu, sigma):
    return stats.lognorm.ppf(u, s=sigma, scale=np.exp(mu))


def sample_weibull(u, k, scale):
    return stats.weibull_min.ppf(u, c=k, scale=scale)


def sample_gamma(u, shape, scale, offset=0.0):
    return stats.gamma.ppf(u, a=shape, scale=scale) + offset


def _draw_type(rng, itype, n):
    """True recovery T, uncapped outage draw, notification and severity latent."""
    z = _correlated_normals(rng, n, COPULA_RHO)
    u_out, u_rec = norm.cdf(z[:, 0]), norm.cdf(z[:, 1])
    z_sev = (SEVERITY_RHO * z[:, 1]
             + np.sqrt(1 - SEVERITY_RHO**2) * rng.standard_normal(n))
    notification = np.full(n, np.nan)

    if itype == "cyber":
        outage = sample_lognormal(u_out, CYBER_OUTAGE["mu"], CYBER_OUTAGE["sigma"])
        rec = sample_lognormal(u_rec, CYBER_RECOVERY["mu"], CYBER_RECOVERY["sigma"])
    elif itype == "infrastructure":
        outage = sample_weibull(u_out, INFRA_OUTAGE["k"], INFRA_OUTAGE["scale"])
        rec = sample_weibull(u_rec, INFRA_RECOVERY["k"], INFRA_RECOVERY["scale"])
    else:
        outage = sample_gamma(u_out, TP_OUTAGE["shape"], TP_OUTAGE["scale"], TP_OUTAGE["offset"])
        notification = (TP_NOTIFICATION["minimum"]
                        + rng.gamma(TP_NOTIFICATION["shape"], TP_NOTIFICATION["scale"], n))
        post = sample_gamma(u_rec, TP_POST_NOTIFICATION["shape"], TP_POST_NOTIFICATION["scale"])
        rec = notification + post

    outage = np.minimum(np.maximum(outage, OUTAGE_FLOOR[itype]), rec)
    return pd.DataFrame({
        "incident_type": itype, "true_recovery_hours": rec, "outage_hours": outage,
        "true_notification_hours": notification, "z_sev": z_sev,
    })


def _severity(z_sev):
    u = norm.cdf(z_sev)
    p1, p2 = SEVERITY_SHARES["P1"], SEVERITY_SHARES["P2"]
    return np.where(u > 1 - p1, "P1", np.where(u > 1 - p1 - p2, "P2", "P3"))


def _apply_censoring(df, rng, informative):
    t = df["true_recovery_hours"].to_numpy()
    cap = ((SNAPSHOT_DATE - df["start_dt"]).dt.total_seconds() / 3600).to_numpy()
    if informative:
        med = df.groupby("incident_type")["true_recovery_hours"].transform("median").to_numpy()
        logit = (INFORMATIVE_INTERCEPT + INFORMATIVE_LOG_DURATION * np.log(t / med)
                 + INFORMATIVE_P1_BUMP * (df["severity"] == "P1").to_numpy())
        is_open = rng.random(len(df)) < expit(logit)
        frac = rng.uniform(*OPEN_FRACTION_RANGE, size=len(df))
        c = np.where(is_open, frac * t, np.inf)
    else:
        mean = df["incident_type"].map(LTFU_MEAN_HOURS).to_numpy()
        c = rng.exponential(mean)
    c_all = np.minimum(c, cap)
    observed = np.maximum(np.minimum(t, c_all), 0.01)
    censored = c_all < t
    reason = np.where(~censored, "none", np.where(cap <= c, "snapshot", "follow_up"))
    return observed, censored, reason


# ── assembler ────────────────────────────────────────────────────────────────
def simulate_incidents(n=N_INCIDENTS, seed=RNG_SEED, informative_censoring=INFORMATIVE_CENSORING):
    """Build the incident table. Owns its RNG: same seed, same frame."""
    rng = np.random.default_rng(seed)
    counts = {t: max(1, round(n * w)) for t, w in TYPE_WEIGHTS.items()}
    df = pd.concat([_draw_type(rng, t, counts[t]) for t in TYPES], ignore_index=True)

    df["start_dt"] = OBS_START + pd.to_timedelta(rng.uniform(0, OBS_HOURS, len(df)), unit="h")
    df["severity"] = _severity(df["z_sev"].to_numpy())
    observed, censored, reason = _apply_censoring(df, rng, informative_censoring)

    df["recovery_hours"] = observed
    df["censored"] = censored
    df["censor_reason"] = reason
    notified = df["true_notification_hours"] <= observed
    df["notification_hours"] = df["true_notification_hours"].where(notified)

    rto = df["incident_type"].map(RTO_TARGETS)
    df["rto_target_hours"] = rto
    met = pd.Series(pd.NA, index=df.index, dtype="boolean")
    met[(~censored) & (observed <= rto)] = True
    met[observed > rto] = False
    df["rto_met"] = met

    df = df.sort_values("start_dt").reset_index(drop=True)
    df.insert(0, "incident_id", [f"INC-{i:04d}" for i in range(1, len(df) + 1)])
    cols = ["incident_id", "incident_type", "severity", "start_dt", "outage_hours",
            "recovery_hours", "true_recovery_hours", "rto_target_hours", "rto_met",
            "censored", "censor_reason", "notification_hours", "true_notification_hours"]
    return df[cols]


def load_incidents(path=CSV_PATH):
    """Read the committed CSV with the dtypes the analysis expects."""
    return pd.read_csv(path, parse_dates=["start_dt"], dtype={"rto_met": "boolean"})


def csv_sha256(df):
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


# ── Table 1 from the constants ───────────────────────────────────────────────
def parameter_table():
    """Distribution assumptions by type, built from the module constants."""
    c, i, t = CYBER_RECOVERY, INFRA_RECOVERY, TP_POST_NOTIFICATION
    n = TP_NOTIFICATION
    return pd.DataFrame({
        "Incident type": ["Cyber", "Infrastructure", "Third-party"],
        "Outage distribution (capped at recovery)": [
            f"Lognormal(μ={CYBER_OUTAGE['mu']}, σ={CYBER_OUTAGE['sigma']})",
            f"Weibull(k={INFRA_OUTAGE['k']}, scale θ={INFRA_OUTAGE['scale']})",
            f"Gamma(α={TP_OUTAGE['shape']}, scale θ={TP_OUTAGE['scale']}) + {TP_OUTAGE['offset']:g} h"],
        "Recovery distribution": [
            f"Lognormal(μ={c['mu']}, σ={c['sigma']})",
            f"Weibull(k={i['k']}, scale θ={i['scale']})",
            f"{n['minimum']} h + Gamma({n['shape']}, θ={n['scale']}) notification "
            f"+ Gamma({t['shape']}, θ={t['scale']}) post-notification"],
        "RTO target (h)": [f"{RTO_TARGETS[k]:g}" for k in TYPES],
        "Share of incidents": [f"{TYPE_WEIGHTS[k]:.0%}" for k in TYPES],
        "Basis": ["Assumption"] * 3,
    })


def print_diagnostics(df):
    print(df.groupby("incident_type").agg(
        n=("incident_id", "count"), censored=("censored", "sum"),
        true_median=("true_recovery_hours", "median")).round(1).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--write-csv", action="store_true", help="write data/bcp_incidents.csv")
    ap.add_argument("--seed", type=int, default=RNG_SEED)
    ap.add_argument("--informative", action="store_true")
    a = ap.parse_args()
    data = simulate_incidents(seed=a.seed, informative_censoring=a.informative)
    print_diagnostics(data)
    if a.write_csv:
        CSV_PATH.parent.mkdir(exist_ok=True)
        data.to_csv(CSV_PATH, index=False)
        print(f"Saved {len(data)} rows to {CSV_PATH}")
