"""Seed-sensitivity sweep: rerun the whole pipeline for many seeds and cache headline numbers.

Run:  python scripts/seed_sweep.py            (writes data/seed_sweep.csv)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bcp_analysis as ba  # noqa: E402
import simulate_bcp_incidents as sim  # noqa: E402

N_SEEDS = 300
OUT = Path(__file__).resolve().parents[1] / "data" / "seed_sweep.csv"


def one_seed(seed):
    df = ba.add_event(sim.simulate_incidents(seed=seed))
    inf = ba.add_event(sim.simulate_incidents(seed=seed, informative_censoring=True))
    h = ba.headline(df)
    hi = ba.headline(inf)
    row = {"seed": seed}
    for t in sim.TYPES:
        row[f"{t}_km_median"] = h[f"{t}_km_median"]
        row[f"{t}_achievement"] = h[f"{t}_achievement"]
        row[f"{t}_true_median"] = h[f"{t}_true_median"]
    row["cyber_km_p95"] = h["cyber_km_p95"]
    row["cyber_naive_p95"] = h["cyber_naive_p95"]
    row["cyber_true_p95"] = h["cyber_true_p95"]
    row["cyber_naive_mean"] = h["cyber_naive_mean"]
    row["cyber_true_mean"] = h["cyber_true_mean"]
    row["cyber_s168_km"] = h["cyber_km_p_exceed_168"]
    row["logrank_stat"] = h["logrank_stat"]
    est = ba.estimator_table(inf).set_index("type")
    e = est.loc["cyber"]
    row["inf_cyber_naive_median_bias"] = e["naive_median"] / e["true_median"] - 1
    row["inf_cyber_km_median_bias"] = e["km_median"] / e["true_median"] - 1
    return row


if __name__ == "__main__":
    rows = [one_seed(s) for s in range(1, N_SEEDS + 1)]
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"Wrote {len(rows)} seeds to {OUT}")
