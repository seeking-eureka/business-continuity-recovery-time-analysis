import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bcp_analysis as ba  # noqa: E402
import simulate_bcp_incidents as sim  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return ba.add_event(sim.simulate_incidents())


def test_same_seed_identical_frame():
    pd.testing.assert_frame_equal(sim.simulate_incidents(), sim.simulate_incidents())


def test_different_seed_differs():
    assert not sim.simulate_incidents(seed=1).equals(sim.simulate_incidents(seed=2))


def test_observed_not_above_true_for_censored(df):
    c = df[df["censored"]]
    assert (c["recovery_hours"] < c["true_recovery_hours"]).all()
    assert (df["recovery_hours"] <= df["true_recovery_hours"] + 1e-9).all()


def test_recovery_at_least_outage(df):
    assert (df["true_recovery_hours"] >= df["outage_hours"] - 1e-9).all()


@pytest.mark.parametrize("informative", [False, True])
def test_censored_fraction_in_range(informative):
    d = sim.simulate_incidents(informative_censoring=informative)
    assert 0.04 <= d["censored"].mean() <= 0.20


def test_km_median_ci_ordered(df):
    for _, sub in ba.type_frames(df).items():
        med, lo, hi = ba.km_median_ci(ba.fit_km(sub))
        assert lo <= med <= hi


def test_logrank_uses_event_observed(df):
    assert "event_observed" in inspect.getsource(ba.logrank)
    with_events = ba.logrank(df).test_statistic
    all_events = ba.logrank(df.assign(event=1)).test_statistic
    assert with_events != all_events


def test_rto_met_na_for_censored_below_rto(df):
    below = df["censored"] & (df["recovery_hours"] <= df["rto_target_hours"])
    assert below.any() and df.loc[below, "rto_met"].isna().all()
    assert df.loc[df["recovery_hours"] > df["rto_target_hours"], "rto_met"].eq(False).all()


def test_committed_csv_matches_generator():
    expected = sim.simulate_incidents().to_csv(index=False).encode()
    assert sim.CSV_PATH.read_bytes() == expected


def test_holm_monotone_and_bounded():
    adj = ba.holm([0.01, 0.04, 0.03])
    assert (adj >= [0.01, 0.04, 0.03]).all() and (adj <= 1).all()


def test_notification_only_third_party(df):
    assert df.loc[df["incident_type"] != "third_party", "notification_hours"].isna().all()
