# When the Clock Starts Ticking: A Survival Analysis of Business Continuity Recovery Times

> A simulation study of RTO achievement across cyber, infrastructure and third-party incidents

**Author:** Patrick Lefler </br>
**Published:** April 14, 2026 <br/>
**Rendered:** http://seeking-eureka.com/business-continuity-recovery-time-analysis/

## Project Introduction

> Uses simulated incidents with known true recovery times to show how Kaplan-Meier survival analysis compares with naive mean-based RTO reporting when some incidents are still open at the snapshot date.

## Overview

Most business continuity programs report recovery performance as a mean recovery time against a stated RTO. This project simulates 800 incidents across three categories (cyber, infrastructure, third-party), keeps each incident's true recovery time, applies right-censoring, and compares naive estimates with the Kaplan-Meier estimator against the truth.

All parameters are illustrative assumptions of the author. They are not calibrated to ENISA, Uptime Institute, Verizon DBIR or any vendor data. The study is a methods demonstration; it makes no claim about how real incidents behave.

## Tech Stack

- **Language:** Python 3.12
- **Framework:** [Quarto](https://quarto.org/) 1.8 or later
- **Libraries:** pandas, numpy, scipy, lifelines, plotly, great_tables (pinned in `requirements.txt`)
- **Output:** Quarto website (5 pages) in `docs/`

## How to reproduce

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python scripts/verify.py        # builds the data, asserts invariants, prints headline numbers
quarto render                   # renders docs/ (set QUARTO_PYTHON to .venv/bin/python if needed)
```

To regenerate the data or the seed sweep: `python scripts/simulate_bcp_incidents.py --write-csv` and `python scripts/seed_sweep.py`. Run the tests with `python -m pytest tests`.

## Repository Structure

```
├── .github/workflows/ci.yml   # pytest and verify.py on push
├── CHANGELOG.md               # fixes made after the critical review
├── LICENSE
├── README.md
├── _brand.yml
├── _quarto.yml
├── assets/images/             # logo and favicon
├── data/                      # synthetic incidents and the seed sweep
├── data.qmd                   # Data: simulation design and censoring
├── docs/                      # rendered site (generated)
├── findings.qmd               # Findings: achievement, derived RTOs, conclusions
├── index.qmd                  # Overview
├── license.qmd
├── reproducibility.qmd        # Reproducibility
├── requirements.txt
├── scripts/                   # simulator, analysis helpers, report_setup.py, verify.py, seed_sweep.py
├── survival.qmd               # Survival: KM curves, tests, ground-truth check
├── tests/                     # pytest suite
├── theme.scss
└── verification.txt           # verify.py output
```

## Key Findings

Values are for seed 42; ranges give the median and 95% range over 300 seeds (source: `verification.txt` (copied to `docs/`)).

- **Infrastructure.** The probability of recovering within the 8-hour RTO is 55% (seeds: 56%, 51 to 62%). This follows from the chosen Weibull parameters and RTO, not from any mechanism in the data.
- **Cyber.** The Kaplan-Meier 95th percentile is 161 hours (seeds: 233 hours, 163 to 342). The naive mean of completed incidents is 40 hours against a true mean of 50 hours (seeds: 44 against 60 hours). Single-seed tail figures are unreliable.
- **Third-party.** The probability of recovering within the 24-hour RTO is 74% (seeds: 71%, 64 to 77%). Capping vendor notification at 90 minutes changes the breach probability only slightly, so notification is a small lever in this simulation.
- **Method.** When open incidents skew long and severe, the naive cyber median is biased low (seeds: -23%, -33 to -13%); the Kaplan-Meier median is closer (seeds: 3%, 0 to 13%) but not unbiased. With independent censoring the two agree closely on medians.

## License

This project is licensed under the MIT License. See the LICENSE file for details.

## Contact

Patrick Lefler — [LinkedIn](https://www.linkedin.com/in/patricklefler/) | [Website](https://seeking-eureka.com) | [Substack](https://substack.com/@pflefler)
