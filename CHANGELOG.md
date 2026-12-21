# Changelog

## feature/website

- Single page converted to a five-page Quarto website: Overview, Data, Survival, Findings, Reproducibility, with a left sidebar, logo and favicon.
- Shared setup moved to `scripts/report_setup.py`, imported by every page.
- Reproducibility page built from the standard template (Quick start, Environment, Pipeline, Data, Parameters and seeds, Tests with rendered pytest results, Known limitations, Licenses, Session information).
- Cross-page links updated; no content or numbers changed.
- "How to read" and "What it tells you" notes added under every table and plot (20 pairs), with numbers quoted from the same objects as the output.

## fix/survival-review

Fixes made after the critical review of commit `e1855e9`. Finding IDs (F-n) refer to that review.

- **F-1** Censoring rewritten: observed = min(T, C) with snapshot truncation plus independent loss to follow-up (default) or an informative open-at-pull switch; `true_recovery_hours` is kept for ground-truth checks (P0-1).
- **F-2** Log-rank test now uses `event_observed`; degrees of freedom taken from the result; p-values below 1e-6 shown as "< 1e-6"; pairwise tests with Holm correction added (P0-2).
- **F-3** Median CIs use `lifelines.utils.median_survival_times`; ordering asserted in the report, `verify.py` and tests (P0-3).
- **F-4** The report reads the committed CSV and asserts it equals the generator output; `simulate_incidents(n, seed)` owns its RNG; the CSV is written only with `--write-csv`; rendering no longer modifies data (P0-4).
- **F-10, F-11** `rto_met` is True / False / NA; achievement is reported as 1 − S(RTO) with confidence intervals; outage is capped at recovery so recovery is never shorter than outage (P0-5, P0-6).
- **F-1, F-6, F-9** New ground-truth comparison of naive and Kaplan-Meier estimators under both censoring scenarios (P1-1).
- **F-6** 300-seed sensitivity sweep; every headline number is quoted with a seed interval (P1-2).
- **F-6** The "48-hour step change" and trigger recommendation removed; a smoothed hazard plot with the true hazard shows no regime change (P1-3).
- **F-5** Infrastructure finding reframed as a consequence of the parameters; analytic and KM probabilities shown; RTO derived from the KM curve with a CI; the 12-hour breach probability disclosed; the vendor-dispatch narrative removed (P1-4).
- **F-7** Notification and post-notification recovery are modelled separately; what-if table added; the false "most variable" claim removed and replaced by a computed CV (P1-5).
- **F-7** Severity drawn from a latent impact score; Cox model with hazard ratios and proportional-hazards tests added (P1-6).
- **F-8** All parameters labelled as assumptions; the unsupported ENISA, Uptime and DBIR attributions removed; Table 1 generated from the simulator constants; scale θ notation (P1-7).
- **F-4, F-6** Prose numbers bound to inline code (P1-8).
- **F-11** Dataset summary, exceedance chart, severity chart and median verdicts use Kaplan-Meier; the KM figure uses a log time axis (P1-9).
- **F-9** "What this study can and cannot show" callout; effect sizes next to the log-rank test; the copula described correctly (P1-10).
- **F-13** Regulatory references corrected (NIST SP 800-34, FFIEC, DORA Articles 11 and 12, DORA incident-reporting clock) (P1-11).
- **F-12** Pinned `requirements.txt`, `_quarto.yml`, `_brand.yml`, `theme.scss`; duplicate simulator and placeholder removed; README rewritten; tests and CI added; HTML size cut from 13.9 MB to under 1 MB (P2-1 to P2-6).
- **Minor** Footer typo removed, spelling unified, confidence bands use rgba fills, volume chart captioned as flat by design, sample size and censoring count stated under every figure and table (P3).
