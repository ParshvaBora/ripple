# FEASIBILITY_SPEC  
# Phase 1 — Feasibility study (lean, paper-style)  
Goal: show with graphs whether this project is testable at our sample size.  
It does not test whether the effect exists; that happens in phase 2.  
  
Build `src/ripple/feasibility/` + `configs/feasibility.yaml` + a Quarto report  
`reports/feasibility.qmd` (HTML + PDF, published to GitHub Pages via Actions).  
Use a PROXY graph (same-industry links) and label it PROXY everywhere.  
  
Studies and figures (one figure each, labelled, with captions):  
1. Data coverage, both universes (Nifty 200 .NS, S&P 500): tickers resolved,  
   history length, % missing, median traded value.  
2. Event count: source shocks per universe at 2.5/3/4 sigma, after dropping  
   market-wide days.  
3. Pipeline sanity: mean source abnormal return around day 0 (event-time plot).  
4. Planted-effect recovery: inject known effects into linked firms on days  
   1-5; plot detection rate vs effect size with CI bands; report minimum  
   detectable effect (MDE).  
5. Scaling curve: subsample events (50, 100, 200, ... all) and plot detection  
   rate / MDE vs number of events. Shows whether more data would help.  
6. Null tests: shuffled edges and random event dates give ~50% hit-rate.  
  
Pre-set pass gates (starting values, I may adjust BEFORE results are seen;  
record any change in DECISIONS.md):  
- G1 >=150 tickers with >=5y history and <5% missing in the chosen universe  
- G2 >=300 clean source events  
- G3 null tests inside the 95% band  
- G4 MDE <= 6 percentage points hit-rate (or equivalent CAR t-test power)  
Report PASS/FAIL per gate in a summary table, and state limitations  
(survivorship bias, proxy graph, yfinance). If G4 fails, suggest options  
(lower shock threshold, longer history, CAR-based test) instead of choosing.  
  
Repo basics: README, LICENSE (MIT), CONTRIBUTING, issue/PR templates,  
CI (ruff + pytest on small offline fixtures), Makefile targets above.  
Acceptance: `make setup && make feasibility && make report` works on a clean  
clone; report renders; tests cover sanity + null tests.  
