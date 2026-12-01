# Restatement risk - DRAFT spec (not started; awaiting the user's go-ahead)

## Why
A restatement ("past financial statements can no longer be relied on", SEC 8-K Item 4.02)
is a classic tail risk for a holder: the stock re-prices on news about the company's own
books, not about a linked firm. Ripple already flags it when it happens (Filings card).
The open question is whether it can be *anticipated* well enough to show a useful
"accounting risk" score next to each US holding.

## Feasibility check (done, 2026-12-02)
EDGAR full-text search, every 8-K / 8-K/A whose items include 4.02, Jan 2016 - Nov 2026
(`results/restatement/item402_preliminary.csv`; rerun with `make restatement-count` once
`SEC_USER_AGENT` is set):

| | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| filings | 179 | 144 | 132 | 100 | 96 | 864 | 306 | 265 | 248 | 147 | 117 |
| firms | 147 | 121 | 121 | 89 | 87 | 678 | 275 | 217 | 219 | 122 | 104 |

- 2,598 filings from 1,825 firms in all. The 2021 spike is almost certainly the SPAC
  warrant-accounting wave (blank-check companies, SIC 6770), which a model must exclude
  or treat separately.
- **S&P 500 constituents: 17 filings from 15 firms in 11 years** (about 1.5 a year).
  Far too few to train or test a model on our own universe.
- India: no structured equivalent (restatements sit inside free-text exchange filings),
  so this would be US-only.

## Proposed design (if approved)
- **Universe:** all SEC filers with XBRL financials, 2012 onward, excluding shell
  companies / SPACs (SIC 6770). Label = firm announces an Item 4.02 within the next 12
  months after a 10-K.
- **Features (point-in-time, from data.sec.gov XBRL company facts and the filing
  index):** accrual measures, growth in receivables / inventory / soft assets, cash vs
  reported earnings, equity issuance, prior amended 10-K/10-Q, auditor change (4.01),
  late-filing notices (NT 10-K / NT 10-Q), SEC comment-letter count, size, age, industry.
- **Models:** logistic regression on accounting ratios (the standard misstatement-score
  baseline) vs LightGBM. No LLM on filing text in v1: a 2026 study (arXiv 2611.01123)
  found an LLM recognised the ticker in 66% of masked earnings-call transcripts, so text
  models need a look-ahead control first.
- **Test (pre-registered before any fit):** walk-forward by year; AUC, precision in the
  top 1% / 5% of scores, calibration; results reported separately for S&P-500-sized firms.
  Pass = AUC >= 0.70 and top-5% lift >= 3x out of sample.
- **Product if it passes:** "accounting risk" percentile on each US holding's summary and
  in the book view; red-flag filings (already live) stay as the event alert.

## Cost and risks
About 2-3 working days. XBRL coverage before 2012 is thin; base rate is low (~0.5-1% a
year), so the score will mostly rank small and mid caps; for S&P 500 holdings it will
rarely be high, which is itself the honest answer.

## Related recent work
- arXiv 2611.01123 (2026): earnings calls and restatement prediction; LLM look-ahead.
- arXiv 2606.08345 (2026): AuditFraudBench, original vs restated XBRL filings.
