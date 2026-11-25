# CLAUDE  
# Ripple — project context  
Read docs/PROJECT_BRIEF.md first, then the spec for the current phase.  
Only work on the phase I tell you. Specs marked LOCKED must not be started.  
  
## Working rules  
- Use existing libraries; build nothing from scratch. Check current docs for  
  APIs (yfinance changes often). Pin versions; no secrets in git (.env.example).  
- Every number/figure in reports comes from code, never typed by hand.  
- Keep it lean: this is a one-week college project. No extra features, no  
  speculative abstractions, no dependencies beyond the spec without asking.  
- After each milestone: summarise what you did, give exact run commands, list  
  problems, then STOP and offer me options. Do not start the next milestone.  
- Log every non-obvious choice in docs/DECISIONS.md.  
- Never claim a result you did not run.  
  
## Stack  
Python 3.11+, uv, ruff, pytest, pandas, statsmodels, yfinance, scikit-learn,  
LightGBM, sentence-transformers, networkx, Streamlit, Quarto, GitHub Actions.  
Commands: make setup | test | feasibility | report | graph | app  
