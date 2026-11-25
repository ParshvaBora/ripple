# PROJECT_BRIEF  
# Ripple  
College CS project, finance sector. Study and demo how a large move in one  
stock propagates to linked stocks, using an LLM-built company-linkage graph.  
Not a trading system: output is exposure mapping and research evidence, never  
buy/sell advice.  
  
Deliverables: (1) GitHub repo teammates and my guide can reproduce,  
(2) a feasibility report in research-paper style, (3) working prototype with  
an interactive ripple map, (4) results suitable for a short paper.  
  
Core design  
- Graph: LLM labels candidate company pairs (relation type, direction,  
  confidence, one-line reason). Candidates come from sentence-embedding +  
  same-sector shortlist. Graph is built ONCE from company text only, hashed,  
  and frozen before any return analysis (prevents the LLM leaking outcomes).  
- Events: large market-model abnormal returns in a source stock, from price  
  data only (no news data). Market-wide days excluded.  
- Test: do linked firms' abnormal returns on days 1-5 / 1-20 move in the sign  
  the relation predicts, beyond placebo graphs and random dates?  
- Learned model: LightGBM / logistic regression on edge features, walk-forward.  
  (GNN is an optional stretch goal, only if everything else is done.)  
Universe: decided by the feasibility data check (Nifty 200 vs S&P 500).  
Known limits to state in all reports: survivorship bias, yfinance reliability,  
LLM prior knowledge, likely-null on liquid stocks.  
