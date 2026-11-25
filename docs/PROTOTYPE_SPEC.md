# PROTOTYPE_SPEC  
# Phase 2 — Prototype — LOCKED until feasibility gates pass and I say so  
1. Graph builder: embedding+sector shortlist (~15 candidates/firm), LLM labels  
   each pair as structured JSON, provider configurable (anthropic | ollama),  
   responses cached, graph hashed and committed before return tests.  
2. Real study: event study on the LLM graph vs proxy, embedding-similarity,  
   co-movement and random-edge placebo graphs; sign hit-rate and CAR with  
   date-clustered errors; results table + figures; post-cutoff robustness split.  
3. Learned model: logistic regression vs LightGBM vs rule baseline, walk-forward.  
4. App: Streamlit ripple map (pyvis/streamlit-agraph): pick a company, see  
   linked firms with relation type, reason, and measured historical response.  
   Disclaimer: analytics only, not investment advice.  
5. Results section appended to the report; null results reported as-is.  
