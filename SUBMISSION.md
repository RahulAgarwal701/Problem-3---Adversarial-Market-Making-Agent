# SUBMISSION

**Submission Header:** Problem 3 — Adversarial Market-Making Agent
**Candidate Name:** Rahul Agarwal
**Institution & Roll Identifier:** VIT Bhopal University | 23BCE11000
**GitHub Repository Link:** https://github.com/RahulAgarwal701/Problem-3---Adversarial-Market-Making-Agent
**Target Commit Hash:** 7cc87ca41e0f4b0a8de0cdab9f579444a90b6d0e

## 1. Problem Definition
Quote a limit order book profitably against uninformed flow while informed traders, latency snipers, spoofers and inventory pushers trade on information the maker lacks. Toxic flow must be detected online and answered (widen, skew, shrink, pull) without ever breaching a risk limit.

## 2. Solution Approach with usecase
Avellaneda–Stoikov quotes around a microprice fair value with EWMA volatility. A toxicity score (VPIN, order-flow imbalance, post-fill markouts) drives an overlay that widens, skews, shrinks or pulls quotes; the inventory-reducing side is exempt once inventory is stale, so the agent can always unwind. Every order passes a pre-trade risk gate. Use case: a desk running this keeps earning spread when a sniper appears, instead of financing them.

## 3. User Interface Design
CLI: `mm validate | run | report | bench | generate-data`. `make run` builds the image, runs the fast test gate, simulates the committed sample data (digest-checked), and prints PnL decomposition, risk, markouts, latency and committed benchmark CIs. `make bench` writes `benchmarks/results/results.md` with SVG charts.

## 4. System Architecture & Technical Approach
Event-driven discrete-event simulator (heap scheduler, per-channel FIFO latency). Regime-switching jump GBM drives a latent price; adversaries trade on it; a price-time matching engine publishes delayed market data. Our pipeline: fair value → quoter → toxicity overlay → conservative tick rounder → risk gate → venue. Protocol interfaces, one composition root, strict pydantic config with no defaults, integer ticks, named seeded RNG streams.

## 5. Invariants, Concurrency & Edge Conditions
- No limit (position, notional, rate, price band, self-cross) is ever breached; exposure counts the worst case over all unacknowledged order versions. 2,000 random adversarial episodes: zero breaches; denied orders never reach the book.
- Book never crossed; exact integer PnL identity: spread + adverse + inventory − fees = cash + position·mid.
- Same seed → identical tape digest, independent of `PYTHONHASHSEED`.
- Agent cannot import simulator internals (architecture test).
- Concurrency is modelled as latency: fills after cancel, modify races, late acks.
- Edges: empty/one-sided book (bounded fallback; trades never set the reference), stale data, absorbing kill switch, Sharpe reported n/a below 10 buckets.

## 6. Empirical Benchmarks & Performance Metrics
Held-out seeds 1–20, ground truth: against the informed trader, the defense cuts adverse selection 35% (1,161 → 759 ticks·lots; paired −403, 95% CI [−506, −304], 19/20 seeds) while keeping 59% of volume.

Defended minus undefended total PnL per run (20 seeds × 180 s, paired bootstrap): default +298 [143, 477], toxic +194 [90, 320], informed +248 [142, 348], sniper +311 [137, 527], calm +212 [174, 246], stress +215 [−49, 467] (not significant).

Out-of-sample regimes (seeds 2001–2010): high vol +501 [3, 1168], flash crash +260 [21, 571], one-sided toxic +124 [37, 227], liquidity withdrawal +61 [7, 131], 10× load +1,676 [957, 2,332]. The naive quoter lost 11,081 under one-sided flow.

Performance (2-core x86, CPython): 110k–163k events/s; order arrival p50 29 µs / p99 68 µs; our market-data handler p50 31 µs / p99 76 µs.

## 7. Trade-Off Analysis & Scalability Limits
**10× bottleneck.** At 10× order rate, events per run grow 2.1×, market-data deliveries per order 2.7 → 3.7, throughput falls 157k → 112k events/s, and p99 rises to 87 µs (order arrival) and 104 µs (our handler). Profile: venue handling 40% (matching 26%), our risk gate plus strategy 32% (toxicity 20%), latency model 15%. Everything runs in one single-threaded interpreter, so our decision path saturates near 25k updates/s per core. Fixes in order: conflate market data per decision, incremental toxicity state, compiled matching engine, shard instruments across processes (benchmarks already parallelise across seeds).

Trade-offs: closed-form A–S over RL for testability; simulated data only; one instrument; simple latency model. Open gap: a wrong-way skew mutant survives the adversarial proof.

## 8. AI Assistance Audit Log
Claude (Anthropic) generated most code, tests and documents under my direction; every claim was verified by running it. `docs/AI_AUDIT.md` logs 51 errors with how each was caught and fixed. Highlights:
- Overfit: `gamma` and the price band were tuned to calm volatility; out of sample, quotes were refused 7,242 times per run (#41).
- Four of its fixes made things worse and were caught by re-running the benchmarks, including trade prints as fair value causing a self-exciting price spiral under 10× load (#44, #45, #47).
- A Sharpe of −357,766 from two near-equal buckets (#37).
- Two wrong explanations of an anomaly, disproved by ablation (#39).
- Test gaps: shared RNG stream undetected (#13); surviving mutant still open (#25).
